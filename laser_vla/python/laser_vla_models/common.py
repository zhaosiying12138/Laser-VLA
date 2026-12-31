"""Pure-PyTorch model adapter abstractions, real safetensors loaders, and shared NN blocks."""

from __future__ import annotations

import gc
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelAdapterBundle:
    """Unified pure-PyTorch model bundle for execution and MLIR/IREE export."""

    model_id: str
    weight_source: str  # "real_checkpoint" | "hybrid_real_backbone_synthetic_head" | "exact_arch_synthetic"
    module: nn.Module
    sample_inputs: dict[str, torch.Tensor]
    action_dim: int
    horizon: int
    num_steps: int = 1
    batch_size: int = 1
    input_order: tuple[str, ...] = ()
    dynamic_axes: dict[str, dict[int, str]] = field(default_factory=dict)
    state_init: dict[str, torch.Tensor] = field(default_factory=dict)
    normalizers: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    compact: bool = False

    @property
    def sample_args(self) -> tuple[torch.Tensor, ...]:
        """Return ordered positional inputs matching ``module.forward``."""
        if self.input_order:
            return tuple(self.sample_inputs[name] for name in self.input_order)
        return tuple(self.sample_inputs.values())

    def torch_dynamic_shapes(self) -> tuple[dict[int, Any], ...] | None:
        """Build ``torch.export.Dim`` specs for dynamic batch export when configured."""
        if not self.dynamic_axes:
            return None
        num_cameras = int(self.metadata.get("num_cameras", 1))
        batch_dim = torch.export.Dim("batch", min=1, max=64)
        cam_batch_dim = batch_dim if num_cameras == 1 else (num_cameras * batch_dim)
        specs: list[dict[int, Any]] = []
        keys = self.input_order if self.input_order else tuple(self.sample_inputs.keys())
        for key in keys:
            axes = self.dynamic_axes.get(key, {})
            entry: dict[int, Any] = {}
            for axis, label in axes.items():
                if label == "batch":
                    entry[axis] = batch_dim
                elif label == "cam_batch":
                    entry[axis] = cam_batch_dim
                else:
                    entry[axis] = torch.export.Dim(label, min=1)
            specs.append(entry)
        return tuple(specs)


VlaModelBundle = ModelAdapterBundle


def load_json_config(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve_existing_dir(candidates: Sequence[str | Path]) -> Optional[Path]:
    for cand in candidates:
        p = Path(cand)
        if p.is_dir():
            return p
    return None


def load_safetensors_weights(
    safetensors_path: str | Path,
    prefixes: Sequence[str] | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    """Load real weights from a safetensors file without mutating checkpoint files."""
    from safetensors import safe_open

    weights: dict[str, torch.Tensor] = {}
    with safe_open(str(safetensors_path), framework="pt", device=device) as f:
        for key in f.keys():
            if prefixes is not None and not any(key.startswith(p) for p in prefixes):
                continue
            t = f.get_tensor(key)
            if t.is_floating_point() and t.dtype != dtype:
                t = t.to(dtype=dtype)
            weights[key] = t
    return weights


def load_torch_state(path: str | Path) -> Any:
    return torch.load(str(path), map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# Shared Pure-PyTorch Architectural Building Blocks
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, dtype=dtype))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(dtype=x.dtype) * self.weight.to(dtype=x.dtype)


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D], cos/sin: [1, 1, S, D//2] or [1, 1, S, D]
    d = x.shape[-1]
    if cos.shape[-1] == d // 2:
        x1, x2 = x[..., : d // 2], x[..., d // 2 :]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    rot_d = cos.shape[-1]
    x_rot, x_pass = x[..., :rot_d], x[..., rot_d:]
    half = rot_d // 2
    x1, x2 = x_rot[..., :half], x_rot[..., half:]
    c1, s1 = cos[..., :half], sin[..., :half]
    out_rot = torch.cat([x1 * c1 - x2 * s1, x2 * c1 + x1 * s1], dim=-1)
    return torch.cat([out_rot, x_pass], dim=-1)


def build_rope_cache(
    seq_len: int,
    dim: int,
    theta: float = 1000000.0,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = max(2, dim // 2)
    inv_freq = 1.0 / (theta ** (torch.arange(0, half * 2, 2, device=device, dtype=torch.float32) / float(half * 2)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs).to(dtype)[None, None, :, :], torch.sin(freqs).to(dtype)[None, None, :, :]


class GQAProjectorBlock(nn.Module):
    """Standard GQA Transformer layer supporting RMSNorm, QK-norm, RoPE, and SwiGLU/GeGLU FFN."""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        act_kind: str = "silu",
        qk_norm: bool = False,
        qkv_bias: bool = False,
        partial_rope_dim: Optional[int] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.act_kind = act_kind
        self.partial_rope_dim = partial_rope_dim or head_dim

        self.input_norm = RMSNorm(hidden_dim, dtype=dtype)
        self.post_norm = RMSNorm(hidden_dim, dtype=dtype)

        self.q_proj = nn.Linear(hidden_dim, num_q_heads * head_dim, bias=qkv_bias, dtype=dtype)
        self.k_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=qkv_bias, dtype=dtype)
        self.v_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=qkv_bias, dtype=dtype)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_dim, bias=False, dtype=dtype)

        self.q_norm = RMSNorm(head_dim, dtype=dtype) if qk_norm else None
        self.k_norm = RMSNorm(head_dim, dtype=dtype) if qk_norm else None

        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False, dtype=dtype)

    def forward_with_kv(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor] = None,
        sin: Optional[torch.Tensor] = None,
        causal: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq, _ = x.shape
        h = self.input_norm(x)

        q = self.q_proj(h).view(bsz, seq, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)
        if cos is not None and sin is not None:
            q = apply_rotary_emb(q, cos[:, :, :seq, :], sin[:, :, :seq, :])
            k = apply_rotary_emb(k, cos[:, :, :seq, :], sin[:, :, :seq, :])

        gqa = self.num_q_heads // self.num_kv_heads
        k_exp = k.repeat_interleave(gqa, dim=1)
        v_exp = v.repeat_interleave(gqa, dim=1)
        attn_out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=causal)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq, self.num_q_heads * self.head_dim)
        x = x + self.o_proj(attn_out)

        h2 = self.post_norm(x)
        if self.act_kind == "geglu":
            ffn = F.gelu(self.gate_proj(h2), approximate="tanh") * self.up_proj(h2)
        else:
            ffn = F.silu(self.gate_proj(h2)) * self.up_proj(h2)
        x = x + self.down_proj(ffn)
        return x, k, v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _, _ = self.forward_with_kv(x)
        return out


class VisionPatchBlock(nn.Module):
    """ViT encoder block supporting attention + MLP."""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_heads: int,
        act_kind: str = "silu",
        use_layernorm: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.act_kind = act_kind

        self.norm1 = nn.LayerNorm(hidden_dim, dtype=dtype) if use_layernorm else RMSNorm(hidden_dim, dtype=dtype)
        self.norm2 = nn.LayerNorm(hidden_dim, dtype=dtype) if use_layernorm else RMSNorm(hidden_dim, dtype=dtype)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=True, dtype=dtype)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        self.fc1 = nn.Linear(hidden_dim, intermediate_dim, bias=True, dtype=dtype)
        self.fc2 = nn.Linear(intermediate_dim, hidden_dim, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq, dim)
        x = x + self.proj(attn)
        h2 = self.norm2(x)
        act = F.gelu(self.fc1(h2), approximate="tanh") if "gelu" in self.act_kind else F.silu(self.fc1(h2))
        x = x + self.fc2(act)
        return x


def release_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


__all__ = [
    "ModelAdapterBundle",
    "VlaModelBundle",
    "load_json_config",
    "resolve_existing_dir",
    "load_safetensors_weights",
    "load_torch_state",
    "RMSNorm",
    "apply_rotary_emb",
    "build_rope_cache",
    "GQAProjectorBlock",
    "VisionPatchBlock",
    "release_cuda_memory",
]
