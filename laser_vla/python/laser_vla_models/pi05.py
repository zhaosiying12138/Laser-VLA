"""pi-0.5 pure-PyTorch frontend: SigLIP 27L + Gemma-2B 18L GeGLU + Gemma-300M 18L AdaRMS action expert."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (
    ModelAdapterBundle,
    RMSNorm,
    apply_rotary_emb,
    build_rope_cache,
)


class _SigLIPBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 1152,
        intermediate_dim: int = 4304,
        num_heads: int = 16,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.ln1 = nn.LayerNorm(hidden_dim, dtype=dtype)
        self.ln2 = nn.LayerNorm(hidden_dim, dtype=dtype)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=True, dtype=dtype)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        self.fc1 = nn.Linear(hidden_dim, intermediate_dim, bias=True, dtype=dtype)
        self.fc2 = nn.Linear(intermediate_dim, hidden_dim, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(bsz, seq, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(bsz, seq, dim))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))
        return x


class _Gemma2BBlock(nn.Module):
    """Gemma-2B 18L: h=2048, 8Q/1KV, d=256, GeGLU (16384)."""

    def __init__(
        self,
        hidden_dim: int = 2048,
        intermediate_dim: int = 16384,
        num_q_heads: int = 8,
        num_kv_heads: int = 1,
        head_dim: int = 256,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.in_norm = RMSNorm(hidden_dim, dtype=dtype)
        self.post_norm = RMSNorm(hidden_dim, dtype=dtype)
        self.q_proj = nn.Linear(hidden_dim, num_q_heads * head_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_dim, bias=False, dtype=dtype)
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False, dtype=dtype)

    def forward_with_kv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq, _ = x.shape
        h = self.in_norm(x)
        q = self.q_proj(h).view(bsz, seq, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rotary_emb(q, cos[:, :, :seq, :], sin[:, :, :seq, :])
        k = apply_rotary_emb(k, cos[:, :, :seq, :], sin[:, :, :seq, :])
        gqa = self.num_q_heads // self.num_kv_heads
        attn = F.scaled_dot_product_attention(q, k.repeat_interleave(gqa, dim=1), v.repeat_interleave(gqa, dim=1), is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seq, self.num_q_heads * self.head_dim))
        h2 = self.post_norm(x)
        x = x + self.down_proj(F.gelu(self.gate_proj(h2), approximate="tanh") * self.up_proj(h2))
        return x, k, v


class _Gemma300MAdaRMSBlock(nn.Module):
    """Gemma-300M 18L: h=1024, 8Q/1KV, d=256, GeGLU (4096), AdaRMS."""

    def __init__(
        self,
        hidden_dim: int = 1024,
        intermediate_dim: int = 4096,
        num_q_heads: int = 8,
        num_kv_heads: int = 1,
        head_dim: int = 256,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.in_norm = RMSNorm(hidden_dim, dtype=dtype)
        self.post_norm = RMSNorm(hidden_dim, dtype=dtype)
        self.ada_scale = nn.Linear(hidden_dim, hidden_dim * 2, bias=True, dtype=dtype)
        self.q_proj = nn.Linear(hidden_dim, num_q_heads * head_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_dim, bias=False, dtype=dtype)
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        t_cond: torch.Tensor,
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_a, _ = x.shape
        seq_p = k_prefix.shape[2]
        s1, s2 = self.ada_scale(t_cond).chunk(2, dim=-1)
        h = self.in_norm(x) * (1.0 + s1.unsqueeze(1))
        q = self.q_proj(h).view(bsz, seq_a, self.num_q_heads, self.head_dim).transpose(1, 2)
        k_a = self.k_proj(h).view(bsz, seq_a, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_a = self.v_proj(h).view(bsz, seq_a, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rotary_emb(q, cos[:, :, seq_p : seq_p + seq_a, :], sin[:, :, seq_p : seq_p + seq_a, :])
        k_a = apply_rotary_emb(k_a, cos[:, :, seq_p : seq_p + seq_a, :], sin[:, :, seq_p : seq_p + seq_a, :])
        k_all = torch.cat([k_prefix, k_a], dim=2)
        v_all = torch.cat([v_prefix, v_a], dim=2)
        gqa = self.num_q_heads // self.num_kv_heads
        attn = F.scaled_dot_product_attention(q, k_all.repeat_interleave(gqa, dim=1), v_all.repeat_interleave(gqa, dim=1), is_causal=False)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seq_a, self.num_q_heads * self.head_dim))
        h2 = self.post_norm(x) * (1.0 + s2.unsqueeze(1))
        x = x + self.down_proj(F.gelu(self.gate_proj(h2), approximate="tanh") * self.up_proj(h2))
        return x


class Pi05Module(nn.Module):
    """Exact Pi05Config architecture (SigLIP 27L + Gemma-2B 18L + Gemma-300M 18L AdaRMS)."""

    def __init__(
        self,
        num_vit_layers: int = 27,
        num_backbone_layers: int = 18,
        num_steps: int = 10,
        horizon: int = 10,
        action_dim: int = 32,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_steps = num_steps
        self.horizon = horizon
        self.action_dim = action_dim

        # SigLIP 27L h=1152 d=72 (16 heads)
        self.patch_embed = nn.Conv2d(3, 1152, kernel_size=14, stride=14, bias=True, dtype=dtype)
        self.pos_embed = nn.Parameter(torch.zeros(1, 256, 1152, dtype=dtype))
        self.vit_blocks = nn.ModuleList([_SigLIPBlock(1152, 4304, 16, dtype=dtype) for _ in range(num_vit_layers)])
        self.vit_post_ln = nn.LayerNorm(1152, dtype=dtype)
        self.mm_proj = nn.Linear(1152, 2048, bias=True, dtype=dtype)

        # Gemma-2B 18L h=2048 8Q/1KV d=256 GeGLU
        self.embed_tokens = nn.Embedding(32000, 2048, dtype=dtype)
        self.backbone_layers = nn.ModuleList(
            [_Gemma2BBlock(2048, 16384, 8, 1, 256, dtype=dtype) for _ in range(num_backbone_layers)]
        )
        self.backbone_norm = RMSNorm(2048, dtype=dtype)

        # Gemma-300M 18L h=1024 8Q/1KV d=256 AdaRMS
        self.action_in_proj = nn.Linear(action_dim, 1024, bias=True, dtype=dtype)
        self.time_mlp = nn.Sequential(
            nn.Linear(1024, 1024, bias=True, dtype=dtype),
            nn.SiLU(),
            nn.Linear(1024, 1024, bias=True, dtype=dtype),
        )
        self.action_layers = nn.ModuleList(
            [_Gemma300MAdaRMSBlock(1024, 4096, 8, 1, 256, dtype=dtype) for _ in range(num_backbone_layers)]
        )
        self.action_norm = RMSNorm(1024, dtype=dtype)
        self.action_out_proj = nn.Linear(1024, action_dim, bias=True, dtype=dtype)

    def encode_prefix(self, pixel_values: torch.Tensor, input_ids: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        # pixel_values: [B*Cams, 3, 224, 224], input_ids: [B, txt_tokens]
        bsz = input_ids.shape[0]
        vis = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)  # [B*Cams, 256, 1152]
        vis = vis + self.pos_embed[:, : vis.shape[1], :]
        for blk in self.vit_blocks:
            vis = blk(vis)
        vis = self.mm_proj(self.vit_post_ln(vis)).reshape(bsz, -1, 2048)

        txt = self.embed_tokens(input_ids)
        h = torch.cat([vis, txt], dim=1)
        cos, sin = build_rope_cache(h.shape[1] + self.horizon, 256, device=h.device, dtype=h.dtype)

        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.backbone_layers:
            h, k, v = layer.forward_with_kv(h, cos, sin)
            kv_cache.append((k, v))
        _ = self.backbone_norm(h)
        return kv_cache

    def solve_actions(self, kv_cache: list[tuple[torch.Tensor, torch.Tensor]], init_noise: torch.Tensor) -> torch.Tensor:
        seq_p = kv_cache[0][0].shape[2]
        cos, sin = build_rope_cache(seq_p + self.horizon, 256, device=init_noise.device, dtype=init_noise.dtype)
        x = init_noise
        dt = 1.0 / float(max(1, self.num_steps))
        freqs = torch.exp(-math.log(10000.0) * torch.arange(512, device=x.device, dtype=torch.float32) / 512.0)

        for step_idx in range(self.num_steps):
            t_s = torch.full((x.shape[0],), 1.0 - float(step_idx) * dt, device=x.device, dtype=torch.float32)
            ang = t_s[:, None] * freqs[None, :]
            t_cond = self.time_mlp(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).to(dtype=x.dtype))
            h = self.action_in_proj(x)
            for layer, (k_p, v_p) in zip(self.action_layers, kv_cache):
                h = layer(h, t_cond, k_p, v_p, cos, sin)
            vel = self.action_out_proj(self.action_norm(h))
            x = (x.float() - dt * vel.float()).to(dtype=x.dtype)
        return x

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, init_noise: torch.Tensor) -> torch.Tensor:
        kv_cache = self.encode_prefix(pixel_values, input_ids)
        return self.solve_actions(kv_cache, init_noise)


def make_pi05_inputs(
    batch_size: int = 1,
    seq_len: int = 32,
    horizon: int = 10,
    action_dim: int = 32,
    num_cameras: int = 2,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 2026056,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "pixel_values": torch.randn((num_cameras * batch_size, 3, 224, 224), generator=gen, dtype=dtype) * 0.5,
        "input_ids": torch.randint(0, 32000, (batch_size, seq_len), generator=gen, dtype=torch.long),
        "init_noise": torch.randn((batch_size, horizon, action_dim), generator=gen, dtype=dtype) * 0.25,
    }


def build_pi05_adapter(
    compact: bool = False,
    batch_size: int = 1,
    seq_len: int = 32,
    num_steps: int = 10,
    horizon: int = 10,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 2026055,
) -> ModelAdapterBundle:
    torch.manual_seed(seed)
    num_vit = 2 if compact else 27
    num_bb = 3 if compact else 18
    action_dim = 32

    mod = Pi05Module(
        num_vit_layers=num_vit,
        num_backbone_layers=num_bb,
        num_steps=num_steps,
        horizon=horizon,
        action_dim=action_dim,
        dtype=dtype,
    )
    mod.eval()

    sample_inputs = make_pi05_inputs(
        batch_size=batch_size,
        seq_len=seq_len,
        horizon=horizon,
        action_dim=action_dim,
        dtype=dtype,
        seed=seed + 1,
    )
    state_init = {
        "rtc_action_ring": torch.zeros((2, horizon, action_dim), dtype=dtype),
    }
    return ModelAdapterBundle(
        model_id="pi-0.5",
        weight_source="exact_arch_synthetic",
        module=mod,
        sample_inputs=sample_inputs,
        action_dim=action_dim,
        horizon=horizon,
        num_steps=num_steps,
        batch_size=batch_size,
        input_order=("pixel_values", "input_ids", "init_noise"),
        dynamic_axes={
            "pixel_values": {0: "cam_batch"},
            "input_ids": {0: "batch"},
            "init_noise": {0: "batch"},
        },
        state_init=state_init,
        config={"num_vit_layers": num_vit, "num_backbone_layers": num_bb, "num_steps": num_steps},
        metadata={"gqa_ratio": 8, "num_cameras": 2, "ode_integrator": "euler"},
        compact=compact,
    )


__all__ = [
    "Pi05Module",
    "make_pi05_inputs",
    "build_pi05_adapter",
]
