"""wall-oss-0.5 pure-PyTorch frontend loading real safetensors checkpoint weights and normalizers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (
    ModelAdapterBundle,
    RMSNorm,
    apply_rotary_emb,
    build_rope_cache,
    load_json_config,
    load_torch_state,
    resolve_existing_dir,
)

_CODEBASE = Path(os.environ.get("LASER_VLA_CODEBASE", Path.home() / "codebase")).expanduser()
DEFAULT_WALL_OSS_05_DIR = _CODEBASE / "wallx-jax/weights/wall-oss-0.5"
WALL_OSS_05_CANDIDATES: tuple[Path, ...] = (
    DEFAULT_WALL_OSS_05_DIR,
    _CODEBASE / "weights/wall-oss-0.5",
    Path.home() / ".cache/huggingface/hub/models--X-Square-Robot--wall-oss-0.5",
)


def resolve_wall_oss_05_dir(checkpoint_dir: str | Path | None = None) -> Path:
    if checkpoint_dir is not None:
        p = Path(checkpoint_dir)
        if (p / "model.safetensors").is_file():
            return p
    for cand in WALL_OSS_05_CANDIDATES:
        if (cand / "model.safetensors").is_file():
            return cand
        snaps = sorted(cand.glob("snapshots/*"))
        for snap in reversed(snaps):
            if (snap / "model.safetensors").is_file():
                return snap
    checked = [str(checkpoint_dir)] if checkpoint_dir is not None else [str(c) for c in WALL_OSS_05_CANDIDATES]
    raise FileNotFoundError(f"wall-oss-0.5 checkpoint not found; checked {checked}")


class _Qwen25ViTBlock(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int, num_heads: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.norm1 = RMSNorm(hidden_dim, dtype=dtype)
        self.norm2 = RMSNorm(hidden_dim, dtype=dtype)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=True, dtype=dtype)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        self.gate_up_proj = nn.Linear(hidden_dim, intermediate_dim * 2, bias=True, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rotary_emb(q, cos[:, :, :seq, :], sin[:, :, :seq, :])
        k = apply_rotary_emb(k, cos[:, :, :seq, :], sin[:, :, :seq, :])
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq, dim)
        x = x + self.proj(attn)

        h2 = self.norm2(x)
        gu = self.gate_up_proj(h2)
        gate, up = gu.chunk(2, dim=-1)
        x = x + self.down_proj(F.silu(gate) * up)
        return x


class _MoTLayer(nn.Module):
    """Exact Qwen2.5-VL MoT layer: Expert 0 (Prefix h=2048) + Expert 1 (Action h=1024)."""

    def __init__(
        self,
        prefix_h: int = 2048,
        prefix_ffn: int = 11008,
        action_h: int = 1024,
        action_ffn: int = 2048,
        num_q_heads: int = 16,
        num_kv_heads: int = 2,
        head_dim: int = 128,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        qkv_out = (num_q_heads + 2 * num_kv_heads) * head_dim  # 2560

        self.input_norm_0 = RMSNorm(prefix_h, dtype=dtype)
        self.post_norm_0 = RMSNorm(prefix_h, dtype=dtype)
        self.qkv_0 = nn.Linear(prefix_h, qkv_out, bias=True, dtype=dtype)
        self.o_0 = nn.Linear(num_q_heads * head_dim, prefix_h, bias=False, dtype=dtype)
        self.gate_up_0 = nn.Linear(prefix_h, prefix_ffn * 2, bias=False, dtype=dtype)
        self.down_0 = nn.Linear(prefix_ffn, prefix_h, bias=False, dtype=dtype)

        self.input_norm_1 = RMSNorm(action_h, dtype=dtype)
        self.post_norm_1 = RMSNorm(action_h, dtype=dtype)
        self.qkv_1 = nn.Linear(action_h, qkv_out, bias=True, dtype=dtype)
        self.o_1 = nn.Linear(num_q_heads * head_dim, action_h, bias=False, dtype=dtype)
        self.gate_up_1 = nn.Linear(action_h, action_ffn * 2, bias=False, dtype=dtype)
        self.down_1 = nn.Linear(action_ffn, action_h, bias=False, dtype=dtype)

    def forward_prefix(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq, _ = x.shape
        h = self.input_norm_0(x)
        qkv = self.qkv_0(h)
        q_dim = self.num_q_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
        q = q.view(bsz, seq, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rotary_emb(q, cos[:, :, :seq, :], sin[:, :, :seq, :])
        k = apply_rotary_emb(k, cos[:, :, :seq, :], sin[:, :, :seq, :])
        gqa = self.num_q_heads // self.num_kv_heads
        attn = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(gqa, dim=1),
            v.repeat_interleave(gqa, dim=1),
            is_causal=True,
        )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq, q_dim)
        x = x + self.o_0(attn)

        h2 = self.post_norm_0(x)
        gate, up = self.gate_up_0(h2).chunk(2, dim=-1)
        x = x + self.down_0(F.silu(gate) * up)
        return x, k, v

    def forward_action(
        self,
        x_act: torch.Tensor,
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_a, _ = x_act.shape
        seq_p = k_prefix.shape[2]
        h = self.input_norm_1(x_act)
        qkv = self.qkv_1(h)
        q_dim = self.num_q_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        q, k_a, v_a = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
        q = q.view(bsz, seq_a, self.num_q_heads, self.head_dim).transpose(1, 2)
        k_a = k_a.view(bsz, seq_a, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_a = v_a.view(bsz, seq_a, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rotary_emb(q, cos[:, :, seq_p : seq_p + seq_a, :], sin[:, :, seq_p : seq_p + seq_a, :])
        k_a = apply_rotary_emb(k_a, cos[:, :, seq_p : seq_p + seq_a, :], sin[:, :, seq_p : seq_p + seq_a, :])

        k_all = torch.cat([k_prefix, k_a], dim=2)
        v_all = torch.cat([v_prefix, v_a], dim=2)
        gqa = self.num_q_heads // self.num_kv_heads
        attn = F.scaled_dot_product_attention(
            q,
            k_all.repeat_interleave(gqa, dim=1),
            v_all.repeat_interleave(gqa, dim=1),
            is_causal=False,
        )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq_a, q_dim)
        x_act = x_act + self.o_1(attn)

        h2 = self.post_norm_1(x_act)
        gate, up = self.gate_up_1(h2).chunk(2, dim=-1)
        x_act = x_act + self.down_1(F.silu(gate) * up)
        return x_act


class WallOss05Module(nn.Module):
    """Exact Qwen2.5-VL ViT + 36L MoT Prefix/Action model backed by real checkpoint weights."""

    def __init__(
        self,
        num_vit_layers: int = 32,
        num_backbone_layers: int = 36,
        num_steps: int = 5,
        horizon: int = 16,
        action_dim: int = 26,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_vit_layers = num_vit_layers
        self.num_backbone_layers = num_backbone_layers
        self.num_steps = num_steps
        self.horizon = horizon
        self.action_dim = action_dim

        # ViT
        self.patch_embed = nn.Conv3d(3, 1280, kernel_size=(2, 14, 14), stride=(2, 14, 14), bias=False, dtype=dtype)
        self.vit_blocks = nn.ModuleList(
            [_Qwen25ViTBlock(1280, 3420, 16, dtype=dtype) for _ in range(num_vit_layers)]
        )
        self.merger_ln_q = RMSNorm(1280, dtype=dtype)
        self.merger_mlp_0 = nn.Linear(5120, 5120, bias=True, dtype=dtype)
        self.merger_mlp_2 = nn.Linear(5120, 2048, bias=True, dtype=dtype)

        # Text embedding + MoT layers
        self.embed_tokens = nn.Embedding(155765, 2048, dtype=dtype)
        self.layers = nn.ModuleList(
            [_MoTLayer(2048, 11008, 1024, 2048, 16, 2, 128, dtype=dtype) for _ in range(num_backbone_layers)]
        )
        self.norm_0 = RMSNorm(2048, dtype=dtype)
        self.norm_1 = RMSNorm(1024, dtype=dtype)

        # Action preprocessor / flow head
        self.act_w1 = nn.Linear(action_dim * 2, 1024, bias=False, dtype=dtype)
        self.act_w2 = nn.Linear(2048, 1024, bias=False, dtype=dtype)
        self.act_w3 = nn.Linear(1024, 1024, bias=False, dtype=dtype)
        self.action_proj_back = nn.Linear(1024, action_dim, bias=False, dtype=dtype)

        self.register_buffer("norm_min", torch.zeros(action_dim, dtype=dtype), persistent=True)
        self.register_buffer("norm_delta", torch.ones(action_dim, dtype=dtype), persistent=True)

    def encode_prefix(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        # pixel_values: [B*Cams, 3, 2, H, W], input_ids: [B, txt_tokens]
        bsz = input_ids.shape[0]
        patches = self.patch_embed(pixel_values)  # [B*Cams, 1280, 1, H/14, W/14]
        b_c, d_v, _, gh, gw = patches.shape
        vis = patches.flatten(2).transpose(1, 2)  # [B*Cams, gh*gw, 1280]
        cos_v, sin_v = build_rope_cache(vis.shape[1], 80, device=vis.device, dtype=vis.dtype)
        for blk in self.vit_blocks:
            vis = blk(vis, cos_v, sin_v)

        vis = self.merger_ln_q(vis)
        # 2x2 spatial merge -> [B, Cams*(gh/2)*(gw/2), 5120]
        vis = vis.view(b_c, gh // 2, 2, gw // 2, 2, d_v).permute(0, 1, 3, 2, 4, 5).reshape(bsz, -1, 5120)
        vis = self.merger_mlp_2(F.gelu(self.merger_mlp_0(vis)))  # [B, vis_tokens, 2048]

        txt = self.embed_tokens(input_ids)  # [B, txt_tokens, 2048]
        prefix = torch.cat([vis, txt], dim=1)
        cos_p, sin_p = build_rope_cache(prefix.shape[1] + self.horizon, 128, device=prefix.device, dtype=prefix.dtype)

        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        h = prefix
        for layer in self.layers:
            h, k, v = layer.forward_prefix(h, cos_p, sin_p)
            kv_cache.append((k, v))
        h = self.norm_0(h)
        return h, kv_cache

    def solve_actions(
        self,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
        init_noise: torch.Tensor,
        propri: torch.Tensor,
    ) -> torch.Tensor:
        seq_p = kv_cache[0][0].shape[2]
        cos_a, sin_a = build_rope_cache(seq_p + self.horizon, 128, device=init_noise.device, dtype=init_noise.dtype)

        x = init_noise
        dt = 1.0 / float(max(1, self.num_steps))
        propri_emb = self.act_w2(propri).unsqueeze(1)  # [B, 1, 1024]

        for step_idx in range(self.num_steps):
            t_val = float(step_idx) * dt
            t_feat = torch.zeros_like(x) + t_val
            x_in = torch.cat([x, t_feat], dim=-1)
            h_a = F.silu(self.act_w3(F.silu(self.act_w1(x_in)) + propri_emb))
            for l_idx, layer in enumerate(self.layers):
                k_p, v_p = kv_cache[l_idx]
                h_a = layer.forward_action(h_a, k_p, v_p, cos_a, sin_a)
            vel = self.action_proj_back(self.norm_1(h_a))
            x = (x.float() + dt * vel.float()).to(dtype=x.dtype)

        return x * self.norm_delta + self.norm_min

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        init_noise: torch.Tensor,
        propri: torch.Tensor,
    ) -> torch.Tensor:
        _, kv_cache = self.encode_prefix(pixel_values, input_ids)
        return self.solve_actions(kv_cache, init_noise, propri)


def _load_real_weights_into_wall_oss_05(
    mod: WallOss05Module,
    ckpt_dir: Path,
    dtype: torch.dtype,
    dataset_index: int = 0,
) -> dict[str, Any]:
    from safetensors import safe_open

    st_path = ckpt_dir / "model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Real checkpoint missing: {st_path}")

    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        def _load(param: torch.Tensor, key: str) -> None:
            t = f.get_tensor(key)
            if t.dtype != dtype:
                t = t.to(dtype=dtype)
            param.data.copy_(t)

        _load(mod.patch_embed.weight, "visual.patch_embed.proj.weight")
        for i, blk in enumerate(mod.vit_blocks):
            p = f"visual.blocks.{i}"
            _load(blk.norm1.weight, f"{p}.norm1.weight")
            _load(blk.norm2.weight, f"{p}.norm2.weight")
            _load(blk.qkv.weight, f"{p}.attn.qkv.weight")
            _load(blk.qkv.bias, f"{p}.attn.qkv.bias")
            _load(blk.proj.weight, f"{p}.attn.proj.weight")
            _load(blk.proj.bias, f"{p}.attn.proj.bias")
            _load(blk.gate_up_proj.weight, f"{p}.mlp.gate_up_proj.weight")
            _load(blk.gate_up_proj.bias, f"{p}.mlp.gate_up_proj.bias")
            _load(blk.down_proj.weight, f"{p}.mlp.down_proj.weight")
            _load(blk.down_proj.bias, f"{p}.mlp.down_proj.bias")

        _load(mod.merger_ln_q.weight, "visual.merger.ln_q.weight")
        _load(mod.merger_mlp_0.weight, "visual.merger.mlp.0.weight")
        _load(mod.merger_mlp_0.bias, "visual.merger.mlp.0.bias")
        _load(mod.merger_mlp_2.weight, "visual.merger.mlp.2.weight")
        _load(mod.merger_mlp_2.bias, "visual.merger.mlp.2.bias")

        _load(mod.embed_tokens.weight, "model.embed_tokens.weight")
        _load(mod.norm_0.weight, "model.norms.0.weight")
        _load(mod.norm_1.weight, "model.norms.1.weight")

        for i, layer in enumerate(mod.layers):
            p = f"model.layers.{i}"
            _load(layer.input_norm_0.weight, f"{p}.input_layernorms.0.weight")
            _load(layer.post_norm_0.weight, f"{p}.post_attention_layernorms.0.weight")
            _load(layer.qkv_0.weight, f"{p}.self_attn.qkv_proj_experts.0.weight")
            _load(layer.qkv_0.bias, f"{p}.self_attn.qkv_proj_experts.0.bias")
            _load(layer.o_0.weight, f"{p}.self_attn.o_proj_experts.0.weight")
            _load(layer.gate_up_0.weight, f"{p}.moe.experts.0.gate_up_proj.weight")
            _load(layer.down_0.weight, f"{p}.moe.experts.0.down_proj.weight")

            _load(layer.input_norm_1.weight, f"{p}.input_layernorms.1.weight")
            _load(layer.post_norm_1.weight, f"{p}.post_attention_layernorms.1.weight")
            _load(layer.qkv_1.weight, f"{p}.self_attn.qkv_proj_experts.1.weight")
            _load(layer.qkv_1.bias, f"{p}.self_attn.qkv_proj_experts.1.bias")
            _load(layer.o_1.weight, f"{p}.self_attn.o_proj_experts.1.weight")
            _load(layer.gate_up_1.weight, f"{p}.moe.experts.1.gate_up_proj.weight")
            _load(layer.down_1.weight, f"{p}.moe.experts.1.down_proj.weight")

        _load(mod.act_w1.weight, "action_preprocessor.w1.weight")
        _load(mod.act_w2.weight, "action_preprocessor.w2.weight")
        _load(mod.act_w3.weight, "action_preprocessor.w3.weight")
        _load(mod.action_proj_back.weight, "action_preprocessor.action_proj_back.weight")

    na_path = ckpt_dir / "normalizer_action.pth"
    np_path = ckpt_dir / "normalizer_propri.pth"
    normalizer_action = load_torch_state(na_path) if na_path.is_file() else {}
    normalizer_propri = load_torch_state(np_path) if np_path.is_file() else {}

    min_keys = sorted(k for k in normalizer_action if k.startswith("min."))
    if min_keys:
        sel_key = min_keys[dataset_index % len(min_keys)]
        ds_name = sel_key.split(".", 1)[1]
        mod.norm_min.copy_(normalizer_action[f"min.{ds_name}"].to(dtype=dtype))
        mod.norm_delta.copy_(normalizer_action[f"delta.{ds_name}"].to(dtype=dtype))

    return {
        "normalizer_action_datasets": len(min_keys),
        "normalizer_propri_keys": len(normalizer_propri),
    }


def make_wall_oss_05_inputs(
    batch_size: int = 1,
    seq_len: int = 32,
    horizon: int = 16,
    action_dim: int = 26,
    num_cameras: int = 2,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 202605,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "pixel_values": torch.randn((num_cameras * batch_size, 3, 2, 224, 224), generator=gen, dtype=dtype) * 0.5,
        "input_ids": torch.randint(10, 1000, (batch_size, seq_len), generator=gen, dtype=torch.long),
        "init_noise": torch.randn((batch_size, horizon, action_dim), generator=gen, dtype=dtype) * 0.25,
        "propri": torch.randn((batch_size, 2048), generator=gen, dtype=dtype) * 0.1,
    }


def build_wall_oss_05_adapter(
    checkpoint_dir: str | Path | None = None,
    compact: bool = False,
    batch_size: int = 1,
    seq_len: int = 32,
    num_steps: int = 5,
    horizon: int = 16,
    dataset_index: int = 0,
    dtype: torch.dtype = torch.bfloat16,
) -> ModelAdapterBundle:
    ckpt_dir = resolve_wall_oss_05_dir(checkpoint_dir)
    cfg = load_json_config(ckpt_dir / "config.json")

    num_vit = 2 if compact else int(cfg["vision_config"]["depth"])
    num_bb = 4 if compact else int(cfg["num_hidden_layers"])
    action_dim = 26

    mod = WallOss05Module(
        num_vit_layers=num_vit,
        num_backbone_layers=num_bb,
        num_steps=num_steps,
        horizon=horizon,
        action_dim=action_dim,
        dtype=dtype,
    )
    norm_info = _load_real_weights_into_wall_oss_05(mod, ckpt_dir, dtype=dtype, dataset_index=dataset_index)
    mod.eval()

    sample_inputs = make_wall_oss_05_inputs(
        batch_size=batch_size,
        seq_len=seq_len,
        horizon=horizon,
        action_dim=action_dim,
        dtype=dtype,
    )
    state_init = {
        "rtc_action_ring": torch.zeros((2, horizon, action_dim), dtype=dtype),
    }

    return ModelAdapterBundle(
        model_id="wall-oss-0.5",
        weight_source="real_checkpoint",
        module=mod,
        sample_inputs=sample_inputs,
        action_dim=action_dim,
        horizon=horizon,
        num_steps=num_steps,
        batch_size=batch_size,
        input_order=("pixel_values", "input_ids", "init_noise", "propri"),
        dynamic_axes={
            "pixel_values": {0: "cam_batch"},
            "input_ids": {0: "batch"},
            "init_noise": {0: "batch"},
            "propri": {0: "batch"},
        },
        state_init=state_init,
        normalizers=norm_info,
        config=cfg,
        metadata={
            "checkpoint_dir": str(ckpt_dir),
            "num_vit_layers": num_vit,
            "num_backbone_layers": num_bb,
            "num_cameras": 2,
            "ode_integrator": "euler",
        },
        compact=compact,
    )


__all__ = [
    "DEFAULT_WALL_OSS_05_DIR",
    "WALL_OSS_05_CANDIDATES",
    "resolve_wall_oss_05_dir",
    "WallOss05Module",
    "make_wall_oss_05_inputs",
    "build_wall_oss_05_adapter",
]
