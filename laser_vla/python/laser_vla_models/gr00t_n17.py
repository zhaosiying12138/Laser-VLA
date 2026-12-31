"""gr00t (N1.7) pure-PyTorch frontend: real Cosmos-Reason2-2B backbone weights + Gr00tDiffusionConfig DiT head."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (
    ModelAdapterBundle,
    RMSNorm,
    apply_rotary_emb,
    build_rope_cache,
    load_json_config,
)

_CODEBASE = Path(os.environ.get("LASER_VLA_CODEBASE", Path.home() / "codebase")).expanduser()
DEFAULT_COSMOS_HUB_ROOT = Path.home() / ".cache/huggingface/hub/models--nvidia--Cosmos-Reason2-2B/snapshots"
COSMOS_HUB_CANDIDATES: tuple[Path, ...] = (
    DEFAULT_COSMOS_HUB_ROOT,
    _CODEBASE / "weights/Cosmos-Reason2-2B",
)


def resolve_cosmos_snapshot_dir(hub_root: Path | None = None) -> Path:
    roots = (Path(hub_root),) if hub_root is not None else COSMOS_HUB_CANDIDATES
    for root in roots:
        if (root / "model.safetensors").is_file():
            return root
        snaps = sorted(p for p in root.glob("*") if (p / "model.safetensors").is_file())
        if snaps:
            return snaps[-1]
    raise FileNotFoundError(f"Cosmos-Reason2-2B snapshot not found under {[str(r) for r in roots]}")


class _CosmosViTBlock(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int, num_heads: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.norm1 = nn.LayerNorm(hidden_dim, dtype=dtype)
        self.norm2 = nn.LayerNorm(hidden_dim, dtype=dtype)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=True, dtype=dtype)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        self.linear_fc1 = nn.Linear(hidden_dim, intermediate_dim, bias=True, dtype=dtype)
        self.linear_fc2 = nn.Linear(intermediate_dim, hidden_dim, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rotary_emb(q, cos[:, :, :seq, :], sin[:, :, :seq, :])
        k = apply_rotary_emb(k, cos[:, :, :seq, :], sin[:, :, :seq, :])
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(bsz, seq, dim))
        x = x + self.linear_fc2(F.gelu(self.linear_fc1(self.norm2(x)), approximate="tanh"))
        return x


class _CosmosMerger(nn.Module):
    def __init__(
        self,
        in_dim: int = 1024,
        mid_dim: int = 4096,
        out_dim: int = 2048,
        norm_before_merge: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        norm_dim = in_dim if norm_before_merge else mid_dim
        self.norm_before_merge = norm_before_merge
        self.norm = nn.LayerNorm(norm_dim, dtype=dtype)
        self.linear_fc1 = nn.Linear(mid_dim, mid_dim, bias=True, dtype=dtype)
        self.linear_fc2 = nn.Linear(mid_dim, out_dim, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor, gh: int, gw: int) -> torch.Tensor:
        bsz, _, dim = x.shape
        if self.norm_before_merge:
            x = self.norm(x)
        x = x.view(bsz, gh // 2, 2, gw // 2, 2, dim).permute(0, 1, 3, 2, 4, 5).reshape(bsz, -1, dim * 4)
        if not self.norm_before_merge:
            x = self.norm(x)
        return self.linear_fc2(F.gelu(self.linear_fc1(x), approximate="tanh"))


class _CosmosLLMBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 2048,
        intermediate_dim: int = 6144,
        num_q_heads: int = 16,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.input_layernorm = RMSNorm(hidden_dim, dtype=dtype)
        self.post_attention_layernorm = RMSNorm(hidden_dim, dtype=dtype)
        self.q_proj = nn.Linear(hidden_dim, num_q_heads * head_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_dim, bias=False, dtype=dtype)
        self.q_norm = RMSNorm(head_dim, dtype=dtype)
        self.k_norm = RMSNorm(head_dim, dtype=dtype)
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False, dtype=dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x.shape
        h = self.input_layernorm(x)
        q = self.q_norm(self.q_proj(h).view(bsz, seq, self.num_q_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rotary_emb(q, cos[:, :, :seq, :], sin[:, :, :seq, :])
        k = apply_rotary_emb(k, cos[:, :, :seq, :], sin[:, :, :seq, :])
        gqa = self.num_q_heads // self.num_kv_heads
        attn = F.scaled_dot_product_attention(q, k.repeat_interleave(gqa, dim=1), v.repeat_interleave(gqa, dim=1), is_causal=True)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seq, self.num_q_heads * self.head_dim))
        h2 = self.post_attention_layernorm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class _Gr00tDiTBlock(nn.Module):
    """Exact Gr00tDiffusionConfig alternating self/cross attention DiT block (32H x 48 = 1536)."""

    def __init__(
        self,
        dim: int = 1536,
        num_heads: int = 32,
        head_dim: int = 48,
        cond_dim: int = 2048,
        use_cross_attn: bool = True,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.use_cross_attn = use_cross_attn

        self.norm1 = RMSNorm(dim, dtype=dtype)
        self.ada_lin = nn.Linear(dim, dim * 2, bias=True, dtype=dtype)
        self.q_proj = nn.Linear(dim, dim, bias=True, dtype=dtype)
        self.k_proj = nn.Linear(cond_dim if use_cross_attn else dim, dim, bias=True, dtype=dtype)
        self.v_proj = nn.Linear(cond_dim if use_cross_attn else dim, dim, bias=True, dtype=dtype)
        self.o_proj = nn.Linear(dim, dim, bias=True, dtype=dtype)

        self.norm2 = RMSNorm(dim, dtype=dtype)
        self.ffn_up = nn.Linear(dim, dim * 4, bias=True, dtype=dtype)
        self.ffn_down = nn.Linear(dim * 4, dim, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, cond_hidden: torch.Tensor) -> torch.Tensor:
        bsz, seq_a, _ = x.shape
        scale, shift = self.ada_lin(t_emb).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        q = self.q_proj(h).view(bsz, seq_a, self.num_heads, self.head_dim).transpose(1, 2)
        kv_src = cond_hidden if self.use_cross_attn else h
        seq_kv = kv_src.shape[1]
        k = self.k_proj(kv_src).view(bsz, seq_kv, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_src).view(bsz, seq_kv, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seq_a, self.dim))
        x = x + self.ffn_down(F.gelu(self.ffn_up(self.norm2(x)), approximate="tanh"))
        return x


class Gr00tN17Module(nn.Module):
    """Real Cosmos-Reason2-2B VLM backbone + Gr00tDiffusionConfig 32H x 48 DiT Action Head."""

    def __init__(
        self,
        num_vit_layers: int = 24,
        num_llm_layers: int = 28,
        num_dit_layers: int = 16,
        num_steps: int = 4,
        horizon: int = 40,
        action_dim: int = 132,
        num_embodiments: int = 32,
        embodiment_id: int = 0,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_steps = num_steps
        self.horizon = horizon
        self.action_dim = action_dim
        self.embodiment_id = embodiment_id
        self.deepstack_indexes = {5, 11, 17}

        # Cosmos-Reason2-2B Vision Encoder (Qwen3-VL)
        self.patch_embed = nn.Conv3d(3, 1024, kernel_size=(2, 16, 16), stride=(2, 16, 16), bias=True, dtype=dtype)
        self.pos_embed = nn.Embedding(2304, 1024, dtype=dtype)
        self.vit_blocks = nn.ModuleList(
            [_CosmosViTBlock(1024, 4096, 16, dtype=dtype) for _ in range(num_vit_layers)]
        )
        self.merger = _CosmosMerger(1024, 4096, 2048, norm_before_merge=True, dtype=dtype)
        self.deepstack_mergers = nn.ModuleList(
            [_CosmosMerger(1024, 4096, 2048, norm_before_merge=False, dtype=dtype) for _ in range(3)]
        )

        # Cosmos-Reason2-2B Language Backbone
        self.embed_tokens = nn.Embedding(151936, 2048, dtype=dtype)
        self.llm_layers = nn.ModuleList(
            [_CosmosLLMBlock(2048, 6144, 16, 8, 128, dtype=dtype) for _ in range(num_llm_layers)]
        )
        self.llm_norm = RMSNorm(2048, dtype=dtype)

        # Gr00tDiffusionConfig DiT Head (32H x 48 = 1536, out=1024, 4 steps, H=40, D=132, 32 embodiments)
        dit_dim = 1536
        self.embodiment_proj_table = nn.Parameter(torch.randn(num_embodiments, action_dim, dit_dim, dtype=dtype) * 0.02)
        self.embodiment_out_table = nn.Parameter(torch.randn(num_embodiments, 1024, action_dim, dtype=dtype) * 0.02)
        self.cond_proj = nn.Linear(2048, 2048, bias=True, dtype=dtype)
        self.time_mlp = nn.Sequential(
            nn.Linear(dit_dim, dit_dim, bias=True, dtype=dtype),
            nn.SiLU(),
            nn.Linear(dit_dim, dit_dim, bias=True, dtype=dtype),
        )
        self.dit_blocks = nn.ModuleList(
            [_Gr00tDiTBlock(dit_dim, 32, 48, 2048, use_cross_attn=(i % 2 == 1), dtype=dtype) for i in range(num_dit_layers)]
        )
        self.dit_out_norm = RMSNorm(dit_dim, dtype=dtype)
        self.dit_out_proj = nn.Linear(dit_dim, 1024, bias=True, dtype=dtype)

    def encode_backbone(self, pixel_values: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        # pixel_values: [B*Cams, 3, 2, 224, 224] -> gh=14, gw=14
        bsz = input_ids.shape[0]
        patches = self.patch_embed(pixel_values)
        _, d_v, _, gh, gw = patches.shape
        vis = patches.flatten(2).transpose(1, 2)
        seq_v = vis.shape[1]
        pos_ids = torch.arange(seq_v, device=vis.device) % self.pos_embed.num_embeddings
        vis = vis + self.pos_embed(pos_ids).unsqueeze(0)

        cos_v, sin_v = build_rope_cache(seq_v, d_v // 16, device=vis.device, dtype=vis.dtype)
        deep_feats: Optional[torch.Tensor] = None
        ds_idx = 0
        for i, blk in enumerate(self.vit_blocks):
            vis = blk(vis, cos_v, sin_v)
            if i in self.deepstack_indexes and ds_idx < len(self.deepstack_mergers):
                merged_ds = self.deepstack_mergers[ds_idx](vis, gh, gw).reshape(bsz, -1, 2048)
                deep_feats = merged_ds if deep_feats is None else (deep_feats + merged_ds)
                ds_idx += 1

        vis_merged = self.merger(vis, gh, gw).reshape(bsz, -1, 2048)
        if deep_feats is not None:
            vis_merged = vis_merged + deep_feats
        txt = self.embed_tokens(input_ids)
        h = torch.cat([vis_merged, txt], dim=1)
        cos_l, sin_l = build_rope_cache(h.shape[1], 128, device=h.device, dtype=h.dtype)
        for layer in self.llm_layers:
            h = layer(h, cos_l, sin_l)
        return self.llm_norm(h)

    def solve_actions(self, vlm_hidden: torch.Tensor, init_noise: torch.Tensor) -> torch.Tensor:
        cond_hidden = self.cond_proj(vlm_hidden)
        w_in = self.embodiment_proj_table[self.embodiment_id]
        w_out = self.embodiment_out_table[self.embodiment_id]

        x = init_noise
        dt = 1.0 / float(max(1, self.num_steps))
        dit_dim = 1536
        half = dit_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / float(half))

        for step_idx in range(self.num_steps):
            t_s = torch.full((x.shape[0],), float(step_idx) * dt, device=x.device, dtype=torch.float32)
            ang = t_s[:, None] * freqs[None, :]
            t_emb = self.time_mlp(torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).to(dtype=x.dtype))
            h = x @ w_in  # [B, H, 1536]
            for blk in self.dit_blocks:
                h = blk(h, t_emb, cond_hidden)
            out_1024 = self.dit_out_proj(self.dit_out_norm(h))
            vel = out_1024 @ w_out
            x = (x.float() + dt * vel.float()).to(dtype=x.dtype)
        return x

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, init_noise: torch.Tensor) -> torch.Tensor:
        vlm_h = self.encode_backbone(pixel_values, input_ids)
        return self.solve_actions(vlm_h, init_noise)


def _load_cosmos_weights(mod: Gr00tN17Module, snapshot_dir: Path, dtype: torch.dtype) -> None:
    from safetensors import safe_open

    st_path = snapshot_dir / "model.safetensors"
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        def _load(param: torch.Tensor, key: str) -> None:
            t = f.get_tensor(key)
            if t.dtype != dtype:
                t = t.to(dtype=dtype)
            param.data.copy_(t)

        _load(mod.patch_embed.weight, "model.visual.patch_embed.proj.weight")
        _load(mod.patch_embed.bias, "model.visual.patch_embed.proj.bias")
        _load(mod.pos_embed.weight, "model.visual.pos_embed.weight")

        for i, blk in enumerate(mod.vit_blocks):
            p = f"model.visual.blocks.{i}"
            _load(blk.norm1.weight, f"{p}.norm1.weight")
            _load(blk.norm1.bias, f"{p}.norm1.bias")
            _load(blk.norm2.weight, f"{p}.norm2.weight")
            _load(blk.norm2.bias, f"{p}.norm2.bias")
            _load(blk.qkv.weight, f"{p}.attn.qkv.weight")
            _load(blk.qkv.bias, f"{p}.attn.qkv.bias")
            _load(blk.proj.weight, f"{p}.attn.proj.weight")
            _load(blk.proj.bias, f"{p}.attn.proj.bias")
            _load(blk.linear_fc1.weight, f"{p}.mlp.linear_fc1.weight")
            _load(blk.linear_fc1.bias, f"{p}.mlp.linear_fc1.bias")
            _load(blk.linear_fc2.weight, f"{p}.mlp.linear_fc2.weight")
            _load(blk.linear_fc2.bias, f"{p}.mlp.linear_fc2.bias")

        _load(mod.merger.norm.weight, "model.visual.merger.norm.weight")
        _load(mod.merger.norm.bias, "model.visual.merger.norm.bias")
        _load(mod.merger.linear_fc1.weight, "model.visual.merger.linear_fc1.weight")
        _load(mod.merger.linear_fc1.bias, "model.visual.merger.linear_fc1.bias")
        _load(mod.merger.linear_fc2.weight, "model.visual.merger.linear_fc2.weight")
        _load(mod.merger.linear_fc2.bias, "model.visual.merger.linear_fc2.bias")

        for idx, ds in enumerate(mod.deepstack_mergers):
            p = f"model.visual.deepstack_merger_list.{idx}"
            _load(ds.norm.weight, f"{p}.norm.weight")
            _load(ds.norm.bias, f"{p}.norm.bias")
            _load(ds.linear_fc1.weight, f"{p}.linear_fc1.weight")
            _load(ds.linear_fc1.bias, f"{p}.linear_fc1.bias")
            _load(ds.linear_fc2.weight, f"{p}.linear_fc2.weight")
            _load(ds.linear_fc2.bias, f"{p}.linear_fc2.bias")

        _load(mod.embed_tokens.weight, "model.language_model.embed_tokens.weight")
        _load(mod.llm_norm.weight, "model.language_model.norm.weight")
        for i, layer in enumerate(mod.llm_layers):
            p = f"model.language_model.layers.{i}"
            _load(layer.input_layernorm.weight, f"{p}.input_layernorm.weight")
            _load(layer.post_attention_layernorm.weight, f"{p}.post_attention_layernorm.weight")
            _load(layer.q_proj.weight, f"{p}.self_attn.q_proj.weight")
            _load(layer.k_proj.weight, f"{p}.self_attn.k_proj.weight")
            _load(layer.v_proj.weight, f"{p}.self_attn.v_proj.weight")
            _load(layer.o_proj.weight, f"{p}.self_attn.o_proj.weight")
            _load(layer.q_norm.weight, f"{p}.self_attn.q_norm.weight")
            _load(layer.k_norm.weight, f"{p}.self_attn.k_norm.weight")
            _load(layer.gate_proj.weight, f"{p}.mlp.gate_proj.weight")
            _load(layer.up_proj.weight, f"{p}.mlp.up_proj.weight")
            _load(layer.down_proj.weight, f"{p}.mlp.down_proj.weight")


def make_gr00t_n17_inputs(
    batch_size: int = 1,
    seq_len: int = 32,
    horizon: int = 40,
    action_dim: int = 132,
    num_cameras: int = 2,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 202618,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "pixel_values": torch.randn((num_cameras * batch_size, 3, 2, 224, 224), generator=gen, dtype=dtype) * 0.5,
        "input_ids": torch.randint(10, 1000, (batch_size, seq_len), generator=gen, dtype=torch.long),
        "init_noise": torch.randn((batch_size, horizon, action_dim), generator=gen, dtype=dtype) * 0.25,
    }


def build_gr00t_n17_adapter(
    cosmos_hub_root: str | Path | None = None,
    compact: bool = False,
    batch_size: int = 1,
    seq_len: int = 32,
    num_steps: int = 4,
    horizon: int = 40,
    embodiment_id: int = 0,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 202617,
) -> ModelAdapterBundle:
    snap_dir = resolve_cosmos_snapshot_dir(Path(cosmos_hub_root) if cosmos_hub_root is not None else None)
    cfg = load_json_config(snap_dir / "config.json")

    num_vit = 2 if compact else int(cfg["vision_config"]["depth"])
    num_llm = 4 if compact else int(cfg["text_config"]["num_hidden_layers"])
    num_dit = 4 if compact else 16
    action_dim = 132

    torch.manual_seed(seed)
    mod = Gr00tN17Module(
        num_vit_layers=num_vit,
        num_llm_layers=num_llm,
        num_dit_layers=num_dit,
        num_steps=num_steps,
        horizon=horizon,
        action_dim=action_dim,
        num_embodiments=32,
        embodiment_id=embodiment_id,
        dtype=dtype,
    )
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if ("dit_" in name or "cond_proj" in name or "time_mlp" in name) and "norm" not in name and p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)
    _load_cosmos_weights(mod, snap_dir, dtype=dtype)
    mod.eval()

    sample_inputs = make_gr00t_n17_inputs(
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
        model_id="gr00t",
        weight_source="hybrid_real_backbone_synthetic_head",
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
        config=cfg,
        metadata={
            "cosmos_snapshot_dir": str(snap_dir),
            "num_vit_layers": num_vit,
            "num_llm_layers": num_llm,
            "num_dit_layers": num_dit,
            "embodiments": 32,
            "embodiment_id": embodiment_id,
            "ode_integrator": "euler",
        },
        compact=compact,
    )


__all__ = [
    "DEFAULT_COSMOS_HUB_ROOT",
    "COSMOS_HUB_CANDIDATES",
    "resolve_cosmos_snapshot_dir",
    "Gr00tN17Module",
    "make_gr00t_n17_inputs",
    "build_gr00t_n17_adapter",
]
