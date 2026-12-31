"""wall-oss-1.0-nano pure-PyTorch frontend: Qwen3.5 hybrid ViT + GatedDeltaNet/FullAttn + AdaRMS action expert."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (
    ModelAdapterBundle,
    RMSNorm,
    apply_rotary_emb,
    build_rope_cache,
)


class _SegmentedViTBlock(nn.Module):
    def __init__(self, hidden_dim: int, intermediate_dim: int, num_heads: int, dtype: torch.dtype) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.norm1 = RMSNorm(hidden_dim, dtype=dtype)
        self.norm2 = RMSNorm(hidden_dim, dtype=dtype)
        self.qkv = nn.Linear(hidden_dim, hidden_dim * 3, bias=True, dtype=dtype)
        self.proj = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        self.fc1 = nn.Linear(hidden_dim, intermediate_dim, bias=True, dtype=dtype)
        self.fc2 = nn.Linear(intermediate_dim, hidden_dim, bias=True, dtype=dtype)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seq, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rotary_emb(q, cos[:, :, :seq, :], sin[:, :, :seq, :])
        k = apply_rotary_emb(k, cos[:, :, :seq, :], sin[:, :, :seq, :])
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.proj(attn.transpose(1, 2).contiguous().view(bsz, seq, dim))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))
        return x


class _GatedDeltaNetBlock(nn.Module):
    """Qwen3.5 linear recurrence block: Q/K/V + decay gate g + beta + recurrent state S_t."""

    def __init__(
        self,
        hidden_dim: int,
        intermediate_dim: int,
        num_k_heads: int = 16,
        num_v_heads: int = 16,
        head_k_dim: int = 128,
        head_v_dim: int = 128,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim

        self.in_norm = RMSNorm(hidden_dim, dtype=dtype)
        self.post_norm = RMSNorm(hidden_dim, dtype=dtype)
        self.q_proj = nn.Linear(hidden_dim, num_k_heads * head_k_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(hidden_dim, num_k_heads * head_k_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(hidden_dim, num_v_heads * head_v_dim, bias=False, dtype=dtype)
        self.g_proj = nn.Linear(hidden_dim, num_v_heads, bias=False, dtype=dtype)
        self.b_proj = nn.Linear(hidden_dim, num_v_heads, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(num_v_heads * head_v_dim, hidden_dim, bias=False, dtype=dtype)

        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False, dtype=dtype)

    def forward_recurrent(
        self,
        x: torch.Tensor,
        state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq, _ = x.shape
        h = self.in_norm(x)
        q = F.normalize(self.q_proj(h).view(bsz, seq, self.num_k_heads, self.head_k_dim), dim=-1) * (1.0 / math.sqrt(self.head_k_dim))
        k = F.normalize(self.k_proj(h).view(bsz, seq, self.num_k_heads, self.head_k_dim), dim=-1)
        v = self.v_proj(h).view(bsz, seq, self.num_v_heads, self.head_v_dim)
        g = -F.softplus(self.g_proj(h).float())  # log-decay <= 0
        beta = torch.sigmoid(self.b_proj(h).float())

        if state is None:
            s_t = torch.zeros((bsz, self.num_v_heads, self.head_k_dim, self.head_v_dim), device=x.device, dtype=torch.float32)
        else:
            s_t = state.float().clone()

        outs: list[torch.Tensor] = []
        gqa = self.num_v_heads // self.num_k_heads
        q_f = q.float().repeat_interleave(gqa, dim=2) if gqa > 1 else q.float()
        k_f = k.float().repeat_interleave(gqa, dim=2) if gqa > 1 else k.float()
        v_f = v.float()
        decay_all = torch.exp(g)

        for t in range(seq):
            q_t = q_f[:, t]  # [B, H, K]
            k_t = k_f[:, t]  # [B, H, K]
            v_t = v_f[:, t]  # [B, H, V]
            decay = decay_all[:, t][:, :, None, None]
            b_t = beta[:, t][:, :, None]
            s_t = s_t * decay
            k_dot_s = torch.matmul(k_t.unsqueeze(-2), s_t).squeeze(-2)  # [B, H, V]
            v_delta = b_t * (v_t - k_dot_s)
            s_t = s_t + k_t.unsqueeze(-1) * v_delta.unsqueeze(-2)
            o_t = torch.matmul(q_t.unsqueeze(-2), s_t).squeeze(-2)
            outs.append(o_t.to(dtype=x.dtype))

        o = torch.stack(outs, dim=1).reshape(bsz, seq, self.num_v_heads * self.head_v_dim)
        x = x + self.o_proj(o)
        h2 = self.post_norm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x, s_t.to(dtype=x.dtype)


class _Qwen35GatedFullAttnBlock(nn.Module):
    """Qwen3.5 gated full_attn with QK-norm, partial RoPE, and output sigmoid gate."""

    def __init__(
        self,
        hidden_dim: int = 2048,
        intermediate_dim: int = 6144,
        num_q_heads: int = 8,
        num_kv_heads: int = 2,
        head_dim: int = 256,
        partial_rope_dim: int = 64,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.partial_rope_dim = partial_rope_dim

        self.in_norm = RMSNorm(hidden_dim, dtype=dtype)
        self.post_norm = RMSNorm(hidden_dim, dtype=dtype)
        self.q_proj = nn.Linear(hidden_dim, num_q_heads * head_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False, dtype=dtype)
        self.attn_gate = nn.Linear(hidden_dim, num_q_heads * head_dim, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_dim, bias=False, dtype=dtype)
        self.q_norm = RMSNorm(head_dim, dtype=dtype)
        self.k_norm = RMSNorm(head_dim, dtype=dtype)

        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False, dtype=dtype)

    def forward_with_kv(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq, _ = x.shape
        h = self.in_norm(x)
        q = self.q_norm(self.q_proj(h).view(bsz, seq, self.num_q_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq, self.num_kv_heads, self.head_dim).transpose(1, 2)

        rot_d = self.partial_rope_dim
        half = rot_d // 2
        c_rot = cos[:, :, :seq, :half]
        s_rot = sin[:, :, :seq, :half]
        q_rot, q_pass = q[..., :rot_d], q[..., rot_d:]
        q1, q2 = q_rot[..., :half], q_rot[..., half:]
        q = torch.cat([q1 * c_rot - q2 * s_rot, q2 * c_rot + q1 * s_rot, q_pass], dim=-1)
        k_rot, k_pass = k[..., :rot_d], k[..., rot_d:]
        k1, k2 = k_rot[..., :half], k_rot[..., half:]
        k = torch.cat([k1 * c_rot - k2 * s_rot, k2 * c_rot + k1 * s_rot, k_pass], dim=-1)

        gqa = self.num_q_heads // self.num_kv_heads
        attn = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(gqa, dim=1),
            v.repeat_interleave(gqa, dim=1),
            is_causal=True,
        )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seq, self.num_q_heads * self.head_dim)
        gated = attn * torch.sigmoid(self.attn_gate(h))
        x = x + self.o_proj(gated)

        h2 = self.post_norm(x)
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x, k, v


class _AdaRMSActionBlock(nn.Module):
    """Action expert block with AdaRMS conditioning, attending to full-attn prefix KV caches."""

    def __init__(
        self,
        hidden_dim: int = 1024,
        ffn_dim: int = 2048,
        adarms_cond_dim: int = 1024,
        num_q_heads: int = 8,
        num_kv_heads: int = 2,
        head_dim: int = 256,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.norm1 = RMSNorm(hidden_dim, dtype=dtype)
        self.norm2 = RMSNorm(hidden_dim, dtype=dtype)
        self.ada_scale = nn.Linear(adarms_cond_dim, hidden_dim * 2, bias=True, dtype=dtype)
        self.q_proj = nn.Linear(hidden_dim, num_q_heads * head_dim, bias=False, dtype=dtype)
        self.k_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False, dtype=dtype)
        self.v_proj = nn.Linear(hidden_dim, num_kv_heads * head_dim, bias=False, dtype=dtype)
        self.o_proj = nn.Linear(num_q_heads * head_dim, hidden_dim, bias=False, dtype=dtype)
        self.gate_proj = nn.Linear(hidden_dim, ffn_dim, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_dim, ffn_dim, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(ffn_dim, hidden_dim, bias=False, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        t_cond: torch.Tensor,
        k_prefix: torch.Tensor,
        v_prefix: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_a, _ = x.shape
        s1, s2 = self.ada_scale(t_cond).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + s1.unsqueeze(1))
        q = self.q_proj(h).view(bsz, seq_a, self.num_q_heads, self.head_dim).transpose(1, 2)
        k_a = self.k_proj(h).view(bsz, seq_a, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v_a = self.v_proj(h).view(bsz, seq_a, self.num_kv_heads, self.head_dim).transpose(1, 2)
        k_all = torch.cat([k_prefix, k_a], dim=2)
        v_all = torch.cat([v_prefix, v_a], dim=2)
        gqa = self.num_q_heads // self.num_kv_heads
        attn = F.scaled_dot_product_attention(
            q,
            k_all.repeat_interleave(gqa, dim=1),
            v_all.repeat_interleave(gqa, dim=1),
            is_causal=False,
        )
        x = x + self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seq_a, self.num_q_heads * self.head_dim))
        h2 = self.norm2(x) * (1.0 + s2.unsqueeze(1))
        x = x + self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x


class WallOss10NanoModule(nn.Module):
    """Pure-PyTorch Qwen3.5 Hybrid VLA (Segmented ViT + GatedDeltaNet/FullAttn + AdaRMS Action Expert)."""

    def __init__(
        self,
        num_vit_layers: int = 24,
        num_backbone_layers: int = 24,
        full_attn_interval: int = 4,
        vit_hidden_dim: int = 1024,
        vit_intermediate_dim: int = 4096,
        vit_num_heads: int = 16,
        bb_hidden_dim: int = 2048,
        bb_intermediate_dim: int = 6144,
        full_num_q_heads: int = 8,
        full_num_kv_heads: int = 2,
        full_head_dim: int = 256,
        partial_rope_dim: int = 64,
        deltanet_num_k_heads: int = 16,
        deltanet_num_v_heads: int = 16,
        deltanet_head_k_dim: int = 128,
        deltanet_head_v_dim: int = 128,
        action_hidden_dim: int = 1024,
        action_intermediate_dim: int = 2048,
        adarms_cond_dim: int = 1024,
        num_steps: int = 10,
        horizon: int = 16,
        action_dim: int = 26,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.num_steps = num_steps
        self.horizon = horizon
        self.action_dim = action_dim
        self.full_attn_interval = full_attn_interval
        self.vit_head_dim = vit_hidden_dim // vit_num_heads
        self.partial_rope_dim = partial_rope_dim
        self.adarms_cond_dim = adarms_cond_dim

        self.patch_embed = nn.Conv2d(3, vit_hidden_dim, kernel_size=14, stride=14, bias=True, dtype=dtype)
        self.vit_blocks = nn.ModuleList(
            [
                _SegmentedViTBlock(vit_hidden_dim, vit_intermediate_dim, vit_num_heads, dtype=dtype)
                for _ in range(num_vit_layers)
            ]
        )
        self.merger_proj = nn.Linear(vit_hidden_dim * 4, bb_hidden_dim, bias=True, dtype=dtype)
        self.embed_tokens = nn.Embedding(4096, bb_hidden_dim, dtype=dtype)

        self.backbone_layers = nn.ModuleList()
        self.is_full_attn: list[bool] = []
        for idx in range(num_backbone_layers):
            is_full = ((idx + 1) % full_attn_interval == 0)
            self.is_full_attn.append(is_full)
            if is_full:
                self.backbone_layers.append(
                    _Qwen35GatedFullAttnBlock(
                        bb_hidden_dim,
                        bb_intermediate_dim,
                        num_q_heads=full_num_q_heads,
                        num_kv_heads=full_num_kv_heads,
                        head_dim=full_head_dim,
                        partial_rope_dim=partial_rope_dim,
                        dtype=dtype,
                    )
                )
            else:
                self.backbone_layers.append(
                    _GatedDeltaNetBlock(
                        bb_hidden_dim,
                        bb_intermediate_dim,
                        num_k_heads=deltanet_num_k_heads,
                        num_v_heads=deltanet_num_v_heads,
                        head_k_dim=deltanet_head_k_dim,
                        head_v_dim=deltanet_head_v_dim,
                        dtype=dtype,
                    )
                )

        num_full = sum(1 for f in self.is_full_attn if f)
        self.action_in = nn.Linear(action_dim, action_hidden_dim, bias=True, dtype=dtype)
        self.time_mlp = nn.Sequential(
            nn.Linear(adarms_cond_dim, adarms_cond_dim, bias=True, dtype=dtype),
            nn.SiLU(),
            nn.Linear(adarms_cond_dim, adarms_cond_dim, bias=True, dtype=dtype),
        )
        self.action_blocks = nn.ModuleList(
            [
                _AdaRMSActionBlock(
                    hidden_dim=action_hidden_dim,
                    ffn_dim=action_intermediate_dim,
                    adarms_cond_dim=adarms_cond_dim,
                    num_q_heads=full_num_q_heads,
                    num_kv_heads=full_num_kv_heads,
                    head_dim=full_head_dim,
                    dtype=dtype,
                )
                for _ in range(num_full)
            ]
        )
        self.action_norm = RMSNorm(action_hidden_dim, dtype=dtype)
        self.action_out = nn.Linear(action_hidden_dim, action_dim, bias=True, dtype=dtype)

    def encode_prefix(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        deltanet_states: Optional[list[torch.Tensor]] = None,
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[torch.Tensor]]:
        # pixel_values: [B*Cams, 3, H, W], input_ids: [B, txt_tokens]
        bsz = input_ids.shape[0]
        p = self.patch_embed(pixel_values)
        b_c, d_v, gh, gw = p.shape
        vis = p.flatten(2).transpose(1, 2)
        cos_v, sin_v = build_rope_cache(vis.shape[1], self.vit_head_dim, device=vis.device, dtype=vis.dtype)
        for blk in self.vit_blocks:
            vis = blk(vis, cos_v, sin_v)
        vis = vis.view(b_c, gh // 2, 2, gw // 2, 2, d_v).permute(0, 1, 3, 2, 4, 5).reshape(bsz, -1, d_v * 4)
        vis = self.merger_proj(vis)

        txt = self.embed_tokens(input_ids)
        h = torch.cat([vis, txt], dim=1)
        cos_p, sin_p = build_rope_cache(h.shape[1], self.partial_rope_dim, device=h.device, dtype=h.dtype)

        full_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        new_states: list[torch.Tensor] = []
        rec_idx = 0
        for layer, is_full in zip(self.backbone_layers, self.is_full_attn):
            if is_full:
                h, k, v = layer.forward_with_kv(h, cos_p, sin_p)
                full_kvs.append((k, v))
            else:
                st = deltanet_states[rec_idx] if deltanet_states and rec_idx < len(deltanet_states) else None
                h, st_out = layer.forward_recurrent(h, st)
                new_states.append(st_out)
                rec_idx += 1
        return full_kvs, new_states

    def solve_actions(
        self,
        full_kvs: list[tuple[torch.Tensor, torch.Tensor]],
        init_noise: torch.Tensor,
    ) -> torch.Tensor:
        x = init_noise
        dt = 1.0 / float(max(1, self.num_steps))
        half = self.adarms_cond_dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device, dtype=torch.float32) / float(half))

        for step_idx in range(self.num_steps):
            t_s = torch.full((x.shape[0],), float(step_idx) * dt, device=x.device, dtype=torch.float32)
            ang = t_s[:, None] * freqs[None, :]
            t_sin = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).to(dtype=x.dtype)
            t_cond = self.time_mlp(t_sin)

            h = self.action_in(x)
            for blk, (k_p, v_p) in zip(self.action_blocks, full_kvs):
                h = blk(h, t_cond, k_p, v_p)
            vel = self.action_out(self.action_norm(h))
            x = (x.float() + dt * vel.float()).to(dtype=x.dtype)
        return x

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        init_noise: torch.Tensor,
    ) -> torch.Tensor:
        full_kvs, _ = self.encode_prefix(pixel_values, input_ids)
        return self.solve_actions(full_kvs, init_noise)


def make_wall_oss_10_nano_inputs(
    batch_size: int = 1,
    seq_len: int = 32,
    horizon: int = 16,
    action_dim: int = 26,
    num_cameras: int = 3,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 202611,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "pixel_values": torch.randn((num_cameras * batch_size, 3, 224, 224), generator=gen, dtype=dtype) * 0.5,
        "input_ids": torch.randint(0, 4096, (batch_size, seq_len), generator=gen, dtype=torch.long),
        "init_noise": torch.randn((batch_size, horizon, action_dim), generator=gen, dtype=dtype) * 0.25,
    }


def build_wall_oss_10_nano_adapter(
    compact: bool = False,
    batch_size: int = 1,
    seq_len: int = 32,
    num_steps: Optional[int] = None,
    horizon: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 202610,
) -> ModelAdapterBundle:
    torch.manual_seed(seed)
    action_dim = 26
    if compact:
        num_vit = 2
        num_bb = 4
        num_cameras = 2
        steps = 5 if num_steps is None else num_steps
        vit_h, vit_inter, vit_heads = 768, 2048, 12
        bb_h, bb_inter = 1024, 3072
        full_q, full_kv, full_hd = 8, 2, 128
        dn_k, dn_v, dn_kd, dn_vd = 8, 8, 64, 64
        act_h, act_ffn, cond_dim = 512, 1536, 512
    else:
        num_vit = 24
        num_bb = 24
        num_cameras = 3
        steps = 10 if num_steps is None else num_steps
        vit_h, vit_inter, vit_heads = 1024, 4096, 16
        bb_h, bb_inter = 2048, 6144
        full_q, full_kv, full_hd = 8, 2, 256
        dn_k, dn_v, dn_kd, dn_vd = 16, 16, 128, 128
        act_h, act_ffn, cond_dim = 1024, 2048, 1024

    mod = WallOss10NanoModule(
        num_vit_layers=num_vit,
        num_backbone_layers=num_bb,
        full_attn_interval=4,
        vit_hidden_dim=vit_h,
        vit_intermediate_dim=vit_inter,
        vit_num_heads=vit_heads,
        bb_hidden_dim=bb_h,
        bb_intermediate_dim=bb_inter,
        full_num_q_heads=full_q,
        full_num_kv_heads=full_kv,
        full_head_dim=full_hd,
        partial_rope_dim=64,
        deltanet_num_k_heads=dn_k,
        deltanet_num_v_heads=dn_v,
        deltanet_head_k_dim=dn_kd,
        deltanet_head_v_dim=dn_vd,
        action_hidden_dim=act_h,
        action_intermediate_dim=act_ffn,
        adarms_cond_dim=cond_dim,
        num_steps=steps,
        horizon=horizon,
        action_dim=action_dim,
        dtype=dtype,
    )
    mod.eval()

    sample_inputs = make_wall_oss_10_nano_inputs(
        batch_size=batch_size,
        seq_len=seq_len,
        horizon=horizon,
        action_dim=action_dim,
        num_cameras=num_cameras,
        dtype=dtype,
        seed=seed + 1,
    )
    num_rec = sum(1 for f in mod.is_full_attn if not f)
    state_init = {
        "deltanet_states": torch.zeros((num_rec, batch_size, dn_v, dn_kd, dn_vd), dtype=dtype),
    }

    return ModelAdapterBundle(
        model_id="wall-oss-1.0-nano",
        weight_source="exact_arch_synthetic",
        module=mod,
        sample_inputs=sample_inputs,
        action_dim=action_dim,
        horizon=horizon,
        num_steps=steps,
        batch_size=batch_size,
        input_order=("pixel_values", "input_ids", "init_noise"),
        dynamic_axes={
            "pixel_values": {0: "cam_batch"},
            "input_ids": {0: "batch"},
            "init_noise": {0: "batch"},
        },
        state_init=state_init,
        config={
            "num_vit_layers": num_vit,
            "vit_hidden_size": vit_h,
            "vit_intermediate_size": vit_inter,
            "vit_num_heads": vit_heads,
            "num_backbone_layers": num_bb,
            "hidden_size": bb_h,
            "intermediate_size": bb_inter,
            "full_attn_interval": 4,
            "num_q_heads": full_q,
            "num_kv_heads": full_kv,
            "head_dim": full_hd,
            "partial_rope_dim": 64,
            "deltanet_num_k_heads": dn_k,
            "deltanet_num_v_heads": dn_v,
            "deltanet_head_k_dim": dn_kd,
            "deltanet_head_v_dim": dn_vd,
            "action_hidden_size": act_h,
            "action_mlp_intermediate_size": act_ffn,
            "adarms_cond_dim": cond_dim,
            "num_steps": steps,
            "num_cameras": num_cameras,
        },
        metadata={
            "hybrid_deltanet": True,
            "num_cameras": num_cameras,
            "ode_integrator": "euler",
        },
        compact=compact,
    )


__all__ = [
    "WallOss10NanoModule",
    "make_wall_oss_10_nano_inputs",
    "build_wall_oss_10_nano_adapter",
]
