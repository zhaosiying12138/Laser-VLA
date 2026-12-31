"""SyntheticDualFlowVLA: 5th unseen pure-PyTorch VLA model to verify zero specialization."""

from __future__ import annotations

import torch
import torch.nn as nn

from .common import GQAProjectorBlock, ModelAdapterBundle, RMSNorm, VisionPatchBlock


class SyntheticDualFlowVLA(nn.Module):
    """5th unseen VLA architecture exercising multi-layer ViT + GQA backbone + iterative action solver."""

    def __init__(
        self,
        num_enc_layers: int = 2,
        num_bb_layers: int = 1,
        num_act_layers: int = 1,
        horizon: int = 12,
        action_dim: int = 14,
        num_steps: int = 3,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.num_steps = num_steps

        self.patch_embed = nn.Conv2d(3, 512, kernel_size=16, stride=16, bias=True, dtype=dtype)
        self.enc_blocks = nn.ModuleList([VisionPatchBlock(512, 1024, 8, dtype=dtype) for _ in range(num_enc_layers)])
        self.merge = nn.Linear(512 * 4, 768, bias=True, dtype=dtype)
        self.embed_tokens = nn.Embedding(2048, 768, dtype=dtype)
        self.bb_blocks = nn.ModuleList([GQAProjectorBlock(768, 1536, 8, 2, 96, dtype=dtype) for _ in range(num_bb_layers)])

        self.robot_cfg_table = nn.Parameter(torch.randn(8, action_dim, 512, dtype=dtype) * 0.02)
        self.act_blocks = nn.ModuleList([GQAProjectorBlock(512, 1024, 8, 2, 64, dtype=dtype) for _ in range(num_act_layers)])
        self.cond_proj = nn.Linear(768, 512, bias=True, dtype=dtype)
        self.out_norm = RMSNorm(512, dtype=dtype)
        self.out_head = nn.Linear(512, action_dim, bias=True, dtype=dtype)

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor, init_noise: torch.Tensor) -> torch.Tensor:
        bsz = input_ids.shape[0]
        p = self.patch_embed(pixel_values)
        b_c, d, gh, gw = p.shape
        vis = p.flatten(2).transpose(1, 2)
        for blk in self.enc_blocks:
            vis = blk(vis)
        vis = self.merge(vis.view(b_c, gh // 2, 2, gw // 2, 2, d).permute(0, 1, 3, 2, 4, 5).reshape(bsz, -1, d * 4))
        h_bb = torch.cat([vis, self.embed_tokens(input_ids)], dim=1)
        for blk in self.bb_blocks:
            h_bb = blk(h_bb)
        cond = self.cond_proj(h_bb.mean(dim=1, keepdim=True))

        x = init_noise
        dt = 1.0 / float(max(1, self.num_steps))
        w_emb = self.robot_cfg_table[2]
        for _ in range(self.num_steps):
            h = x @ w_emb + cond
            for act_blk in self.act_blocks:
                h = act_blk(h)
            vel = self.out_head(self.out_norm(h))
            x = (x.float() + dt * vel.float()).to(dtype=x.dtype)
        return x


def make_synthetic_fifth_inputs(
    batch_size: int = 1,
    seq_len: int = 24,
    horizon: int = 12,
    action_dim: int = 14,
    num_cameras: int = 1,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 99906,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "pixel_values": torch.randn((num_cameras * batch_size, 3, 224, 224), generator=gen, dtype=dtype) * 0.5,
        "input_ids": torch.randint(0, 2048, (batch_size, seq_len), generator=gen, dtype=torch.long),
        "init_noise": torch.randn((batch_size, horizon, action_dim), generator=gen, dtype=dtype) * 0.25,
    }


def build_synthetic_fifth_adapter(
    compact: bool = False,
    batch_size: int = 1,
    seq_len: int = 24,
    num_steps: int = 3,
    horizon: int = 12,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 99905,
) -> ModelAdapterBundle:
    torch.manual_seed(seed)
    action_dim = 14
    num_enc = 2 if compact else 6
    num_bb = 1 if compact else 4
    num_act = 1 if compact else 2

    mod = SyntheticDualFlowVLA(
        num_enc_layers=num_enc,
        num_bb_layers=num_bb,
        num_act_layers=num_act,
        horizon=horizon,
        action_dim=action_dim,
        num_steps=num_steps,
        dtype=dtype,
    )
    with torch.no_grad():
        for name, p in mod.named_parameters():
            if "norm" not in name and p.ndim >= 2:
                nn.init.normal_(p, mean=0.0, std=0.02)
    mod.eval()

    sample_inputs = make_synthetic_fifth_inputs(
        batch_size=batch_size,
        seq_len=seq_len,
        horizon=horizon,
        action_dim=action_dim,
        dtype=dtype,
        seed=seed + 1,
    )
    return ModelAdapterBundle(
        model_id="synthetic-fifth",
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
        state_init={"s_rec_state": torch.zeros((batch_size, 8, 48, 48), dtype=dtype)},
        config={
            "num_enc_layers": num_enc,
            "num_bb_layers": num_bb,
            "num_act_layers": num_act,
            "num_steps": num_steps,
        },
        metadata={"unseen_fifth_model": True, "num_cameras": 1, "ode_integrator": "midpoint"},
        compact=compact,
    )


__all__ = [
    "SyntheticDualFlowVLA",
    "make_synthetic_fifth_inputs",
    "build_synthetic_fifth_adapter",
]
