"""laser_vla_models: Pure-PyTorch VLA model definitions and real-weight loaders for MLIR/IREE export."""

from .common import (
    GQAProjectorBlock,
    ModelAdapterBundle,
    RMSNorm,
    VisionPatchBlock,
    VlaModelBundle,
    apply_rotary_emb,
    build_rope_cache,
    load_json_config,
    load_safetensors_weights,
    load_torch_state,
    release_cuda_memory,
    resolve_existing_dir,
)
from .gr00t_n17 import (
    COSMOS_HUB_CANDIDATES,
    DEFAULT_COSMOS_HUB_ROOT,
    Gr00tN17Module,
    build_gr00t_n17_adapter,
    make_gr00t_n17_inputs,
    resolve_cosmos_snapshot_dir,
)
from .pi05 import Pi05Module, build_pi05_adapter, make_pi05_inputs
from .registry import ALL_MODEL_IDS, MODEL_IDS, build_model_adapter
from .synthetic_fifth import (
    SyntheticDualFlowVLA,
    build_synthetic_fifth_adapter,
    make_synthetic_fifth_inputs,
)
from .wall_oss_05 import (
    DEFAULT_WALL_OSS_05_DIR,
    WALL_OSS_05_CANDIDATES,
    WallOss05Module,
    build_wall_oss_05_adapter,
    make_wall_oss_05_inputs,
    resolve_wall_oss_05_dir,
)
from .wall_oss_10_nano import (
    WallOss10NanoModule,
    build_wall_oss_10_nano_adapter,
    make_wall_oss_10_nano_inputs,
)

__all__ = [
    "MODEL_IDS",
    "ALL_MODEL_IDS",
    "build_model_adapter",
    "ModelAdapterBundle",
    "VlaModelBundle",
    "load_json_config",
    "resolve_existing_dir",
    "load_safetensors_weights",
    "load_torch_state",
    "release_cuda_memory",
    "RMSNorm",
    "apply_rotary_emb",
    "build_rope_cache",
    "GQAProjectorBlock",
    "VisionPatchBlock",
    "DEFAULT_WALL_OSS_05_DIR",
    "WALL_OSS_05_CANDIDATES",
    "resolve_wall_oss_05_dir",
    "WallOss05Module",
    "make_wall_oss_05_inputs",
    "build_wall_oss_05_adapter",
    "WallOss10NanoModule",
    "make_wall_oss_10_nano_inputs",
    "build_wall_oss_10_nano_adapter",
    "DEFAULT_COSMOS_HUB_ROOT",
    "COSMOS_HUB_CANDIDATES",
    "resolve_cosmos_snapshot_dir",
    "Gr00tN17Module",
    "make_gr00t_n17_inputs",
    "build_gr00t_n17_adapter",
    "Pi05Module",
    "make_pi05_inputs",
    "build_pi05_adapter",
    "SyntheticDualFlowVLA",
    "make_synthetic_fifth_inputs",
    "build_synthetic_fifth_adapter",
]
