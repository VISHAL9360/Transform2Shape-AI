"""Runtime environment, paths, and empirically calibrated RTX 3060 quality presets."""

from dataclasses import dataclass
import os
from typing import Dict


def configure_runtime_env() -> None:
    """Configure Windows CUDA, Hugging Face cache, and attention backend defaults before Torch imports."""
    os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("HF_HOME", r"G:\t2s_env\cache\huggingface")
    os.environ.setdefault("HF_HUB_CACHE", r"G:\t2s_env\cache\huggingface\hub")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "0")
    os.environ.setdefault("ATTN_BACKEND", "xformers")
    os.environ.setdefault("SPARSE_ATTN_BACKEND", "xformers")


TRELLIS2_MODEL_DIR = r"G:\t2s_env\models\TRELLIS.2-4B"
TRELLIS2_REPO_DIR = r"G:\t2s_env\vendor\TRELLIS.2"
DEFAULT_OUTPUT_DIR = r"G:\vishal k\transform2shape\outputs"
DEFAULT_HDRI_PATH = os.path.join(TRELLIS2_REPO_DIR, "assets", "hdri", "forest.exr")


@dataclass(frozen=True)
class QualityPreset:
    name: str
    description: str
    pipeline_type: str
    max_num_tokens: int
    ss_params: Dict
    shape_slat_params: Dict
    tex_slat_params: Dict
    decimation_target: int
    texture_size: int
    remesh: bool
    remesh_band: float
    remesh_project: float
    extension_webp: bool
    pad_ratio: float


PRESETS: Dict[str, QualityPreset] = {
    "baseline_default": QualityPreset(
        name="baseline_default",
        description="Upstream TRELLIS.2 1024_cascade defaults capped at 16384 tokens for 12 GB RTX 3060.",
        pipeline_type="1024_cascade",
        max_num_tokens=16384,
        ss_params={"steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.7, "rescale_t": 5.0},
        shape_slat_params={"steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.5, "rescale_t": 3.0},
        tex_slat_params={"steps": 12, "guidance_strength": 1.0, "guidance_rescale": 0.0, "rescale_t": 3.0},
        decimation_target=300_000,
        texture_size=2048,
        remesh=True,
        remesh_band=1.0,
        remesh_project=0.0,
        extension_webp=True,
        pad_ratio=0.0,
    ),
    "quick_preview_512": QualityPreset(
        name="quick_preview_512",
        description="Ultra-fast ~45-60s 512 LoRA preview: 12 steps, 120k faces, 1024px PBR textures.",
        pipeline_type="512",
        max_num_tokens=12288,
        ss_params={"steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.7, "rescale_t": 5.0},
        shape_slat_params={"steps": 12, "guidance_strength": 7.5, "guidance_rescale": 0.5, "rescale_t": 3.0},
        tex_slat_params={"steps": 12, "guidance_strength": 1.6, "guidance_rescale": 0.2, "rescale_t": 3.0},
        decimation_target=120_000,
        texture_size=1024,
        remesh=True,
        remesh_band=1.0,
        remesh_project=0.10,
        extension_webp=False,
        pad_ratio=0.12,
    ),
    "fast_512": QualityPreset(
        name="fast_512",
        description="Fast ~70-90s 512 mode with full 3-stage LoRA, enhanced framing, 16-step sampling, and 2048px PNG GLB export.",
        pipeline_type="512",
        max_num_tokens=16384,
        ss_params={"steps": 16, "guidance_strength": 7.5, "guidance_rescale": 0.7, "rescale_t": 5.0},
        shape_slat_params={"steps": 16, "guidance_strength": 7.5, "guidance_rescale": 0.5, "rescale_t": 3.0},
        tex_slat_params={"steps": 16, "guidance_strength": 1.6, "guidance_rescale": 0.2, "rescale_t": 3.0},
        decimation_target=250_000,
        texture_size=2048,
        remesh=True,
        remesh_band=1.0,
        remesh_project=0.15,
        extension_webp=False,
        pad_ratio=0.12,
    ),
    "enhanced_product": QualityPreset(
        name="enhanced_product",
        description="Windows 12 GB RTX 3060 high-detail 1024_cascade mode (capped at 14336 tokens to avoid shared-VRAM slowdown), 18/16/18 steps, 2048px PNG PBR textures.",
        pipeline_type="1024_cascade",
        max_num_tokens=14336,
        ss_params={"steps": 18, "guidance_strength": 7.5, "guidance_rescale": 0.7, "rescale_t": 5.0},
        shape_slat_params={"steps": 16, "guidance_strength": 7.5, "guidance_rescale": 0.5, "rescale_t": 3.0},
        tex_slat_params={"steps": 18, "guidance_strength": 1.6, "guidance_rescale": 0.25, "rescale_t": 3.0},
        decimation_target=350_000,
        texture_size=2048,
        remesh=True,
        remesh_band=1.0,
        remesh_project=0.15,
        extension_webp=False,
        pad_ratio=0.12,
    ),
    "ultra_product_1024": QualityPreset(
        name="ultra_product_1024",
        description="Maximum 12 GB VRAM detail mode: 1024_cascade (16384 tokens), 20/18/20 steps, 450k faces, 4096px PBR textures.",
        pipeline_type="1024_cascade",
        max_num_tokens=16384,
        ss_params={"steps": 20, "guidance_strength": 7.5, "guidance_rescale": 0.7, "rescale_t": 5.0},
        shape_slat_params={"steps": 18, "guidance_strength": 7.5, "guidance_rescale": 0.5, "rescale_t": 3.0},
        tex_slat_params={"steps": 20, "guidance_strength": 1.6, "guidance_rescale": 0.25, "rescale_t": 3.0},
        decimation_target=450_000,
        texture_size=4096,
        remesh=True,
        remesh_band=1.0,
        remesh_project=0.15,
        extension_webp=False,
        pad_ratio=0.12,
    ),
}


def load_hdri_rgb(path: str):
    """Load an OpenEXR HDRI environment map as non-negative float32 RGB ndarray (H, W, 3)."""
    import numpy as np
    import OpenEXR

    with OpenEXR.File(path) as exr:
        chs = exr.channels()
        if "RGB" in chs:
            rgb = np.asarray(chs["RGB"].pixels, dtype=np.float32)
        elif all(k in chs for k in ("R", "G", "B")):
            rgb = np.stack([chs["R"].pixels, chs["G"].pixels, chs["B"].pixels], axis=-1).astype(np.float32)
        else:
            raise KeyError(f"Unsupported EXR channels in {path}: {list(chs.keys())}")
    return np.clip(np.nan_to_num(rgb, nan=0.0, posinf=65504.0, neginf=0.0), 0.0, None)
