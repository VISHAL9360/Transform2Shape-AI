"""VRAM-safe, thread-locked enhanced inference engine wrapping pretrained TRELLIS.2-4B weights."""

from dataclasses import asdict
from datetime import datetime
import json
import os
import sys
import threading
import time
from typing import Dict, Optional, Tuple

from .config import (
    DEFAULT_HDRI_PATH,
    DEFAULT_OUTPUT_DIR,
    PRESETS,
    QualityPreset,
    TRELLIS2_MODEL_DIR,
    TRELLIS2_REPO_DIR,
    configure_runtime_env,
    load_hdri_rgb,
)

configure_runtime_env()
if TRELLIS2_REPO_DIR not in sys.path:
    sys.path.insert(0, TRELLIS2_REPO_DIR)

import cv2
import numpy as np
from PIL import Image
import torch
import o_voxel
from trellis2.pipelines import Trellis2ImageTo3DPipeline
from trellis2.renderers import EnvMap
from trellis2.utils import render_utils

from .lora import load_lora_into_model, set_lora_scale
from .preprocessing import preprocess_product_image
from .validator import validate_glb

DEFAULT_LORA_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lora_weights")
LORA_STAGE_TO_PIPELINE_KEY = {
    "ss_flow": "sparse_structure_flow_model",
    "shape_slat": "shape_slat_flow_model_512",
    "tex_slat": "tex_slat_flow_model_512",
}


def _make_contact_sheet(renders: dict, out_path: str) -> str:
    """Build a compact 4-view x 3-channel (Shaded, BaseColor, Normal/Roughness) verification PNG."""
    n = len(renders["shaded"])
    cols = []
    for i in range(n):
        shaded = Image.fromarray(renders["shaded"][i]).resize((256, 256))
        bc = Image.fromarray(renders["base_color"][i]).resize((256, 256))
        normal = Image.fromarray(renders["normal"][i]).resize((256, 256))
        col = np.concatenate([np.asarray(shaded), np.asarray(bc), np.asarray(normal)], axis=0)
        cols.append(col)
    sheet = np.concatenate(cols, axis=1)
    Image.fromarray(sheet).save(out_path)
    return out_path


class Transform2ShapeEngine:
    """Singleton GPU inference engine enforcing single-job lock and 12 GB RTX 3060 VRAM discipline."""

    def __init__(
        self,
        model_dir: str = TRELLIS2_MODEL_DIR,
        hdri_path: str = DEFAULT_HDRI_PATH,
        lora_root: Optional[str] = DEFAULT_LORA_ROOT,
    ):
        self.model_dir = model_dir
        self.hdri_path = hdri_path
        self.lora_root = lora_root
        self._gpu_lock = threading.Lock()
        self.pipeline: Optional[Trellis2ImageTo3DPipeline] = None
        self.envmap: Optional[EnvMap] = None
        self.lora_loaded_stages: Dict[str, int] = {}

    def _load_lora_adapters(self) -> None:
        if not self.lora_root or not os.path.isdir(self.lora_root) or self.pipeline is None:
            return
        loaded: Dict[str, int] = {}
        for stage, model_key in LORA_STAGE_TO_PIPELINE_KEY.items():
            best_dir = os.path.join(self.lora_root, stage, "best")
            weights_file = os.path.join(best_dir, "adapter_model.safetensors")
            if os.path.exists(weights_file) and model_key in self.pipeline.models:
                n = load_lora_into_model(self.pipeline.models[model_key], best_dir, scale=1.0)
                loaded[stage] = n
        self.lora_loaded_stages = loaded
        if loaded:
            print(f"[Transform2ShapeEngine] Loaded LoRA adapters: {loaded}", flush=True)

    def load(self) -> None:
        if self.pipeline is not None:
            return
        with self._gpu_lock:
            if self.pipeline is not None:
                return
            t0 = time.perf_counter()
            self.pipeline = Trellis2ImageTo3DPipeline.from_pretrained(self.model_dir)
            self.pipeline.low_vram = True
            self.pipeline.cuda()
            self._load_lora_adapters()

            if os.path.exists(self.hdri_path):
                hdri_rgb = load_hdri_rgb(self.hdri_path)
                self.envmap = EnvMap(torch.tensor(hdri_rgb, dtype=torch.float32, device="cuda"))
            print(f"[Transform2ShapeEngine] Loaded pretrained TRELLIS.2-4B in {time.perf_counter() - t0:.2f}s (low_vram=True)", flush=True)

    def generate(
        self,
        image: Image.Image,
        preset_name: str = "enhanced_product",
        seed: int = 42,
        output_dir: str = DEFAULT_OUTPUT_DIR,
        job_name: Optional[str] = None,
        render_preview_sheet: bool = True,
        pad_ratio_override: Optional[float] = None,
        decimation_override: Optional[int] = None,
        texture_size_override: Optional[int] = None,
        use_lora: bool = True,
        lora_scale: float = 1.0,
    ) -> Dict:
        """Run end-to-end validation, enhanced preprocessing, 3D generation, GLB export, and QA checks."""
        if preset_name not in PRESETS:
            raise ValueError(f"Unknown preset '{preset_name}'. Valid: {list(PRESETS.keys())}")
        preset: QualityPreset = PRESETS[preset_name]
        self.load()

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        job_id = job_name or f"{ts}_{preset.name}_s{seed}"
        job_dir = os.path.join(output_dir, job_id)
        os.makedirs(job_dir, exist_ok=True)

        pad_ratio = preset.pad_ratio if pad_ratio_override is None else pad_ratio_override
        decimation = preset.decimation_target if decimation_override is None else decimation_override
        tex_sz = preset.texture_size if texture_size_override is None else texture_size_override
        baseline_crop = (preset.name == "baseline_default")

        with self._gpu_lock:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            # Stage 1: Validate & Preprocess
            t_prep0 = time.perf_counter()
            print(f"[Engine][{job_id}] Stage 1: Preprocessing image ({image.size})...", flush=True)
            model_input, rgba_preview, prep_report = preprocess_product_image(
                image=image,
                rembg_model=self.pipeline.rembg_model,
                device="cuda",
                low_vram=True,
                pad_ratio=pad_ratio,
                target_size=1024,
                baseline_crop=baseline_crop,
            )
            prep_s = time.perf_counter() - t_prep0
            print(f"[Engine][{job_id}] Stage 1 done in {prep_s:.2f}s. Stage 2: Running '{preset.pipeline_type}' (LoRA={active_lora if 'active_lora' in locals() else use_lora})...", flush=True)
            torch.cuda.empty_cache()

            cond_path = os.path.join(job_dir, "preprocessed_cond.png")
            rgba_path = os.path.join(job_dir, "foreground_rgba.png")
            model_input.save(cond_path)
            rgba_preview.save(rgba_path)

            # Toggle active LoRA adapters before inference cleanly without reloading checkpoints
            active_lora = False
            eff_scale = float(lora_scale) if use_lora else 0.0
            for stage, model_key in LORA_STAGE_TO_PIPELINE_KEY.items():
                if stage in self.lora_loaded_stages and model_key in self.pipeline.models:
                    set_lora_scale(self.pipeline.models[model_key], eff_scale)
                    if eff_scale > 0.0:
                        active_lora = True

            # Stage 2: Pretrained (+ optional LoRA) TRELLIS.2 Inference
            torch.cuda.reset_peak_memory_stats()
            t_inf0 = time.perf_counter()
            print(f"[Engine][{job_id}] Starting pipeline.run(preset={preset.name}, LoRA={active_lora})...", flush=True)
            outputs, latents = self.pipeline.run(
                model_input,
                num_samples=1,
                seed=seed,
                sparse_structure_sampler_params=preset.ss_params,
                shape_slat_sampler_params=preset.shape_slat_params,
                tex_slat_sampler_params=preset.tex_slat_params,
                preprocess_image=False,
                return_latent=True,
                pipeline_type=preset.pipeline_type,
                max_num_tokens=preset.max_num_tokens,
            )
            inf_s = time.perf_counter() - t_inf0
            peak_inf_gb = torch.cuda.max_memory_allocated() / 1e9
            print(f"[Engine][{job_id}] Stage 2 done in {inf_s:.2f}s (peak VRAM {peak_inf_gb:.2f} GB). Exporting preview + GLB...", flush=True)

            mesh = outputs[0]
            res = latents[2]
            mesh.simplify(16777216)
            torch.cuda.empty_cache()

            # Stage 3: Lightweight 4-view verification contact sheet (if requested & envmap ready)
            preview_sheet_path = None
            t_ren0 = time.perf_counter()
            if render_preview_sheet and self.envmap is not None:
                renders = render_utils.render_snapshot(
                    mesh,
                    resolution=512,
                    bg_color=(255, 255, 255),
                    offset=(-16.0 / 180.0 * np.pi, 18.0 / 180.0 * np.pi),
                    r=2.1,
                    fov=38,
                    nviews=4,
                    envmap=self.envmap,
                    verbose=False,
                )
                preview_sheet_path = _make_contact_sheet(renders, os.path.join(job_dir, "preview_sheet.png"))
                torch.cuda.empty_cache()
            ren_s = time.perf_counter() - t_ren0

            # Stage 4: Export PBR GLB via o_voxel
            torch.cuda.reset_peak_memory_stats()
            t_exp0 = time.perf_counter()
            glb_mesh = o_voxel.postprocess.to_glb(
                vertices=mesh.vertices,
                faces=mesh.faces,
                attr_volume=mesh.attrs,
                coords=mesh.coords,
                attr_layout=self.pipeline.pbr_attr_layout,
                grid_size=res,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=decimation,
                texture_size=tex_sz,
                remesh=preset.remesh,
                remesh_band=preset.remesh_band,
                remesh_project=preset.remesh_project,
                verbose=False,
            )
            glb_path = os.path.join(job_dir, f"{job_id}.glb")
            glb_mesh.export(glb_path, extension_webp=preset.extension_webp)
            exp_s = time.perf_counter() - t_exp0
            peak_exp_gb = torch.cuda.max_memory_allocated() / 1e9

            del outputs, latents, mesh, glb_mesh
            torch.cuda.empty_cache()

        # Stage 5: Geometry & PBR QA Validation (CPU)
        qa_report = validate_glb(glb_path)

        summary = {
            "job_id": job_id,
            "preset": asdict(preset),
            "lora_active": active_lora,
            "lora_scale": eff_scale if active_lora else 0.0,
            "lora_stages": list(self.lora_loaded_stages.keys()) if active_lora else [],
            "seed": seed,
            "resolved_grid_res": int(res),
            "timings_s": {
                "preprocess": round(prep_s, 2),
                "inference": round(inf_s, 2),
                "preview_render": round(ren_s, 2),
                "glb_export": round(exp_s, 2),
                "total": round(prep_s + inf_s + ren_s + exp_s, 2),
            },
            "peak_vram_gb": {
                "inference": round(peak_inf_gb, 3),
                "glb_export": round(peak_exp_gb, 3),
            },
            "paths": {
                "job_dir": job_dir,
                "glb": glb_path,
                "cond_image": cond_path,
                "foreground_rgba": rgba_path,
                "preview_sheet": preview_sheet_path,
            },
            "preprocess_report": prep_report.to_dict(),
            "qa_report": qa_report.to_dict(),
        }
        with open(os.path.join(job_dir, "report.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary
