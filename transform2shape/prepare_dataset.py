"""Pure-Python multi-view PBR renderer and O-Voxel latent encoder for Transform2Shape LoRA training.

Produces leak-free, object-level train/val splits on G:\\t2s_datasets\\processed_lora\\ using only
curated Y-up PBR datasets (ABO, PolyHaven, TexVerse-1K), leaving Google Scanned Objects (GSO)
100% untouched as unseen real-world evaluation photography.
"""

import argparse
import glob
import gzip
import json
import multiprocessing as mp
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

from .config import TRELLIS2_MODEL_DIR, TRELLIS2_REPO_DIR, configure_runtime_env, load_hdri_rgb

configure_runtime_env()
if TRELLIS2_REPO_DIR not in sys.path:
    sys.path.insert(0, TRELLIS2_REPO_DIR)

import numpy as np
import pandas as pd
from PIL import Image
import torch
import trimesh

from o_voxel.convert import mesh_to_flexible_dual_grid, textured_mesh_to_volumetric_attr
from trellis2 import models
from trellis2.modules import sparse as sp
from trellis2.modules.image_feature_extractor import DinoV3FeatureExtractor
from trellis2.renderers import EnvMap, PbrMeshRenderer
from trellis2.representations.mesh.base import (
    AlphaMode,
    MeshWithPbrMaterial,
    PbrMaterial,
    Texture,
    TextureFilterMode,
    TextureWrapMode,
)
from trellis2.utils.render_utils import yaw_pitch_r_fov_to_extrinsics_intrinsics


OUT_ROOT = r"G:\t2s_datasets\processed_lora"
INDEX_CSV = r"G:\t2s_datasets\metadata\unified_dataset_index.csv"
ABO_META_CSV = r"G:\t2s_datasets\metadata\trellis500k_ABO.csv"
ABO_LISTINGS_GLOB = r"G:\t2s_datasets\metadata\abo_listings\listings\metadata\listings_*.json.gz"
HDRI_DIR = os.path.join(TRELLIS2_REPO_DIR, "assets", "hdri")
SS_ENC_PATH = r"G:\t2s_env\models\TRELLIS-image-large\ckpts\ss_enc_conv3d_16l8_fp16"
SHAPE_ENC_PATH = os.path.join(TRELLIS2_MODEL_DIR, "ckpts", "shape_enc_next_dc_f16c32_fp16")
TEX_ENC_PATH = os.path.join(TRELLIS2_MODEL_DIR, "ckpts", "tex_enc_next_dc_f16c32_fp16")
DINOV3_DIR = r"G:\t2s_env\models\dinov3-vitl16-pretrain-lvd1689m"

EXCLUDED_NAME_KEYWORDS = (
    "jbl_charge",
    "toaster",
    "tr3500sd",
    "billfish_boat_shoe",
    "jansport",
)


def _load_abo_enrichment() -> Tuple[Dict[str, float], Dict[str, str]]:
    """Load TRELLIS-500K ABO aesthetic scores and Amazon ABO item product_type tags."""
    score_by_uid: Dict[str, float] = {}
    if os.path.exists(ABO_META_CSV):
        abo_df = pd.read_csv(ABO_META_CSV, usecols=["file_identifier", "aesthetic_score"])
        for fid, sc in zip(abo_df["file_identifier"], abo_df["aesthetic_score"]):
            uid = os.path.splitext(os.path.basename(str(fid)))[0]
            score_by_uid[uid] = float(sc)

    ptype_by_uid: Dict[str, str] = {}
    for gz_path in sorted(glob.glob(ABO_LISTINGS_GLOB)):
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                uid = rec.get("item_id")
                if not uid:
                    continue
                pt = rec.get("product_type")
                if isinstance(pt, list) and pt:
                    val = pt[0].get("value", "amazon_product")
                elif isinstance(pt, str):
                    val = pt
                else:
                    val = "amazon_product"
                ptype_by_uid[uid] = str(val).lower()
    return score_by_uid, ptype_by_uid


def select_curated_objects(
    abo_count: int = 150,
    polyhaven_count: int = 60,
    texverse_count: int = 90,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> pd.DataFrame:
    """Build a balanced, stratified multi-category train/val manifest excluding GSO test objects."""
    rng = np.random.default_rng(seed)
    df = pd.read_csv(INDEX_CSV)

    lower_uid = df["uid"].astype(str).str.lower()
    mask_clean = ~lower_uid.apply(lambda u: any(k in u for k in EXCLUDED_NAME_KEYWORDS))
    df = df[mask_clean].copy()
    df = df[df["local_path"].apply(lambda p: isinstance(p, str) and os.path.exists(p))].copy()

    score_by_uid, ptype_by_uid = _load_abo_enrichment()
    selected_rows: List[pd.DataFrame] = []

    # 1. ABO: diversify across product_type & prefer high aesthetic_score (>= 4.2)
    abo = df[(df["source_dataset"] == "ABO") & (df["size_bytes"] >= 100_000) & (df["size_bytes"] <= 45_000_000)].copy()
    abo["aesthetic_score"] = abo["uid"].map(lambda u: score_by_uid.get(u, 4.5))
    abo["rich_category"] = abo["uid"].map(lambda u: ptype_by_uid.get(u, "amazon_product"))
    abo = abo[abo["aesthetic_score"] >= 4.2].sort_values("aesthetic_score", ascending=False)
    abo_picks = []
    buckets = {cat: grp.index.tolist() for cat, grp in abo.groupby("rich_category", sort=False)}
    cat_keys = sorted(buckets.keys())
    rng.shuffle(cat_keys)
    while len(abo_picks) < min(abo_count, len(abo)):
        progressed = False
        for k in cat_keys:
            if buckets[k]:
                abo_picks.append(buckets[k].pop(0))
                progressed = True
                if len(abo_picks) >= min(abo_count, len(abo)):
                    break
        if not progressed:
            break
    selected_rows.append(abo.loc[abo_picks])

    # 2. PolyHaven 4K: CC0 high-detail PBR props/furniture/vessels across categories (skip foliage heavy outliers)
    ph = df[(df["source_dataset"] == "PolyHaven") & (df["size_bytes"] <= 45_000_000)].copy()
    ph["aesthetic_score"] = 5.5
    ph["rich_category"] = ph["category"].fillna("polyhaven_prop").astype(str)
    ph_picks = []
    ph_buckets = {cat: grp.index.tolist() for cat, grp in ph.groupby("rich_category", sort=False)}
    ph_keys = sorted(ph_buckets.keys())
    rng.shuffle(ph_keys)
    for k in ph_keys:
        rng.shuffle(ph_buckets[k])
    while len(ph_picks) < min(polyhaven_count, len(ph)):
        progressed = False
        for k in ph_keys:
            if ph_buckets[k]:
                ph_picks.append(ph_buckets[k].pop(0))
                progressed = True
                if len(ph_picks) >= min(polyhaven_count, len(ph)):
                    break
        if not progressed:
            break
    selected_rows.append(ph.loc[ph_picks])

    # 3. TexVerse-1K: curated PBR .glb subset bounded in size
    tv = df[
        (df["source_dataset"] == "TexVerse-1K")
        & (df["size_bytes"] >= 400_000)
        & (df["size_bytes"] <= 22_000_000)
    ].copy()
    tv["aesthetic_score"] = 5.0
    tv["rich_category"] = "texverse_pbr"
    if len(tv) > texverse_count:
        tv = tv.sample(n=texverse_count, random_state=seed)
    selected_rows.append(tv)

    # Stratified train/val assignment by object UID so views never leak across splits
    parts: List[pd.DataFrame] = []
    for part in selected_rows:
        p = part.copy().reset_index(drop=True)
        idx = np.arange(len(p))
        rng.shuffle(idx)
        n_val = max(2, int(round(len(p) * val_ratio)))
        val_set = set(idx[:n_val].tolist())
        p["split"] = ["val" if i in val_set else "train" for i in range(len(p))]
        parts.append(p)

    return pd.concat(parts, ignore_index=True)


def _safe_pil_to_tensor(img: Optional[Image.Image], channels: int, device: str) -> Optional[torch.Tensor]:
    if img is None:
        return None
    if channels == 3:
        arr = np.asarray(img.convert("RGBA"), dtype=np.float32)[..., :3] / 255.0
        return torch.from_numpy(arr).to(device=device, dtype=torch.float32)
    arr = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).to(device=device, dtype=torch.float32)


def _normalize_material_for_ovoxel(geom: trimesh.Trimesh) -> trimesh.Trimesh:
    """Ensure every Trimesh uses TextureVisuals + PBRMaterial cleanly for O-voxel and rendering."""
    g = geom.copy()
    if g.visual is None or isinstance(g.visual, trimesh.visual.ColorVisuals):
        rgba = None
        if isinstance(g.visual, trimesh.visual.ColorVisuals):
            if hasattr(g.visual, "vertex_colors") and g.visual.vertex_colors is not None and len(g.visual.vertex_colors):
                rgba = np.mean(np.asarray(g.visual.vertex_colors, dtype=np.float32), axis=0)
            elif hasattr(g.visual, "face_colors") and g.visual.face_colors is not None and len(g.visual.face_colors):
                rgba = np.mean(np.asarray(g.visual.face_colors, dtype=np.float32), axis=0)
        if rgba is None or len(rgba) < 3:
            bcf = np.array([200, 200, 200, 255], dtype=np.uint8)
        else:
            if rgba.max() <= 1.0:
                rgba = rgba * 255.0
            if len(rgba) == 3:
                rgba = np.append(rgba, 255.0)
            bcf = np.clip(rgba[:4], 0, 255).astype(np.uint8)
        mat = trimesh.visual.material.PBRMaterial(baseColorFactor=bcf, metallicFactor=0.0, roughnessFactor=0.75)
        uv = np.zeros((len(g.vertices), 2), dtype=np.float32)
        g.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
        return g

    if not isinstance(g.visual, trimesh.visual.TextureVisuals):
        uv = np.zeros((len(g.vertices), 2), dtype=np.float32)
        mat = trimesh.visual.material.PBRMaterial(
            baseColorFactor=np.array([200, 200, 200, 255], dtype=np.uint8),
            metallicFactor=0.0,
            roughnessFactor=0.7,
        )
        g.visual = trimesh.visual.TextureVisuals(uv=uv, material=mat)
        return g

    mat = g.visual.material
    if mat is None:
        mat = trimesh.visual.material.PBRMaterial(
            baseColorFactor=np.array([220, 220, 220, 255], dtype=np.uint8),
            metallicFactor=0.0,
            roughnessFactor=0.7,
        )
        g.visual.material = mat
    elif isinstance(mat, trimesh.visual.material.SimpleMaterial):
        diff = getattr(mat, "diffuse", None)
        if diff is None:
            bcf = np.array([220, 220, 220, 255], dtype=np.uint8)
        else:
            arr = np.asarray(diff, dtype=np.float32)
            if arr.max() <= 1.0:
                arr = arr * 255.0
            if len(arr) == 3:
                arr = np.append(arr, 255.0)
            bcf = np.clip(arr[:4], 0, 255).astype(np.uint8)
        g.visual.material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=bcf,
            baseColorTexture=getattr(mat, "image", None),
            metallicFactor=0.0,
            roughnessFactor=0.7,
        )

    mat = g.visual.material
    if mat.baseColorFactor is not None:
        arr = np.asarray(mat.baseColorFactor, dtype=np.float32)
        if arr.max() <= 1.0:
            arr = np.clip(arr * 255.0, 0, 255)
        if len(arr) == 3:
            arr = np.append(arr, 255.0)
        mat.baseColorFactor = np.clip(arr[:4], 0, 255).astype(np.uint8)
    else:
        mat.baseColorFactor = np.array([255, 255, 255, 255], dtype=np.uint8)

    # Drop unused emissive/normal textures to avoid O-voxel C++ crashes and double speed
    mat.emissiveTexture = None
    mat.normalTexture = None
    mat.emissiveFactor = None

    if g.visual.uv is None or len(g.visual.uv) != len(g.vertices):
        g.visual.uv = np.zeros((len(g.vertices), 2), dtype=np.float32)
    else:
        g.visual.uv = np.nan_to_num(np.asarray(g.visual.uv, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)

    _ = g.vertex_normals
    return g


def load_normalized_trellis_scene(path: str, fill_ratio: float = 0.96, max_faces: int = 350_000) -> Tuple[trimesh.Scene, torch.Tensor, torch.Tensor]:
    """Load GLB/GLTF, rotate Y-up -> TRELLIS Z-up (x, -z, y), and normalize to unit cube [-0.5, 0.5]."""
    raw = trimesh.load(path, process=False)
    if isinstance(raw, trimesh.Trimesh):
        meshes = [raw]
    elif isinstance(raw, trimesh.Scene):
        meshes = raw.dump(concatenate=False)
        if not isinstance(meshes, list):
            meshes = [meshes]
    else:
        raise ValueError(f"Unsupported loaded type: {type(raw)}")

    total_faces = sum(len(m.faces) for m in meshes if isinstance(m, trimesh.Trimesh))
    if total_faces == 0:
        raise ValueError("No triangle faces found")
    if total_faces > max_faces:
        raise ValueError(f"Too dense ({total_faces} faces > {max_faces})")

    valid_meshes: List[trimesh.Trimesh] = []
    for m in meshes:
        if isinstance(m, trimesh.Trimesh) and len(m.vertices) > 0 and len(m.faces) > 0:
            valid_meshes.append(_normalize_material_for_ovoxel(m))
    if not valid_meshes:
        raise ValueError("No non-empty triangle meshes found")

    all_v = np.concatenate([m.vertices for m in valid_meshes], axis=0)
    all_v_zup = np.stack([all_v[:, 0], -all_v[:, 2], all_v[:, 1]], axis=-1)
    if not np.isfinite(all_v_zup).all():
        raise ValueError("Non-finite vertices detected")
    bmin = all_v_zup.min(axis=0)
    bmax = all_v_zup.max(axis=0)
    extent = float((bmax - bmin).max())
    if extent < 1e-6:
        raise ValueError("Degenerate bounding box")
    center = (bmin + bmax) * 0.5
    scale = float(fill_ratio) / extent

    norm_scene = trimesh.Scene()
    verts_list, faces_list = [], []
    v_offset = 0
    for idx, m in enumerate(valid_meshes):
        v = np.asarray(m.vertices, dtype=np.float32)
        v_zup = np.stack([v[:, 0], -v[:, 2], v[:, 1]], axis=-1)
        m.vertices = (v_zup - center) * scale
        norm_scene.add_geometry(m, node_name=f"geom_{idx}", geom_name=f"geom_{idx}")
        verts_list.append(torch.from_numpy(np.asarray(m.vertices, dtype=np.float32)))
        faces_list.append(torch.from_numpy(np.asarray(m.faces, dtype=np.int32) + v_offset))
        v_offset += len(m.vertices)

    return norm_scene, torch.cat(verts_list, dim=0), torch.cat(faces_list, dim=0)


def _ovoxel_worker_loop(in_q: mp.Queue, out_q: mp.Queue) -> None:
    """Isolated CPU worker running O-Voxel C++ extensions so any bad mesh crash never kills GPU process."""
    aabb = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]
    while True:
        item = in_q.get()
        if item is None:
            break
        mesh_path, tmp_npz = item
        try:
            norm_scene, verts_cpu, faces_cpu = load_normalized_trellis_scene(mesh_path, fill_ratio=0.96)
            d_coords, d_verts, d_inter = mesh_to_flexible_dual_grid(
                verts_cpu, faces_cpu, grid_size=512, aabb=aabb, face_weight=1.0, boundary_weight=1.0, regularization_weight=0.1
            )
            if d_coords.shape[0] > 1_600_000 or d_coords.shape[0] < 100:
                raise ValueError(f"dual_grid voxels={d_coords.shape[0]} outside [100, 1600000]")
            p_coords, p_attr = textured_mesh_to_volumetric_attr(norm_scene, grid_size=512, aabb=aabb)

            if d_inter.ndim == 1 or d_inter.shape[-1] == 1:
                i_flat = d_inter.reshape(-1)
                i_bits = torch.stack([(i_flat & 1) > 0, (i_flat & 2) > 0, (i_flat & 4) > 0], dim=-1)
            else:
                i_bits = d_inter > 0

            np.savez(
                tmp_npz,
                d_coords=d_coords.numpy().astype(np.int32),
                d_verts=d_verts.numpy().astype(np.float32),
                i_bits=i_bits.numpy().astype(np.bool_),
                p_coords=p_coords.numpy().astype(np.int32),
                base_color=p_attr["base_color"].numpy(),
                metallic=p_attr["metallic"].numpy(),
                roughness=p_attr["roughness"].numpy(),
                alpha=p_attr["alpha"].numpy(),
            )
            out_q.put(("ok", ""))
        except Exception as exc:
            out_q.put(("err", f"{type(exc).__name__}: {str(exc)[:180]}"))


class SafeOVoxelRunner:
    """Manages an isolated CPU subprocess with timeout & respawn on C++ crashes."""

    def __init__(self, timeout_s: float = 45.0):
        self.timeout_s = timeout_s
        self.ctx = mp.get_context("spawn")
        self.in_q: Optional[mp.Queue] = None
        self.out_q: Optional[mp.Queue] = None
        self.proc: Optional[mp.Process] = None
        self._start()

    def _start(self) -> None:
        self.in_q = self.ctx.Queue()
        self.out_q = self.ctx.Queue()
        self.proc = self.ctx.Process(target=_ovoxel_worker_loop, args=(self.in_q, self.out_q), daemon=True)
        self.proc.start()

    def _restart(self) -> None:
        try:
            if self.proc is not None and self.proc.is_alive():
                self.proc.kill()
                self.proc.join(timeout=2)
        except Exception:
            pass
        self._start()

    def run(self, mesh_path: str, tmp_npz: str) -> Tuple[bool, str]:
        if self.proc is None or not self.proc.is_alive():
            self._restart()
        self.in_q.put((mesh_path, tmp_npz))
        deadline = time.perf_counter() + self.timeout_s
        while time.perf_counter() < deadline:
            if not self.out_q.empty():
                status, msg = self.out_q.get()
                return (status == "ok"), msg
            if not self.proc.is_alive():
                exitcode = self.proc.exitcode
                self._restart()
                return False, f"C++ worker crash (exitcode={exitcode})"
            time.sleep(0.05)
        self._restart()
        return False, f"Timeout > {self.timeout_s}s"

    def close(self) -> None:
        try:
            if self.in_q is not None and self.proc is not None and self.proc.is_alive():
                self.in_q.put(None)
                self.proc.join(timeout=2)
        except Exception:
            pass
        try:
            if self.proc is not None and self.proc.is_alive():
                self.proc.kill()
        except Exception:
            pass


def scene_to_pbr_render_mesh(norm_scene: trimesh.Scene, device: str = "cuda") -> MeshWithPbrMaterial:
    """Convert normalized trimesh.Scene into TRELLIS.2 MeshWithPbrMaterial with GL V-flipped UVs."""
    v_parts, f_parts, mid_parts, uv_parts, mats = [], [], [], [], []
    v_off = 0
    for mid_idx, (_, g) in enumerate(norm_scene.geometry.items()):
        v = torch.tensor(np.asarray(g.vertices, dtype=np.float32), device=device)
        f = torch.tensor(np.asarray(g.faces, dtype=np.int32), device=device)
        uv_raw = np.asarray(g.visual.uv, dtype=np.float32) if g.visual.uv is not None else np.zeros((len(g.vertices), 2), dtype=np.float32)
        uv_f = torch.tensor(uv_raw[np.asarray(g.faces, dtype=np.int64)], dtype=torch.float32, device=device)
        # Match o_voxel.convert.textured_mesh_to_volumetric_attr OpenGL bottom-left UV origin
        uv_f = uv_f.clone()
        uv_f[..., 1] = 1.0 - uv_f[..., 1]

        m = g.visual.material
        bcf = np.asarray(m.baseColorFactor, dtype=np.float32) / 255.0
        alpha_factor = float(bcf[3]) if len(bcf) >= 4 else 1.0
        bc_tex = None
        alpha_tex = None
        if m.baseColorTexture is not None:
            rgba_t = _safe_pil_to_tensor(m.baseColorTexture, 4, device)
            bc_tex = Texture(rgba_t[..., :3].contiguous(), TextureFilterMode.LINEAR, TextureWrapMode.REPEAT)
            alpha_tex = Texture(rgba_t[..., 3:4].contiguous(), TextureFilterMode.LINEAR, TextureWrapMode.REPEAT)

        met_tex = None
        rough_tex = None
        if m.metallicRoughnessTexture is not None:
            mr_arr = np.asarray(m.metallicRoughnessTexture.convert("RGB"), dtype=np.float32) / 255.0
            mr_t = torch.from_numpy(mr_arr).to(device=device, dtype=torch.float32)
            met_tex = Texture(mr_t[..., 2:3].contiguous(), TextureFilterMode.LINEAR, TextureWrapMode.REPEAT)
            rough_tex = Texture(mr_t[..., 1:2].contiguous(), TextureFilterMode.LINEAR, TextureWrapMode.REPEAT)

        amode_str = str(getattr(m, "alphaMode", "OPAQUE") or "OPAQUE").upper()
        amode = {"OPAQUE": AlphaMode.OPAQUE, "MASK": AlphaMode.MASK, "BLEND": AlphaMode.BLEND}.get(
            amode_str, AlphaMode.OPAQUE
        )
        pbr_mat = PbrMaterial(
            base_color_texture=bc_tex,
            base_color_factor=bcf[:3].tolist(),
            metallic_texture=met_tex,
            metallic_factor=float(m.metallicFactor) if m.metallicFactor is not None else 1.0,
            roughness_texture=rough_tex,
            roughness_factor=float(m.roughnessFactor) if m.roughnessFactor is not None else 1.0,
            alpha_texture=alpha_tex,
            alpha_factor=alpha_factor,
            alpha_mode=amode,
            alpha_cutoff=float(m.alphaCutoff) if m.alphaCutoff is not None else 0.5,
        )
        pbr_mat.base_color_factor = pbr_mat.base_color_factor.to(device=device)

        v_parts.append(v)
        f_parts.append(f + v_off)
        mid_parts.append(torch.full((len(f),), mid_idx, dtype=torch.int32, device=device))
        uv_parts.append(uv_f)
        mats.append(pbr_mat)
        v_off += len(v)

    return MeshWithPbrMaterial(
        vertices=torch.cat(v_parts, dim=0),
        faces=torch.cat(f_parts, dim=0),
        material_ids=torch.cat(mid_parts, dim=0),
        uv_coords=torch.cat(uv_parts, dim=0),
        materials=mats,
    )


def crop_and_pad_rgba(rgb_u8: np.ndarray, alpha_u8: np.ndarray, pad_ratio: float, size: int = 512) -> Image.Image:
    """Tightly crop foreground, apply square padding, and output clean RGBA."""
    ys, xs = np.where(alpha_u8 > 24)
    if len(xs) == 0 or len(ys) == 0:
        return Image.fromarray(np.zeros((size, size, 4), dtype=np.uint8), mode="RGBA")
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    rgba = np.dstack([rgb_u8, alpha_u8])
    crop = Image.fromarray(rgba[y0:y1, x0:x1], mode="RGBA")
    w, h = crop.size
    side = max(w, h)
    canvas_side = max(side + 4, int(round(side * (1.0 + 2.0 * pad_ratio))))
    square = Image.new("RGBA", (canvas_side, canvas_side), (0, 0, 0, 0))
    square.paste(crop, ((canvas_side - w) // 2, (canvas_side - h) // 2), crop)
    return square.resize((size, size), Image.Resampling.LANCZOS)


def rgba_to_trellis_rgb(rgba_img: Image.Image) -> Image.Image:
    """Convert RGBA image to premultiplied black-background RGB matching TRELLIS.2 DINOv3 input."""
    arr = np.asarray(rgba_img, dtype=np.float32) / 255.0
    rgb = arr[..., :3] * arr[..., 3:4]
    return Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def load_envmaps(device: str = "cuda") -> Dict[str, EnvMap]:
    """Load official TRELLIS.2 HDRI environment maps using OpenEXR."""
    wanted = ["studio.exr", "city.exr", "courtyard.exr", "forest.exr", "interior.exr"]
    envs: Dict[str, EnvMap] = {}
    for fname in wanted:
        p = os.path.join(HDRI_DIR, fname)
        if not os.path.exists(p):
            continue
        rgb = load_hdri_rgb(p)
        envs[os.path.splitext(fname)[0]] = EnvMap(torch.tensor(rgb, dtype=torch.float32, device=device))
    if not envs:
        raise RuntimeError(f"No HDRI .exr files loaded from {HDRI_DIR}")
    return envs


def main():
    parser = argparse.ArgumentParser(description="Prepare multi-view PBR latents + DINOv3 cache for LoRA training.")
    parser.add_argument("--out-root", default=OUT_ROOT)
    parser.add_argument("--abo-count", type=int, default=150)
    parser.add_argument("--polyhaven-count", type=int, default=60)
    parser.add_argument("--texverse-count", type=int, default=90)
    parser.add_argument("--views-per-object", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--limit", type=int, default=0, help="If > 0, process only first N objects for dry-run verification.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    for sub in ("latents", "dinov3", "views"):
        os.makedirs(os.path.join(args.out_root, sub), exist_ok=True)

    tmp_npz = os.path.join(args.out_root, "_ovoxel_tmp.npz")
    manifest_path = os.path.join(args.out_root, "manifest.csv")
    cand_df = select_curated_objects(
        abo_count=args.abo_count,
        polyhaven_count=args.polyhaven_count,
        texverse_count=args.texverse_count,
        val_ratio=0.10,
        seed=args.seed,
    )
    if args.limit > 0:
        per = max(1, args.limit // 3)
        cand_df = pd.concat([
            cand_df[cand_df["source_dataset"] == "ABO"].head(per),
            cand_df[cand_df["source_dataset"] == "PolyHaven"].head(per),
            cand_df[cand_df["source_dataset"] == "TexVerse-1K"].head(max(1, args.limit - 2 * per)),
        ], ignore_index=True).head(args.limit)

    print(
        f"[prepare_dataset] Selected {len(cand_df)} candidates "
        f"({dict(cand_df['source_dataset'].value_counts())}), "
        f"train={int((cand_df['split']=='train').sum())} val={int((cand_df['split']=='val').sum())}",
        flush=True,
    )

    t_init = time.perf_counter()
    print("[prepare_dataset] Loading encoders + DINOv3 + PbrMeshRenderer...", flush=True)
    ss_enc = models.from_pretrained(SS_ENC_PATH).cuda().eval()
    shape_enc = models.from_pretrained(SHAPE_ENC_PATH).cuda().eval()
    tex_enc = models.from_pretrained(TEX_ENC_PATH).cuda().eval()
    dinov3 = DinoV3FeatureExtractor(DINOV3_DIR, image_size=512)
    dinov3.cuda()
    renderer = PbrMeshRenderer({"resolution": 512, "near": 0.5, "far": 10.0, "ssaa": 2, "peel_layers": 6})
    envmaps = load_envmaps("cuda")
    env_keys = sorted(envmaps.keys())
    ovoxel_runner = SafeOVoxelRunner(timeout_s=45.0)
    print(f"[prepare_dataset] Loaded all extractors in {time.perf_counter() - t_init:.2f}s", flush=True)

    rng = np.random.default_rng(args.seed + 101)
    records = []
    ok_count = 0
    skip_count = 0

    try:
        for _, row in cand_df.iterrows():
            uid = str(row["uid"])
            latent_file = os.path.join(args.out_root, "latents", f"{uid}.npz")
            dino_file = os.path.join(args.out_root, "dinov3", f"{uid}.npz")
            v0_file = os.path.join(args.out_root, "views", f"{uid}_v0.png")

            if os.path.exists(latent_file) and os.path.exists(dino_file) and os.path.exists(v0_file):
                with np.load(latent_file) as zf:
                    ntok = int(zf["num_tokens"])
                records.append({**row.to_dict(), "num_tokens": ntok, "num_views": args.views_per_object, "hdri_names": "cached", "status": "ok", "error": ""})
                ok_count += 1
                continue

            t0 = time.perf_counter()
            try:
                # 1. Crash-isolated CPU O-Voxel extraction
                ok_vox, err_vox = ovoxel_runner.run(str(row["local_path"]), tmp_npz)
                if not ok_vox:
                    raise RuntimeError(err_vox)

                with np.load(tmp_npz) as vz:
                    d_coords = torch.from_numpy(vz["d_coords"])
                    d_verts = torch.from_numpy(vz["d_verts"])
                    i_bits = torch.from_numpy(vz["i_bits"])
                    p_coords = torch.from_numpy(vz["p_coords"])
                    p_feats = (
                        torch.cat(
                            [
                                torch.from_numpy(vz["base_color"]),
                                torch.from_numpy(vz["metallic"]),
                                torch.from_numpy(vz["roughness"]),
                                torch.from_numpy(vz["alpha"]),
                            ],
                            dim=-1,
                        ).float()
                        / 255.0
                        * 2.0
                        - 1.0
                    )

                # 2. Encode SS latent (64^3 binary occupancy), Shape latent, PBR latent
                c_64 = (d_coords // 8).clamp(0, 63)
                ss_grid = torch.zeros((1, 1, 64, 64, 64), dtype=torch.float32, device="cuda")
                ss_grid[0, 0, c_64[:, 0].long(), c_64[:, 1].long(), c_64[:, 2].long()] = 1.0

                d_coords_gpu = torch.cat([torch.zeros_like(d_coords[:, :1]), d_coords.int()], dim=-1).cuda()
                v_sp = sp.SparseTensor(d_verts.float().cuda(), d_coords_gpu)
                i_sp = sp.SparseTensor(i_bits.float().cuda(), d_coords_gpu)

                p_coords_gpu = torch.cat([torch.zeros_like(p_coords[:, :1]), p_coords.int()], dim=-1).cuda()
                p_sp = sp.SparseTensor(p_feats.cuda(), p_coords_gpu)

                with torch.no_grad():
                    z_ss = ss_enc(ss_grid, sample_posterior=False)
                    z_shape = shape_enc(v_sp, i_sp, sample_posterior=False)
                    z_pbr = tex_enc(p_sp, sample_posterior=False) if "sample_posterior" in tex_enc.forward.__code__.co_varnames else tex_enc(p_sp)

                if not (torch.isfinite(z_ss).all() and torch.isfinite(z_shape.feats).all() and torch.isfinite(z_pbr.feats).all()):
                    raise ValueError("Non-finite encoded latent tensor")

                sc = z_shape.coords[:, 1:].cpu().numpy().astype(np.uint8)
                pc = z_pbr.coords[:, 1:].cpu().numpy().astype(np.uint8)
                sf = z_shape.feats.cpu().numpy().astype(np.float32)
                pf = z_pbr.feats.cpu().numpy().astype(np.float32)

                if sc.shape != pc.shape or not np.array_equal(sc, pc):
                    def _pack(arr):
                        return (arr[:, 0].astype(np.int64) << 16) | (arr[:, 1].astype(np.int64) << 8) | arr[:, 2].astype(np.int64)
                    s_map = {int(k): idx for idx, k in enumerate(_pack(sc))}
                    keep_s, keep_p = [], []
                    for idx, k in enumerate(_pack(pc)):
                        si = s_map.get(int(k))
                        if si is not None:
                            keep_s.append(si)
                            keep_p.append(idx)
                    if len(keep_s) < 64:
                        raise ValueError(f"Coordinate mismatch too large: {len(sc)} vs {len(pc)} (overlap {len(keep_s)})")
                    sc, sf, pf = sc[keep_s], sf[keep_s], pf[keep_p]

                num_tokens = int(sc.shape[0])
                if num_tokens > args.max_tokens or num_tokens < 64:
                    raise ValueError(f"num_tokens={num_tokens} outside [64, {args.max_tokens}]")

                # 3. Render multi-view PBR product images with correct GL UV V-flip
                norm_scene, _, _ = load_normalized_trellis_scene(str(row["local_path"]), fill_ratio=0.96)
                render_mesh = scene_to_pbr_render_mesh(norm_scene, device="cuda")
                base_yaw = float(rng.uniform(0, 2 * np.pi))
                yaws = [base_yaw + k * (2 * np.pi / args.views_per_object) + float(rng.uniform(-0.22, 0.22)) for k in range(args.views_per_object)]
                pitches = [float(rng.uniform(8.0, 32.0)) * np.pi / 180.0 for _ in range(args.views_per_object)]
                radii = [float(rng.uniform(1.85, 2.20)) for _ in range(args.views_per_object)]
                fov = float(rng.uniform(30.0, 38.0))

                rgb_views: List[Image.Image] = []
                used_hdris: List[str] = []
                for v_i in range(args.views_per_object):
                    exts, ints = yaw_pitch_r_fov_to_extrinsics_intrinsics([yaws[v_i]], [pitches[v_i]], radii[v_i], fov)
                    hname = env_keys[int(rng.integers(0, len(env_keys)))]
                    used_hdris.append(hname)
                    with torch.no_grad():
                        res = renderer.render(render_mesh, exts[0], ints[0], envmap=envmaps[hname], use_envmap_bg=False)
                    shaded_rgb = (torch.clamp(res["shaded"], 0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).astype(np.uint8)
                    mask_a = (torch.clamp(res["mask"], 0.0, 1.0).cpu().numpy() * 255.0).astype(np.uint8)

                    pad_r = 0.12 if v_i % 2 == 0 else float(rng.uniform(0.02, 0.10))
                    rgba_view = crop_and_pad_rgba(shaded_rgb, mask_a, pad_ratio=pad_r, size=512)
                    rgba_view.save(os.path.join(args.out_root, "views", f"{uid}_v{v_i}.png"))
                    rgb_views.append(rgba_to_trellis_rgb(rgba_view))

                with torch.no_grad():
                    dino_feats = dinov3(rgb_views)  # [V, 1029, 1024]

                np.savez(
                    latent_file,
                    ss_z=z_ss[0].cpu().numpy().astype(np.float32),
                    shape_coords=sc.astype(np.uint8),
                    shape_feats=sf.astype(np.float32),
                    pbr_feats=pf.astype(np.float32),
                    num_tokens=np.int32(num_tokens),
                )
                np.savez(dino_file, cond_feats=dino_feats.cpu().numpy().astype(np.float16))

                del render_mesh, v_sp, i_sp, p_sp, ss_grid, z_ss, z_shape, z_pbr, dino_feats
                records.append(
                    {
                        **row.to_dict(),
                        "num_tokens": num_tokens,
                        "num_views": args.views_per_object,
                        "hdri_names": "|".join(used_hdris),
                        "status": "ok",
                        "error": "",
                    }
                )
                ok_count += 1
                if ok_count <= 6 or ok_count % 15 == 0:
                    print(
                        f"[prepare] ({ok_count}/{len(cand_df)}) {row['source_dataset']} {uid} "
                        f"[{row['split']}] tokens={num_tokens} dt={time.perf_counter() - t0:.2f}s",
                        flush=True,
                    )

            except Exception as exc:
                skip_count += 1
                records.append(
                    {
                        **row.to_dict(),
                        "num_tokens": 0,
                        "num_views": 0,
                        "hdri_names": "",
                        "status": "skip",
                        "error": f"{type(exc).__name__}: {str(exc)[:180]}",
                    }
                )
                if skip_count <= 10:
                    print(f"[prepare][skip] {row['source_dataset']} {uid}: {exc}", flush=True)
            torch.cuda.empty_cache()

            if len(records) % 20 == 0:
                pd.DataFrame(records).to_csv(manifest_path, index=False)
    finally:
        ovoxel_runner.close()
        if os.path.exists(tmp_npz):
            try:
                os.remove(tmp_npz)
            except Exception:
                pass

    out_df = pd.DataFrame(records)
    out_df.to_csv(manifest_path, index=False)
    print(f"[prepare_dataset] Finished: ok={ok_count}, skip={skip_count}. Saved -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
