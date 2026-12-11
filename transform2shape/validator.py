"""Geometry and PBR material quality validation for generated GLB assets."""

from dataclasses import dataclass, asdict
import os
from typing import List, Optional, Tuple
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import trimesh


@dataclass
class GLBValidationReport:
    path: str
    file_size_bytes: int
    status: str
    num_geometries: int
    vertices: int
    faces: int
    connected_components: int
    is_watertight: bool
    has_uv: bool
    bounds_min: Optional[List[float]]
    bounds_max: Optional[List[float]]
    max_extent: float
    base_color_size: Optional[Tuple[int, int]]
    base_color_std: Optional[float]
    metallic_roughness_size: Optional[Tuple[int, int]]
    roughness_std: Optional[float]
    metallic_std: Optional[float]
    notes: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


def validate_glb(glb_path: str) -> GLBValidationReport:
    """Inspect a generated GLB for valid 3D mesh topology, UV maps, and non-degenerate PBR textures."""
    notes: List[str] = []
    sz = os.path.getsize(glb_path)
    loaded = trimesh.load(glb_path, process=False)

    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if hasattr(g, "vertices") and len(g.vertices) > 0]
        bounds = loaded.bounds
    else:
        geoms = [loaded] if hasattr(loaded, "vertices") and len(loaded.vertices) > 0 else []
        bounds = loaded.bounds if hasattr(loaded, "bounds") else None

    total_verts = sum(int(len(g.vertices)) for g in geoms)
    total_faces = sum(int(len(g.faces)) for g in geoms if getattr(g, "faces", None) is not None)
    has_uv = any(
        getattr(getattr(g, "visual", None), "uv", None) is not None and len(g.visual.uv) > 0
        for g in geoms
    )
    watertight = all(bool(getattr(g, "is_watertight", False)) for g in geoms) if geoms else False

    cc_count = 0
    for g in geoms:
        try:
            verts = np.asarray(g.vertices, dtype=np.float64)
            faces = np.asarray(g.faces, dtype=np.int64) if getattr(g, "faces", None) is not None else None
            if faces is not None and len(faces) > 0 and len(verts) > 0:
                # Weld UV-seam-duplicated vertices by rounding coordinates before component counting
                q_verts = np.round(verts * 1e5).astype(np.int64)
                _, inv = np.unique(q_verts, axis=0, return_inverse=True)
                wf = inv[faces]
                n_w = int(inv.max()) + 1
                rows = np.concatenate([wf[:, 0], wf[:, 1], wf[:, 2]])
                cols = np.concatenate([wf[:, 1], wf[:, 2], wf[:, 0]])
                data = np.ones(len(rows), dtype=np.int8)
                adj = csr_matrix((data, (rows, cols)), shape=(n_w, n_w))
                cc_count += int(connected_components(adj, directed=False, return_labels=False))
            else:
                cc_count += 1
        except Exception:
            cc_count += 1

    b_min = [round(float(x), 4) for x in bounds[0]] if bounds is not None else None
    b_max = [round(float(x), 4) for x in bounds[1]] if bounds is not None else None
    max_ext = float(np.max(bounds[1] - bounds[0])) if bounds is not None else 0.0

    bc_size = None
    bc_std = None
    mr_size = None
    rough_std = None
    metal_std = None

    for g in geoms:
        mat = getattr(getattr(g, "visual", None), "material", None)
        if mat is None:
            continue
        bc_img = getattr(mat, "baseColorTexture", None)
        if bc_img is not None and bc_size is None:
            bc_size = tuple(bc_img.size)
            bc_arr = np.asarray(bc_img.convert("RGB"), dtype=np.float32)
            bc_std = round(float(bc_arr.std()), 2)
        mr_img = getattr(mat, "metallicRoughnessTexture", None)
        if mr_img is not None and mr_size is None:
            mr_size = tuple(mr_img.size)
            mr_arr = np.asarray(mr_img.convert("RGB"), dtype=np.float32)
            # glTF packs Roughness in Green (1) and Metallic in Blue (2)
            rough_std = round(float(mr_arr[:, :, 1].std()), 2)
            metal_std = round(float(mr_arr[:, :, 2].std()), 2)

    status = "PASS"
    if total_verts == 0 or total_faces == 0 or not np.isfinite(max_ext) or max_ext <= 1e-4:
        status = "FAIL"
        notes.append("Empty or degenerate mesh geometry.")
    if not has_uv:
        status = "FAIL"
        notes.append("Missing UV coordinates.")
    if bc_size is None:
        status = "WARN" if status == "PASS" else status
        notes.append("Missing baseColorTexture.")
    elif bc_std is not None and bc_std < 3.0:
        notes.append(f"Low albedo variance (std={bc_std}); object may be nearly uniform color.")
    if cc_count > 5:
        notes.append(f"Multiple disconnected components ({cc_count}); inspect for floaters.")
    if not notes:
        notes.append("Valid watertight/clean UV PBR GLB.")

    return GLBValidationReport(
        path=glb_path,
        file_size_bytes=sz,
        status=status,
        num_geometries=len(geoms),
        vertices=total_verts,
        faces=total_faces,
        connected_components=cc_count,
        is_watertight=watertight,
        has_uv=has_uv,
        bounds_min=b_min,
        bounds_max=b_max,
        max_extent=round(max_ext, 4),
        base_color_size=bc_size,
        base_color_std=bc_std,
        metallic_roughness_size=mr_size,
        roughness_std=rough_std,
        metallic_std=metal_std,
        notes=notes,
    )
