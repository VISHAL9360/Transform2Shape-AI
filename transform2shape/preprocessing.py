"""Enhanced product image validation, orientation fix, background isolation, and square framing."""

from dataclasses import dataclass, asdict
from typing import List, Tuple
import cv2
import numpy as np
from PIL import Image, ImageOps
import torch


@dataclass
class PreprocessReport:
    input_size: Tuple[int, int]
    output_size: Tuple[int, int]
    used_existing_alpha: bool
    exif_transposed: bool
    foreground_coverage: float
    bbox_xyxy: Tuple[int, int, int, int]
    removed_speckle_components: int
    edge_clipping_risk: bool
    warnings: List[str]

    def to_dict(self) -> dict:
        return asdict(self)


def _clean_alpha_mask(alpha_u8: np.ndarray) -> Tuple[np.ndarray, int]:
    """Remove isolated background speckles and tiny pinhole highlight dropouts without closing real holes."""
    h, w = alpha_u8.shape
    total_px = h * w
    binary = (alpha_u8 >= 24).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    if num_labels <= 1:
        return alpha_u8, 0

    areas = stats[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max()) if len(areas) else 0
    min_keep_area = max(32, int(max_area * 0.005))

    keep_mask = np.zeros_like(binary)
    removed = 0
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_keep_area:
            keep_mask[labels == lbl] = 1
        else:
            removed += 1

    cleaned = alpha_u8.copy()
    cleaned[keep_mask == 0] = 0

    # Suppress very faint outer mist that leaks white studio backdrop into DINOv3 conditioning
    cleaned[cleaned < 12] = 0

    # Fill only microscopic interior pinholes (<= 0.04% of canvas) caused by specular reflections on metal
    inv = (cleaned == 0).astype(np.uint8)
    inv_labels, inv_cc, inv_stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    pinhole_max = max(16, int(total_px * 0.0004))
    for lbl in range(1, inv_labels):
        x, y, bw, bh, area = inv_stats[lbl]
        touches_border = (x == 0) or (y == 0) or (x + bw >= w) or (y + bh >= h)
        if not touches_border and area <= pinhole_max:
            cleaned[inv_cc == lbl] = 255

    return cleaned, removed


def preprocess_product_image(
    image: Image.Image,
    rembg_model,
    device: str = "cuda",
    low_vram: bool = True,
    pad_ratio: float = 0.12,
    target_size: int = 1024,
    baseline_crop: bool = False,
) -> Tuple[Image.Image, Image.Image, PreprocessReport]:
    """
    Validate and prepare an uploaded product image for TRELLIS.2 conditioning.

    Returns:
        model_input (Image.Image): RGB premultiplied-alpha centered square image for DINOv3/TRELLIS.2.
        rgba_preview (Image.Image): RGBA isolated foreground preview with transparent background.
        report (PreprocessReport): Validation metrics and diagnostics.
    """
    warnings: List[str] = []
    orig_size = image.size

    # 1. Fix EXIF orientation first
    orig_raw_size = image.size
    image = ImageOps.exif_transpose(image)
    exif_fixed = (image.size != orig_raw_size)

    if min(image.size) < 128:
        raise ValueError(f"Input image too small ({image.size[0]}x{image.size[1]}); minimum side length is 128 px.")
    if min(image.size) < 384:
        warnings.append(f"Low input resolution ({image.size[0]}x{image.size[1]}); details may soften.")

    # 2. Check for meaningful alpha channel
    has_alpha = False
    if image.mode == "RGBA":
        a_arr = np.array(image.getchannel(3))
        if np.min(a_arr) < 250 and np.max(a_arr) > 32:
            fg_frac = float((a_arr > 128).mean())
            if 0.02 <= fg_frac <= 0.98:
                has_alpha = True

    # 3. Normalize resolution to target_size (upscale tiny shots cleanly before BiRefNet if enhanced)
    max_side = max(image.size)
    if baseline_crop:
        scale = min(1.0, float(target_size) / max_side)
    else:
        scale = float(target_size) / max_side if (max_side > target_size or max_side < 768) else 1.0

    if abs(scale - 1.0) > 1e-3:
        new_w = max(64, int(round(image.width * scale)))
        new_h = max(64, int(round(image.height * scale)))
        image = image.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # 4. Run BiRefNet foreground segmentation when image has opaque/no alpha
    if has_alpha:
        rgba = image.convert("RGBA")
        removed_cc = 0
    else:
        rgb = image.convert("RGB")
        if rembg_model is None:
            raise RuntimeError("rembg_model is required when input image has no alpha mask.")
        if low_vram:
            rembg_model.to(device)
        # Ensure float32 consistency in case BiRefNet weights loaded in fp16 on Windows
        if hasattr(rembg_model, "model"):
            rembg_model.model.float()
        with torch.no_grad():
            rgba = rembg_model(rgb).convert("RGBA")
        if low_vram:
            rembg_model.cpu()
        if not baseline_crop:
            a_np = np.array(rgba.getchannel(3))
            cleaned_a, removed_cc = _clean_alpha_mask(a_np)
            rgba.putalpha(Image.fromarray(cleaned_a, mode="L"))
        else:
            removed_cc = 0

    rgba_np = np.array(rgba)
    alpha_u8 = rgba_np[:, :, 3]
    thresh = int(0.8 * 255) if baseline_crop else 48
    pts = np.argwhere(alpha_u8 > thresh)
    if len(pts) < 100:
        pts = np.argwhere(alpha_u8 > 8)
    if len(pts) == 0:
        raise ValueError("No foreground product detected after background removal.")

    y_min, x_min = int(pts[:, 0].min()), int(pts[:, 1].min())
    y_max, x_max = int(pts[:, 0].max()), int(pts[:, 1].max())
    fg_coverage = float((alpha_u8 > 32).mean())

    h_img, w_img = alpha_u8.shape
    edge_clip = (x_min <= 2) or (y_min <= 2) or (x_max >= w_img - 3) or (y_max >= h_img - 3)
    if edge_clip:
        warnings.append("Object touches image border; reconstruction may assume clipped edges.")
    if fg_coverage < 0.05:
        warnings.append(f"Small foreground object ({fg_coverage:.1%}); crop upscaling applied.")

    if baseline_crop:
        cx, cy = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
        sz = max(x_max - x_min, y_max - y_min)
        crop_box = (int(cx - sz // 2), int(cy - sz // 2), int(cx + sz // 2), int(cy + sz // 2))
        cropped_rgba = rgba.crop(crop_box)
    else:
        # Frame tightly cropped object inside a symmetric padded square canvas without slicing thin parts
        tight = rgba.crop((x_min, y_min, x_max + 1, y_max + 1))
        tw, th = tight.size
        base_span = max(tw, th)
        canvas_span = max(64, int(round(base_span * (1.0 + 2.0 * max(0.0, pad_ratio)))))
        square_rgba = Image.new("RGBA", (canvas_span, canvas_span), (0, 0, 0, 0))
        paste_x = (canvas_span - tw) // 2
        paste_y = (canvas_span - th) // 2
        square_rgba.paste(tight, (paste_x, paste_y))
        cropped_rgba = square_rgba.resize((target_size, target_size), Image.Resampling.LANCZOS)

    out_np = np.array(cropped_rgba).astype(np.float32) / 255.0
    rgb_premult = out_np[:, :, :3] * out_np[:, :, 3:4]
    model_input = Image.fromarray(np.clip(rgb_premult * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    report = PreprocessReport(
        input_size=orig_size,
        output_size=model_input.size,
        used_existing_alpha=has_alpha,
        exif_transposed=exif_fixed,
        foreground_coverage=round(fg_coverage, 4),
        bbox_xyxy=(x_min, y_min, x_max, y_max),
        removed_speckle_components=removed_cc,
        edge_clipping_risk=edge_clip,
        warnings=warnings,
    )
    return model_input, cropped_rgba, report
