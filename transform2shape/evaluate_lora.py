"""Controlled A/B benchmark comparing Pretrained TRELLIS.2 vs Product-Adapted LoRA on unseen GSO photos."""

import argparse
import json
import os
import sys
from typing import List, Optional

ROOT_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_PARENT not in sys.path:
    sys.path.insert(0, ROOT_PARENT)

import numpy as np
from PIL import Image, ImageDraw

from transform2shape.engine import Transform2ShapeEngine


EVAL_DIR = r"G:\vishal k\transform2shape\lora_eval_outputs"

UNSEEN_GSO_PRODUCTS = [
    (
        "01_jbl_speaker",
        r"G:\t2s_datasets\gso\objects\JBL_Charge_Speaker_portable_wireless_wired_Green.thumbnail_0.jpg",
    ),
    (
        "02_stainless_toaster",
        r"G:\t2s_datasets\gso\objects\Black_Decker_Stainless_Steel_Toaster_4_Slice.thumbnail_0.jpg",
    ),
    (
        "03_tan_leather_shoe",
        r"G:\t2s_datasets\gso\objects\Mens_ASV_Billfish_Boat_Shoe_in_Tan_Leather_wmUJ5PbwANc.thumbnail_0.jpg",
    ),
    (
        "04_jansport_backpack",
        r"G:\t2s_datasets\gso\objects\Jansport_School_Backpack_Blue_Streak.thumbnail_0.jpg",
    ),
]


def _make_ab_sheet(input_path: str, base_sheet_path: str, lora_sheet_path: str, out_path: str) -> Optional[str]:
    """Create a labeled side-by-side comparison PNG (Top: Base Pretrained, Bottom: LoRA Fine-Tuned)."""
    if not (base_sheet_path and lora_sheet_path and os.path.exists(base_sheet_path) and os.path.exists(lora_sheet_path)):
        return None
    b = Image.open(base_sheet_path).convert("RGB")
    l = Image.open(lora_sheet_path).convert("RGB")
    w = max(b.width, l.width)
    banner_h = 36
    canvas = Image.new("RGB", (w, b.height + l.height + banner_h * 2), (245, 246, 248))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 10), f"PRETRAINED BASELINE (fast_512, use_lora=False) — {os.path.basename(input_path)}", fill=(20, 20, 20))
    canvas.paste(b, (0, banner_h))
    y2 = banner_h + b.height
    draw.text((12, y2 + 10), f"PRODUCT-ADAPTED LORA (fast_512, use_lora=True)", fill=(10, 95, 45))
    canvas.paste(l, (0, y2 + banner_h))
    canvas.save(out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Evaluate Base vs LoRA on unseen real-world GSO photos.")
    ap.add_argument("--out-dir", default=EVAL_DIR)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=4)
    ap.add_argument("--include-enhanced", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    engine = Transform2ShapeEngine()
    engine.load()

    all_runs: List[dict] = []
    products = UNSEEN_GSO_PRODUCTS[: args.limit]
    for tag, img_path in products:
        img = Image.open(img_path)

        res_base = engine.generate(
            image=img,
            preset_name="fast_512",
            seed=args.seed,
            output_dir=args.out_dir,
            job_name=f"{tag}_fast512_base",
            render_preview_sheet=True,
            use_lora=False,
        )
        res_lora = engine.generate(
            image=img,
            preset_name="fast_512",
            seed=args.seed,
            output_dir=args.out_dir,
            job_name=f"{tag}_fast512_lora",
            render_preview_sheet=True,
            use_lora=True,
        )
        comp_path = _make_ab_sheet(
            img_path,
            res_base["paths"].get("preview_sheet"),
            res_lora["paths"].get("preview_sheet"),
            os.path.join(args.out_dir, f"compare_{tag}.png"),
        )
        entry = {
            "product": tag,
            "input": img_path,
            "compare_sheet": comp_path,
            "fast512_base": res_base,
            "fast512_lora": res_lora,
        }
        if args.include_enhanced:
            res_enh = engine.generate(
                image=img,
                preset_name="enhanced_product",
                seed=args.seed,
                output_dir=args.out_dir,
                job_name=f"{tag}_enhanced_lora",
                render_preview_sheet=True,
                use_lora=True,
            )
            entry["enhanced_lora"] = res_enh

        all_runs.append(entry)
        print(
            f"[eval] {tag}: BASE faces={res_base['qa_report']['faces']} cc={res_base['qa_report']['connected_components']} "
            f"status={res_base['qa_report']['status']} ({res_base['timings_s']['total']}s) | "
            f"LORA faces={res_lora['qa_report']['faces']} cc={res_lora['qa_report']['connected_components']} "
            f"status={res_lora['qa_report']['status']} ({res_lora['timings_s']['total']}s)",
            flush=True,
        )

    out_json = os.path.join(args.out_dir, "eval_comparison_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_runs, f, indent=2)
    print(f"\n[evaluate_lora] Complete ({len(all_runs)} products) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
