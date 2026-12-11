"""CLI tool to convert a 2D product image into a validated PBR GLB asset."""

import argparse
import json
import os
import sys

# Ensure G:\vishal k is on sys.path for `transform2shape` package imports
ROOT_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_PARENT not in sys.path:
    sys.path.insert(0, ROOT_PARENT)

from PIL import Image
from transform2shape.config import DEFAULT_OUTPUT_DIR, PRESETS
from transform2shape.engine import Transform2ShapeEngine


def main():
    ap = argparse.ArgumentParser(description="Transform2Shape AI — Image-to-3D CLI")
    ap.add_argument("image", help="Path to input 2D product image (.png, .jpg, .webp)")
    ap.add_argument("--preset", default="enhanced_product", choices=list(PRESETS.keys()))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--job-name", default=None)
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--no-lora", action="store_true")
    args = ap.parse_args()

    img = Image.open(args.image)
    engine = Transform2ShapeEngine()
    summary = engine.generate(
        image=img,
        preset_name=args.preset,
        seed=args.seed,
        output_dir=args.output_dir,
        job_name=args.job_name,
        render_preview_sheet=not args.no_preview,
        use_lora=not args.no_lora,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
