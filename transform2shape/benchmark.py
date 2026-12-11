"""Multi-category product benchmark comparing Baseline vs Enhanced Pretrained TRELLIS.2 on RTX 3060."""

import json
import os
import sys

ROOT_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_PARENT not in sys.path:
    sys.path.insert(0, ROOT_PARENT)

from PIL import Image
from transform2shape.engine import Transform2ShapeEngine

BENCH_DIR = r"G:\vishal k\transform2shape\benchmark_outputs"
os.makedirs(BENCH_DIR, exist_ok=True)

TEST_PRODUCTS = [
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


def main():
    engine = Transform2ShapeEngine()
    engine.load()
    results = []

    # 1. A/B Baseline vs Enhanced on JBL Speaker (measures exact improvement from preprocessing + sampler + remesh_project)
    img_jbl = Image.open(TEST_PRODUCTS[0][1])
    base_rep = os.path.join(BENCH_DIR, "01_jbl_speaker_baseline", "report.json")
    if os.path.exists(base_rep):
        res_base = json.load(open(base_rep, "r", encoding="utf-8"))
        print("[baseline] Cached report found, skipping.", flush=True)
    else:
        print("=== RUNNING A/B BASELINE VS ENHANCED ON 01_jbl_speaker ===", flush=True)
        res_base = engine.generate(
            image=img_jbl,
            preset_name="baseline_default",
            seed=42,
            output_dir=BENCH_DIR,
            job_name="01_jbl_speaker_baseline",
            render_preview_sheet=True,
        )
    results.append(res_base)
    print(
        f"[baseline] total={res_base['timings_s']['total']}s inf_vram={res_base['peak_vram_gb']['inference']}GB "
        f"exp_vram={res_base['peak_vram_gb']['glb_export']}GB faces={res_base['qa_report']['faces']} status={res_base['qa_report']['status']}",
        flush=True,
    )

    # 2. Run Enhanced Product preset across ALL 4 diverse product categories
    for tag, img_path in TEST_PRODUCTS:
        job_n = f"{tag}_enhanced"
        rep_p = os.path.join(BENCH_DIR, job_n, "report.json")
        if os.path.exists(rep_p):
            res = json.load(open(rep_p, "r", encoding="utf-8"))
            print(f"[enhanced] {tag}: Cached report found, skipping.", flush=True)
        else:
            print(f"=== RUNNING ENHANCED_PRODUCT ON {tag} ===", flush=True)
            img = Image.open(img_path)
            res = engine.generate(
                image=img,
                preset_name="enhanced_product",
                seed=42,
                output_dir=BENCH_DIR,
                job_name=job_n,
                render_preview_sheet=True,
            )
        results.append(res)
        print(
            f"[enhanced] {tag}: total={res['timings_s']['total']}s inf_vram={res['peak_vram_gb']['inference']}GB "
            f"exp_vram={res['peak_vram_gb']['glb_export']}GB verts={res['qa_report']['vertices']} faces={res['qa_report']['faces']} "
            f"bc_std={res['qa_report']['base_color_std']} status={res['qa_report']['status']}",
            flush=True,
        )

    out_json = os.path.join(BENCH_DIR, "benchmark_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nBenchmark complete ({len(results)} runs) -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
