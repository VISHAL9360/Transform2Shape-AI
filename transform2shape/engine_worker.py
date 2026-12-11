"""Dedicated GPU worker process running Transform2ShapeEngine completely isolated from Gradio/Uvicorn."""

import argparse
import json
import os
import sys
import traceback

from PIL import Image

from .engine import Transform2ShapeEngine


def _atomic_write_json(path: str, data: dict) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Isolated Transform2Shape GPU worker")
    ap.add_argument("--ipc-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.ipc_dir, exist_ok=True)
    ready_file = os.path.join(args.ipc_dir, "ready.json")

    engine = Transform2ShapeEngine()
    engine.load()
    _atomic_write_json(
        ready_file,
        {
            "status": "ready",
            "pid": os.getpid(),
            "lora_loaded_stages": engine.lora_loaded_stages,
        },
    )

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        if req.get("cmd") == "shutdown":
            break
        req_id = str(req["req_id"])
        resp_file = os.path.join(args.ipc_dir, f"resp_{req_id}.json")
        try:
            img = Image.open(req["image_path"])
            summary = engine.generate(
                image=img,
                preset_name=req["preset_name"],
                seed=int(req["seed"]),
                render_preview_sheet=bool(req.get("render_preview_sheet", True)),
                pad_ratio_override=float(req["pad_ratio"]),
                decimation_override=int(req["decimation_target"]),
                texture_size_override=int(req["texture_size"]),
                use_lora=bool(req.get("use_lora", True)),
            )
            _atomic_write_json(resp_file, {"ok": True, "summary": summary})
        except Exception as exc:
            traceback.print_exc()
            _atomic_write_json(resp_file, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
