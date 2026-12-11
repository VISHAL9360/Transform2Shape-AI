"""Transform2Shape AI — Production Web Studio (Gradio 6 UI + Isolated Fast GPU Worker)."""

import atexit
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from typing import Optional

ROOT_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_PARENT not in sys.path:
    sys.path.insert(0, ROOT_PARENT)

from transform2shape.config import DEFAULT_OUTPUT_DIR, PRESETS, configure_runtime_env

configure_runtime_env()

import gradio as gr
import numpy as np
from PIL import Image


IPC_DIR = os.path.join(DEFAULT_OUTPUT_DIR, "_worker_ipc")
UPLOAD_DIR = os.path.join(DEFAULT_OUTPUT_DIR, "_uploads")
os.makedirs(IPC_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

EXAMPLE_IMAGES = [
    p
    for p in [
        r"G:\t2s_datasets\gso\objects\JBL_Charge_Speaker_portable_wireless_wired_Green.thumbnail_0.jpg",
        r"G:\t2s_datasets\gso\objects\Black_Decker_Stainless_Steel_Toaster_4_Slice.thumbnail_0.jpg",
        r"G:\t2s_datasets\gso\objects\Mens_ASV_Billfish_Boat_Shoe_in_Tan_Leather_wmUJ5PbwANc.thumbnail_0.jpg",
        r"G:\t2s_datasets\gso\objects\Jansport_School_Backpack_Blue_Streak.thumbnail_0.jpg",
        r"G:\t2s_datasets\gso\objects\ACE_Coffee_Mug_Kristen_16_oz_cup.thumbnail_0.jpg",
    ]
    if os.path.exists(p)
]


class IsolatedEngineClient:
    """Keeps PyTorch/CUDA in a clean dedicated process so Uvicorn/Gradio never slows CUDA execution."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self.ready_info: dict = {}

    def start(self, wait_timeout: float = 240.0) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            for fname in os.listdir(IPC_DIR):
                try:
                    os.remove(os.path.join(IPC_DIR, fname))
                except OSError:
                    pass
            env = os.environ.copy()
            env["PYTHONPATH"] = f"{ROOT_PARENT};{env.get('PYTHONPATH', '')}".strip(";")
            self._proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "transform2shape.engine_worker", "--ipc-dir", IPC_DIR],
                cwd=ROOT_PARENT,
                stdin=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
                env=env,
            )
            ready_file = os.path.join(IPC_DIR, "ready.json")
            deadline = time.perf_counter() + wait_timeout
            while time.perf_counter() < deadline:
                if os.path.exists(ready_file):
                    with open(ready_file, "r", encoding="utf-8") as f:
                        self.ready_info = json.load(f)
                    print(f"[WebStudio] Isolated GPU worker ready: {self.ready_info}", flush=True)
                    return
                if self._proc.poll() is not None:
                    raise RuntimeError(f"GPU worker exited unexpectedly with code {self._proc.returncode}")
                time.sleep(0.25)
            raise TimeoutError("Timed out waiting for isolated GPU worker initialization.")

    def stop(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=3)
        except Exception:
            pass
        if proc.poll() is None:
            proc.kill()
        self._proc = None

    def generate(
        self,
        image: Image.Image,
        preset_name: str,
        use_lora: bool,
        seed: int,
        pad_ratio: float,
        decimation_target: int,
        texture_size: int,
    ) -> dict:
        self.start()
        req_id = uuid.uuid4().hex[:12]
        img_path = os.path.join(UPLOAD_DIR, f"input_{req_id}.png")
        image.save(img_path, format="PNG")
        resp_file = os.path.join(IPC_DIR, f"resp_{req_id}.json")

        payload = {
            "req_id": req_id,
            "image_path": img_path,
            "preset_name": preset_name,
            "use_lora": bool(use_lora),
            "seed": int(seed),
            "pad_ratio": float(pad_ratio),
            "decimation_target": int(decimation_target),
            "texture_size": int(texture_size),
            "render_preview_sheet": True,
        }

        with self._lock:
            if self._proc is None or self._proc.poll() is not None or self._proc.stdin is None:
                raise RuntimeError("GPU worker is not running.")
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
            while True:
                if os.path.exists(resp_file):
                    time.sleep(0.05)
                    with open(resp_file, "r", encoding="utf-8") as f:
                        res = json.load(f)
                    try:
                        os.remove(resp_file)
                        os.remove(img_path)
                    except OSError:
                        pass
                    if not res.get("ok"):
                        raise RuntimeError(res.get("error", "Unknown generation error"))
                    return res["summary"]
                if self._proc.poll() is not None:
                    raise RuntimeError(f"GPU worker exited during generation (code={self._proc.returncode})")
                time.sleep(0.15)


WORKER = IsolatedEngineClient()
atexit.register(WORKER.stop)


def run_generation(
    image: Image.Image,
    preset_name: str,
    use_lora: bool,
    seed: int,
    randomize_seed: bool,
    pad_ratio: float,
    decimation_target: int,
    texture_size: int,
):
    if image is None:
        raise gr.Error("Please upload a 2D product image first.")

    actual_seed = int(np.random.randint(0, 2**31 - 1)) if randomize_seed else int(seed)
    res = WORKER.generate(
        image=image,
        preset_name=preset_name,
        use_lora=bool(use_lora),
        seed=actual_seed,
        pad_ratio=float(pad_ratio),
        decimation_target=int(decimation_target),
        texture_size=int(texture_size),
    )
    qa = res["qa_report"]
    prep = res["preprocess_report"]
    t = res["timings_s"]
    v = res["peak_vram_gb"]
    lora_str = f"Active ({', '.join(res.get('lora_stages', []))})" if res.get("lora_active") else "Disabled (Pure Pretrained)"
    summary_md = (
        f"### QA Status: `{qa['status']}` (`{res['resolved_grid_res']}` grid | LoRA: `{lora_str}`)\n"
        f"- **Geometry:** `{qa['vertices']:,}` vertices | `{qa['faces']:,}` faces | Components: `{qa['connected_components']}` | UV: `{qa['has_uv']}`\n"
        f"- **PBR Maps:** Albedo `{qa['base_color_size']}` (`std={qa['base_color_std']}`) | Met/Rough `{qa['metallic_roughness_size']}` (`rough_std={qa['roughness_std']}`, `metal_std={qa['metallic_std']}`)\n"
        f"- **Framing:** Foreground `{prep['foreground_coverage']*100:.1f}%` | Removed speckles: `{prep['removed_speckle_components']}` | Warnings: `{prep['warnings'] or 'None'}`\n"
        f"- **Latency (`{t['total']}s` total):** Prep `{t['preprocess']}s` | Inf `{t['inference']}s` (`{v['inference']} GB` VRAM) | Preview `{t['preview_render']}s` | Export `{t['glb_export']}s` (`{v['glb_export']} GB` VRAM)\n"
        f"- **File:** `{os.path.basename(res['paths']['glb'])}` (`{qa['file_size_bytes']/1048576:.2f} MiB`)"
    )
    return (
        res["paths"]["foreground_rgba"],
        res["paths"]["preview_sheet"],
        res["paths"]["glb"],
        res["paths"]["glb"],
        summary_md,
        actual_seed,
    )


def on_preset_change(preset_name: str):
    p = PRESETS[preset_name]
    return p.pad_ratio, p.decimation_target, p.texture_size


with gr.Blocks(title="Transform2Shape AI — Product Image-to-3D Studio") as demo:
    gr.Markdown(
        "# Transform2Shape AI — Product-Adapted Image-to-3D Studio\n"
        "Powered by **TRELLIS.2-4B + Product-Adapted LoRA** (isolated fast GPU worker, enhanced aspect-padded `BiRefNet` isolation, calibrated Flow-Euler sampling, surface-projected Dual Contouring remesh, and PBR `.glb` validation)."
    )
    with gr.Row():
        with gr.Column(scale=1, min_width=360):
            img_in = gr.Image(label="Upload 2D Product Image", type="pil", image_mode="RGBA", height=320)
            preset_dd = gr.Dropdown(
                choices=["fast_512", "quick_preview_512", "enhanced_product", "ultra_product_1024", "baseline_default"],
                value="fast_512",
                label="Quality Preset (RTX 3060 Safe — fast_512 ~70-90s)",
            )
            lora_chk = gr.Checkbox(value=True, label="Use Product-Adapted LoRA Weights")
            with gr.Accordion("Fine Control Overrides", open=False):
                seed_num = gr.Number(value=42, precision=0, label="Seed")
                rand_chk = gr.Checkbox(value=False, label="Randomize Seed")
                pad_sl = gr.Slider(0.0, 0.25, value=0.12, step=0.01, label="Canvas Margin Pad Ratio")
                dec_sl = gr.Slider(100_000, 600_000, value=250_000, step=25_000, label="Decimation Target Faces")
                tex_dd = gr.Radio([1024, 2048, 4096], value=2048, label="Baked PBR Texture Size")

            gen_btn = gr.Button("Generate 3D PBR Asset", variant="primary")
            if EXAMPLE_IMAGES:
                gr.Examples(examples=EXAMPLE_IMAGES, inputs=[img_in], label="Sample Product Images")

        with gr.Column(scale=2):
            glb_view = gr.Model3D(label="Interactive 3D PBR Preview (.glb)", height=460, clear_color=(0.14, 0.16, 0.20, 1.0))
            with gr.Row():
                prep_img = gr.Image(label="Preprocessed Foreground RGBA", height=240)
                sheet_img = gr.Image(label="4-View PBR Verification Sheet (Shaded / BaseColor / Normal)", height=240)
            qa_md = gr.Markdown("Upload an image and click **Generate 3D PBR Asset**.")
            dl_btn = gr.DownloadButton(label="Download Verified .glb")

    preset_dd.change(on_preset_change, inputs=[preset_dd], outputs=[pad_sl, dec_sl, tex_dd])
    gen_btn.click(
        run_generation,
        inputs=[img_in, preset_dd, lora_chk, seed_num, rand_chk, pad_sl, dec_sl, tex_dd],
        outputs=[prep_img, sheet_img, glb_view, dl_btn, qa_md, seed_num],
    )


if __name__ == "__main__":
    WORKER.start()
    allowed = [
        r"G:\t2s_datasets\gso\objects",
        DEFAULT_OUTPUT_DIR,
        os.path.dirname(os.path.abspath(__file__)),
    ]
    demo.queue(max_size=8).launch(server_name="127.0.0.1", server_port=7860, share=False, allowed_paths=allowed)
