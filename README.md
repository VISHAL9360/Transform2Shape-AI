# Transform2Shape AI

Image-to-3D PBR asset generation platform built on **Microsoft TRELLIS.2-4B** with **parameter-efficient Product-Adapted LoRA** weights, an isolated GPU worker architecture, enhanced `BiRefNet` preprocessing, and automated `.glb` geometry/PBR validation — tuned for **12 GB RTX 3060** hardware on Windows.

## Key Features
- **3-Stage Product-Adapted LoRA (`rank=16`, `alpha=32`, `1.42%` trainable params):** Fine-tuned `ss_flow`, `shape_slat`, and `tex_slat` on 197 multi-view HDRI PBR assets (788 views across ABO, PolyHaven, and TexVerse-1K) with monotonic held-out validation MSE improvement and zero overfitting.
- **Isolated GPU Worker Studio (`web_app.py` + `engine_worker.py`):** Decouples PyTorch/CUDA from Gradio/Uvicorn for full-speed inference (`~49s` `quick_preview_512`, `~70–90s` `fast_512`, `~4.5m` `enhanced_product` 1024 cascade) and live Pretrained vs. LoRA toggling.
- **PBR & Geometry QA (`validator.py`):** Validates vertex/face counts, welded connected components, UV coordinates, and baked `base_color` / `metallic` / `roughness` maps on exported `.glb` files.

## Quick Start
```powershell
# Launch Web Studio (http://127.0.0.1:7860)
.\launch_web_app.bat

# Or run CLI
python -u -m transform2shape.cli path\to\product.jpg --preset fast_512
```
