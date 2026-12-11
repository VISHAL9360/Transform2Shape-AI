# Transform2Shape AI — Execution Roadmap (`EXECUTION_ROADMAP.md`)

**Current Gate:** Phase 1 COMPLETED (Native Windows 11 Setup + RTX 3060 `512` & `1024_cascade` Inference Verified) — Ready for **Phase 2 (Inference Service & Quality Harness)** or **Phase 3 (Web Application)**.

---

## Phase 0 — Engineering Audit (COMPLETED)
- [x] Inspected OS, CPU, RAM, GPU (`RTX 3060 12,288 MiB`), storage (`C:` 28.72 GB, `E:` 188.20 GB, `G:` 369.36 GB), and installed tools (`TCS` user).
- [x] Audited `G:\Vishal.k\TRELLIS.2-main` and `E:\TRELLIS.2-main` (identified empty `o-voxel/third_party/eigen` submodule and missing weights).
- [x] Verified Hugging Face model manifests, sizes (~16.2 GB total inference weights), and gating (`facebook/dinov3-vitl16-pretrain-lvd1689m` manual gate; `briaai/RMBG-2.0` auto gate / NC license).
- [x] Verified Windows MSVC build support in `CuMesh`, `FlexGEMM`, `nvdiffrast`, and `nvdiffrec` `setup.py` files, plus `nvidia::cuda-toolkit=12.4` & `triton-windows` availability.
- [x] Produced and updated 5 architecture and audit deliverables in `G:\vishal k\`.

---

## Phase 1 — Native Windows Environment & Toolchain Setup (on `G:`) — COMPLETED
**Goal:** Establish a clean, reproducible native Windows 11 Python 3.10 + CUDA 12.4 runtime on `G:\t2s_env\` without touching `C:`'s low free space or modifying `G:\Vishal.k\TRELLIS.2-main`.

1. **Provision Directory Structure & Caches on `G:` (DONE):**
   - Tools & Conda root: `G:\t2s_env\miniforge3\` (`G:\vishal k\` holds project docs and activation scripts; no-space `G:\t2s_env\` prevents Conda/NVCC/Ninja space-in-path failures).
   - Caches & local models: `G:\t2s_env\cache\` and `G:\t2s_env\models\` (`G:\Vishal.k\TRELLIS.2-main` left completely untouched).
   - Activation scripts: `G:\vishal k\activate_trellis2.ps1` and `G:\vishal k\activate_trellis2.bat`.
2. **Install Miniforge3 + Git + Python 3.10 + CUDA 12.4 + Core Python Stack (DONE):**
   - Installed `Miniforge3 26.9.4-2` to `G:\t2s_env\miniforge3`.
   - Created `trellis2` env (`G:\t2s_env\miniforge3\envs\trellis2`) with `python=3.10.22`, `git=2.56.1`, `ninja=1.13.2`, `cmake=4.5.1`, and `cuda-toolkit=12.4.1` (`nvcc 12.4.131`).
   - Installed `torch==2.6.0+cu124`, `torchvision==0.21.0+cu124`, `triton-windows==3.2.0.post21`, `xformers==0.0.29.post3`, `transformers==5.20.2`, `gradio==6.0.1`, `trimesh`, `utils3d`, `opencv-python-headless`, `imageio`, `kornia`, `timm`, `lpips`, `huggingface_hub`, `safetensors`, `einops==0.8.2`.
3. **MSVC C++ Build Tools & Native Windows Extension Builds (DONE):**
   - Installed VS 2022 Build Tools (`17.14.46`, `cl.exe 19.44.35230`) + Windows SDK (`10.0.26100.0`) to `G:\t2s_env\vs2022_buildtools`.
   - Cloned `microsoft/TRELLIS.2` (`--recursive`, with `o-voxel/third_party/eigen`), `NVlabs/nvdiffrast` (`v0.4.0`), `JeffreyXiang/nvdiffrec` (`renderutils`), `JeffreyXiang/CuMesh`, and `JeffreyXiang/FlexGEMM` into `G:\t2s_env\vendor\`.
   - Compiled & installed `nvdiffrast-0.4.0`, `nvdiffrec_render-0.0.0`, `cumesh-0.0.1`, `flex_gemm-1.0.0` (with Windows `nvcc 12.4` template fix in `sparse_neighbor_map.cu`), and `o_voxel-0.0.1` (with MSVC flags + `C2398`/`C3688` fixes).
4. **Hugging Face Auth & Local Model Provisioning (DONE):**
   - Authenticated HF user `karuppann`, received Meta approval for `facebook/dinov3-vitl16-pretrain-lvd1689m`, and downloaded all 7 `TRELLIS.2-4B` inference checkpoints + `ss_dec_conv3d_16l8_fp16` + `ZhengPeng7/BiRefNet` + `DINOv3-ViT-L/16` locally into `G:\t2s_env\models\` (swapped `briaai/RMBG-2.0` → MIT `ZhengPeng7/BiRefNet` in local `pipeline.json`).
5. **RTX 3060 Native Windows Smoke Tests & Verified Benchmarks (DONE):**
   - **`512` mode (`G:\vishal k\smoke_test_512.glb`):** Inference `88.24s` (`2.65 GB` peak CUDA allocated), GLB export `17.89s` (`1.59 GB` peak CUDA allocated), verified `257,644` verts / `247,552` faces (`12.05 MB`).
   - **`1024_cascade` (`max_num_tokens=16384`, `G:\vishal k\smoke_test_1024.glb`):** Inference `233.14s` (`6.20 GB` peak CUDA allocated), GLB export `125.92s` (`7.08 GB` peak CUDA allocated), verified `473,710` verts / `490,762` faces (`21.20 MB`).

**Exit Gate 1 PASSED.** Ready to proceed to Phase 2 (Inference Service & Quality Harness) and Phase 3 (Web Application) upon approval.

---

## Phase 2 — Inference Service & Quality Harness
**Goal:** Build a reliable, crash-resistant inference worker with product-image preprocessing and automated mesh/PBR validation.

1. **Image Validation & Preprocessing Module:**
   - Aspect-preserving square padding (10–15% margin) + `ZhengPeng7/BiRefNet` background removal + foreground ratio & resolution checks.
2. **Memory-Safe TRELLIS.2 Wrapper (`trellis2_worker`):**
   - `low_vram=True` enforcement, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, configurable `pipeline_type` (`512`, `1024_cascade`), capped `max_num_tokens` (`16384–24576` for 12 GB GPUs), single-job GPU mutex, and `torch.cuda.empty_cache()` cleanup after each stage.
3. **Geometry & Material Validator:**
   - Automated checks on exported `trimesh.Trimesh` (non-empty geometry, finite bounds, polycount, UV presence, PBR texture channel sanity).
4. **Benchmark Suite:**
   - Test across diverse product categories (footwear, electronics, furniture, glassware/translucent items, apparel) to document failure modes and prompt/preprocessing heuristics.

**Exit Gate 2:** >= 90% valid GLB export rate across a 15–20 image multi-category product benchmark without OOM crashes on RTX 3060.

---

## Phase 3 — Transform2Shape AI Web Application
**Goal:** Deliver a stable full-stack web platform for real users.

1. **Backend API (FastAPI + PostgreSQL + File/Object Store):**
   - Endpoints: `POST /api/jobs` (image upload + preset), `GET /api/jobs/{id}` (status/progress/QA metrics), `GET /api/jobs/{id}/model.glb`, `GET /api/jobs` (history).
   - Async job queue decoupling HTTP requests from GPU worker execution.
2. **Frontend Web App (Next.js + TypeScript + Three.js / Model Viewer):**
   - Drag-and-drop image upload, preprocessing mask preview, generation quality presets (`Fast 512` / `High Quality 1024`), live job progress, interactive 3D PBR viewer (environment lighting, wireframe/normal/base-color inspection), and `.glb` download.
3. **Stability & Observability:**
   - Structured logging, GPU VRAM/timeout watchdog, automatic temp file cleanup.

**Exit Gate 3:** End-to-end user flow verified locally (upload product image → background removal preview → 3D generation → interactive Three.js PBR preview → GLB download).

---

## Phase 4 — Cloud GPU Scaling & Optional Domain Adaptation (Future)
**Goal:** Overcome RTX 3060 12 GB limits for production concurrency, `1536_cascade`, and custom product adaptation.

1. **Local Windows Dev Inference Worker:**
   - Complete **Phase 2** wrapper natively on Windows (`trellis2_worker` in `G:\vishal k\tools\miniforge3\envs\trellis2`) and connect to the FastAPI control plane.
2. **Optional Cloud GPU Scaling (Production Burst / `1536_cascade`):**
   - Containerize the Phase 2 worker (Docker + NVIDIA Container Toolkit) and deploy to cloud GPUs (L40S 48 GB / A100 80 GB) with `low_vram=False` and `1024_cascade` / `1536_cascade` enabled.
2. **Domain Fine-Tuning / LoRA (Only if Pretrained Quality Falls Short on Specific Product Verticals):**
   - Curate and preprocess domain 3D product dataset using `data_toolkit` (Blender + `o-voxel`).
   - Implement PEFT/LoRA or run `train.py` full fine-tuning on remote >= 48–80 GB GPUs (never on local RTX 3060 12 GB).
3. **Commercial Licensing Finalization:**
   - Audit `nvdiffrast`/`nvdiffrec` and DINOv3 licensing for commercial SaaS deployment; replace or license restricted components before public launch.
