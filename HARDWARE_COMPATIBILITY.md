# Transform2Shape AI — Hardware Compatibility & Feasibility Analysis (`HARDWARE_COMPATIBILITY.md`)

**Target GPU Verified:** NVIDIA GeForce RTX 3060 — **12,288 MiB (12 GB) GDDR6 VRAM**, Ampere Architecture (SM 8.6), WDDM Driver `610.88` (CUDA UMD `13.3`)  
**Host Compute Verified:** Intel Core i7-12700K (12C/20T), 63.75 GiB (~64 GB) RAM, Windows 11 Pro (`10.0.26300`)  
**Storage Verified:** `C:` 28.72 GB free | `E:` 188.20 GB free | `G:` 369.36 GB free

---

## 1. TRELLIS.2 Official Requirements vs. Local Hardware

| Dimension | Official TRELLIS.2 Specification (Verified from `README.md` & `setup.sh`) | Local Workstation (`TCS`) | Gap / Compatibility Verdict |
|---|---|---|---|
| **OS** | Linux only ("The code is currently tested only on Linux") | Windows 11 Pro (Native Windows target requested; no Ubuntu/WSL2) | **Requires Native Windows Porting.** Upstream `setup.sh` targets Linux bash/apt, though `CuMesh`, `FlexGEMM`, `nvdiffrast`, and `nvdiffrec` `setup.py` files already contain Windows MSVC build paths (`os.name == 'nt'` / `IS_WINDOWS`). Requires `triton-windows`, `xformers` (or Win `flash-attn`), MSVC C++ Build Tools, CUDA 12.4 (`conda` on `G:`), and MSVC flags for `o-voxel`. |
| **GPU VRAM** | **>= 24 GB VRAM** ("verified on NVIDIA A100 and H100 GPUs") | **12,288 MiB (12 GB)** on RTX 3060 | **50% below official minimum.** Full-residency (`low_vram=False`) OOMs; `low_vram=True` offloading is mandatory and caps max tokens/resolution. |
| **Compute Capability / Precision** | BF16 + FP16 (`configs/gen/*.json` use `bfloat16`; VAEs use `fp16`) | RTX 3060 (Ampere SM 8.6) natively supports FP16 & BF16 Tensor Cores | **Compatible** (unlike V100/T4, Ampere supports `flash-attn` and `bfloat16`). |
| **System RAM** | Not specified, high for CPU↔GPU `low_vram` staging | **63.75 GiB (~64 GB)** | **Strong advantage.** Comfortably holds ~16 GB of offloaded model weights in host RAM during `low_vram=True` swapping. |
| **CUDA Toolkit** | Recommended CUDA Toolkit **12.4** (`torch==2.6.0`, `cu124`) | Driver supports up to CUDA **13.3**, but **no CUDA Toolkit (`nvcc`) installed** | **Missing.** Install `nvidia::cuda-toolkit=12.4` / `cuda-nvcc=12.4` inside Conda env on `G:` (avoids `C:` bloat & admin install) + MSVC C++ Build Tools + Windows SDK. |
| **Storage** | ~16 GB weights + env (~10–15 GB) + datasets | `C:` **28.72 GB free**; `G:` **369.36 GB free** | `C:` will fill up immediately. Install Miniforge3, Conda envs, `HF_HOME`, `TORCH_HOME`, and repo on `G:\vishal k\`. |

---

## 2. Memory Budget Breakdown (Pretrained Model Weights)

Verified file sizes from `https://huggingface.co/api/models/microsoft/TRELLIS.2-4B/tree/main/ckpts` and `microsoft/TRELLIS-image-large`:

| Component | Checkpoint / Model ID | Precision | Disk / Weight Footprint | Loaded During Inference? |
|---|---|---|---|---|
| Background Removal | `briaai/RMBG-2.0` (`BiRefNet` wrapper) | FP32/FP16 | ~0.9 GB (est. standard BiRefNet) | Stage 0 (preprocessing) |
| Image Feature Extractor | `facebook/dinov3-vitl16-pretrain-lvd1689m` (ViT-L/16) | FP16/BF16 | ~1.2 GB (est. ViT-L) | Conditioning (`512` / `1024`) |
| Stage 1 Flow (Sparse Structure) | `ss_flow_img_dit_1_3B_64_bf16.safetensors` | BF16 | **2,464.70 MB (~2.41 GB)** | Stage 1 |
| Stage 1 SS Decoder | `TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16` | FP16 | **140.75 MB (~0.14 GB)** | Stage 1 decode |
| Stage 2 Shape Flow (512) | `slat_flow_img2shape_dit_1_3B_512_bf16.safetensors` | BF16 | **2,464.84 MB (~2.41 GB)** | Stage 2 (`512`, `1024_cascade`, `1536_cascade`) |
| Stage 2 Shape Flow (1024) | `slat_flow_img2shape_dit_1_3B_1024_bf16.safetensors` | BF16 | **2,464.84 MB (~2.41 GB)** | Stage 2 (`1024`, `1024_cascade`, `1536_cascade`) |
| Shape SC-VAE Decoder | `shape_dec_next_dc_f16c32_fp16.safetensors` | FP16 | **904.55 MB (~0.88 GB)** | Stage 2 upsample & decode |
| Stage 3 Texture Flow (512) | `slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors` | BF16 | **2,464.94 MB (~2.41 GB)** | Stage 3 (`512` only) |
| Stage 3 Texture Flow (1024) | `slat_flow_imgshape2tex_dit_1_3B_1024_bf16.safetensors` | BF16 | **2,464.94 MB (~2.41 GB)** | Stage 3 (`1024`, `1024_cascade`, `1536_cascade`) |
| Texture SC-VAE Decoder | `tex_dec_next_dc_f16c32_fp16.safetensors` | FP16 | **904.52 MB (~0.88 GB)** | Stage 3 decode |
| Encoders (Texturing / Training only) | `shape_enc_...` (675.96 MB) + `tex_enc_...` (675.96 MB) | FP16 | **1,351.92 MB (~1.32 GB)** | Not needed for Img2-3D inference |

- **Total `Trellis2ImageTo3DPipeline` weights:** ~14.1 GB (TRELLIS.2 + SS decoder) + ~2.1 GB (DINOv3 + rembg) ≈ **~16.2 GB**.
- **With `low_vram=False`:** Exceeds 12 GB VRAM before inference even begins → **Guaranteed OOM**.
- **With `low_vram=True` (default in `Trellis2ImageTo3DPipeline`):** Only **one submodel** resides on CUDA at a time (~2.41 GB peak model weight for any 1.3B DiT, or ~0.88 GB for a decoder), leaving **~9.5 GB VRAM** for sparse activations, attention maps, and mesh post-processing.

---

## 3. Five-Workload Feasibility Verdict (RTX 3060 12 GB)

### Workload 1: Can the RTX 3060 run the pretrained model?
**Verdict: CONDITIONAL YES (on native Windows 11, with `low_vram=True` + Windows CUDA/Triton toolchain).**  
- **Why Windows requires custom build steps:** Upstream `setup.sh` is Linux-only (`apt` + bash). However, inspecting the upstream extension repos reveals that `CuMesh`, `FlexGEMM`, `nvdiffrast`, and `nvdiffrec` (`renderutils`) already include native Windows MSVC compile/link logic in `setup.py`. Running natively on Windows requires:
  1. `Miniforge3` + `python=3.10` + `torch==2.6.0+cu124` on `G:`
  2. `triton-windows` (`3.2.0.post*`, compatible with PyTorch 2.6) for `FlexGEMM`
  3. `ATTN_BACKEND=xformers` (or Windows `flash-attn` wheel) since `sparse/attention/windowed_attn.py` supports `xformers` or `flash_attn`
  4. `MSVC C++ Build Tools` + Windows SDK (`cl.exe`) + `CUDA 12.4` (`nvcc`) to compile `CuMesh`, `FlexGEMM`, `nvdiffrast`, `nvdiffrec`, and `o-voxel` (with Eigen populated and MSVC flags added)
- **VRAM Bottleneck:** Single-model peak activation + `max_num_tokens` memory during `shape_slat_flow_model_1024`, `shape_slat_decoder`, and `o_voxel.postprocess.to_glb`.

### Workload 2: Can the RTX 3060 generate inference outputs?
**Verdict: CONDITIONAL YES — reliable at `512` and constrained `1024_cascade`; UNRELIABLE / OOM-prone at `1536_cascade` or uncapped `1024`.**

| Pipeline Mode | `max_num_tokens` & Export Budget | RTX 3060 (12 GB) Feasibility | Expected Bottleneck |
|---|---|---|---|
| **`512`** | `max_num_tokens` N/A (single stage, `ss_res=32`), `decimation_target=250k–500k`, `texture_size=1024–2048` | **Feasible** | Slowed only by CPU↔GPU weight swapping in `low_vram=True` and `flash-attn`/`sdpa` speed (~112W–170W, 360-bit/192-bit bus vs H100 HBM3). |
| **`1024_cascade`** | Cap `max_num_tokens` at **16,384–24,576** (default is `49,152`!), `decimation_target <= 500k`, `texture_size=2048` | **Feasible with tuning** | Default `max_num_tokens=49152` + `mesh.simplify(16777216)` + `texture_size=4096` + `render_snapshot(..., ssaa=2)` in `app.py` risks 12 GB OOM in `CuMesh`/`nvdiffrast` rasterization. |
| **`1024` (direct)** | `ss_res=64` (8× more SS voxels than `ss_res=32`) | **High OOM Risk** | Unbounded token count at stage 2 without cascade pruning. |
| **`1536_cascade`** | High-res `shape_slat_decoder` + `tex_slat_decoder` + `to_glb(texture_size=4096)` | **Likely OOM / Unreliable** | Sparse UNet VAE decoder activations + UV rasterization + BVH build exceed 12 GB. |

> [!TIP]
> **Production Web Preview Optimization:** Upstream `app.py` calls `render_utils.render_snapshot(mesh, resolution=1024, ssaa=2, nviews=8)` across 6 render modes (48 images) via `nvdiffrast` before GLB export. Replacing that server-side 48-frame render with client-side WebGL (`Three.js` / `<model-viewer>`) preview of the exported `.glb` eliminates a major VRAM spike and cuts inference latency dramatically on RTX 3060.

### Workload 3: Can the RTX 3060 fine-tune any supported components?
**Verdict: NO for official training/fine-tuning configs; NOT SUPPORTED out-of-the-box for PEFT/LoRA.**  
- **Exact Bottleneck (VRAM math):**
  - `train.py` + `BasicTrainer` perform full-parameter training with `AdamW` + `EMA` (`ema_rate: [0.9999]`).
  - For any single 1.3B DiT (`2.46 GB` in BF16):
    - BF16 parameters: ~2.6 GB
    - FP32 AdamW momentum + variance (`m`, `v`): ~10.4 GB
    - Gradients: ~2.6 GB
    - EMA parameters (if on GPU or pinned) + activations (`batch_size_per_gpu: 8` or even `1`, `max_tokens: 8192–32768`) + DINOv3 conditioning: **>18–26 GB minimum**, even with `use_checkpoint=true`.
  - For SC-VAE fine-tuning (`shape_vae_next_dc_f16c32_fp16_ft_512.json`): `fp16_mode: "inflat_all"` creates FP32 master parameters alongside FP16 model + AdamW + differentiable `nvdiffrast` rendering losses (`1024x1024` depth/normal/SSIM/LPIPS), exceeding 12 GB.
  - **Codebase Gap:** `trellis2` contains **zero LoRA / QLoRA / PEFT implementation** (`lora`/`peft` absent across `trellis2/`). Furthermore, `BasicTrainer.finetune_from()` calls `torch.load(..., weights_only=True)` expecting `.pt` state dicts rather than Hugging Face `.safetensors`.
- **Alternative:** Keep RTX 3060 strictly for **local inference, preprocessing, and UI/backend integration**. Run any LoRA/adapter fine-tuning or full fine-tuning on **remote GPUs** (e.g., 1× A100 40/80 GB, L40S 48 GB, or H100 80 GB).

### Workload 4: Can the RTX 3060 workstation process large datasets?
**Verdict: PARTIAL (small custom product batches only); NO for large-scale datasets (Objaverse-XL / ABO / TexVerse).**  
- **CPU/RAM Capability:** The `i7-12700K` (20 threads) + 64 GB RAM can run `data_toolkit` CPU stages (`dump_mesh.py`, `dump_pbr.py`, `dual_grid.py`, `voxelize_pbr.py`, `asset_stats.py`) for **small curated product sets (100–2,000 assets)** once Blender + `o-voxel` are installed.
- **Exact Bottlenecks for Large Datasets:**
  1. **Storage:** Total free space across `E:` + `G:` is ~557 GB (minus OS/env/model overhead ≈ ~480 GB usable). Objaverse-XL raw meshes + PBR dumps + multi-resolution O-Voxels + latents + 16-view conditional renders require **multiple terabytes**.
  2. **Compute & GPU Encoding:** `encode_shape_latent.py`, `encode_pbr_latent.py`, `encode_ss_latent.py`, and `render_cond.py` are designed for multi-node/multi-GPU parallelization (`--rank`, `--world_size`). Processing tens/hundreds of thousands of assets on one workstation would take weeks.

### Workload 5: Can the RTX 3060 perform the complete training workload?
**Verdict: NO — Hard infeasible.**  
- Complete TRELLIS.2 training requires training 5 separate models (`shape_vae`, `tex_vae`, `ss_flow_1.3B`, `shape_slat_flow_1.3B`, `tex_slat_flow_1.3B`) at `max_steps: 1,000,000` each with `batch_size_per_gpu: 4–8` across multi-node/multi-GPU DDP A100/H100 clusters. On an RTX 3060 12 GB, this fails immediately on VRAM and would require years of wall-clock compute even if memory fit.

---

## 4. Recommended Hardware Strategy for Transform2Shape AI

| Workload | Local RTX 3060 (12 GB) Native Windows | Remote Cloud GPU (e.g., L40S 48 GB / A100 80 GB / H100) |
|---|---|---|
| **Pretrained Inference (`512` & tuned `1024_cascade`)** | **Primary Dev & Staging Target** (with `low_vram=True`, token cap) | **Production Burst / High-Res `1024`–`1536_cascade`** |
| **Product-Specific Quality Tuning** | Pre/post-processing, prompt/image normalization, rembg swap, GLB validation | Custom fine-tuning / LoRA (if engineered) on curated product datasets |
| **Small Dataset Prep (<= 1,000 assets)** | **Feasible** on `i7-12700K` + 64 GB RAM (`G:` storage) | Optional for fast multi-view rendering/encoding |
| **Full Training / Large Datasets** | **Do not attempt** | **Required** (multi-GPU cluster + TB object storage) |
