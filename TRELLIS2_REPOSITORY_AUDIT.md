# Transform2Shape AI — TRELLIS.2 Repository Audit (`TRELLIS2_REPOSITORY_AUDIT.md`)

**Inspected Paths:** `G:\Vishal.k\TRELLIS.2-main` and `E:\TRELLIS.2-main` (identical 271-file ZIP extracts)  
**Remote Manifest Verified:** `https://huggingface.co/microsoft/TRELLIS.2-4B` & `https://huggingface.co/microsoft/TRELLIS-image-large`

---

## 1. Repository Completeness Assessment

| Check | Status | Verified Finding |
|---|---|---|
| **Core Python Source (`trellis2/`)** | Complete | Pipelines, models, sparse modules, samplers, renderers, representations, trainers, and utils all present. |
| **Dataset Toolkit (`data_toolkit/`)** | Complete | Download, Blender mesh/PBR dump, dual-grid/voxelization, latent encoding, and conditional rendering scripts present. |
| **Training Configs (`configs/`)** | Complete | 9 JSON configs (`5` under `configs/gen/`, `4` under `configs/scvae/`). |
| **Inference Demos & Entrypoints** | Complete | `example.py`, `example_texturing.py`, `app.py` (Gradio), `app_texturing.py`, `train.py`. |
| **Git Metadata (`.git/`)** | **Missing** | Downloaded as GitHub ZIP (`TRELLIS.2-main`), not cloned via `git clone`. |
| **Submodule `o-voxel/third_party/eigen`** | **INCOMPLETE (EMPTY)** | `.gitmodules` points to `https://gitlab.com/libeigen/eigen.git`, but **`o-voxel\third_party\eigen` has 0 files**. Compiling `o-voxel` (`setup.py` adds `include_dirs: third_party/eigen`) **will fail** until Eigen is populated or repo is re-cloned with `--recursive`. |
| **Local Checkpoints** | **Empty (0 files)** | No `.safetensors`, `.pt`, `.pth`, `.ckpt` files exist locally. |

---

## 2. Pretrained Checkpoints Available (Hugging Face)

Verified from `microsoft/TRELLIS.2-4B` (`pipeline.json`, `texturing_pipeline.json`, and `/tree/main/ckpts`):

| Role | Checkpoint Path | Size (MB) | Format / Dtype | Notes |
|---|---|---|---|---|
| **Stage 1 Flow (SS)** | `microsoft/TRELLIS.2-4B/ckpts/ss_flow_img_dit_1_3B_64_bf16` | 2,464.70 MB | `.safetensors` (BF16) | 1.3B-param Sparse Structure DiT |
| **Stage 1 SS Decoder** | `microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16` | 140.75 MB | `.safetensors` (FP16) | Cross-repo dependency from TRELLIS v1 |
| **Stage 2 Shape Flow (512)** | `microsoft/TRELLIS.2-4B/ckpts/slat_flow_img2shape_dit_1_3B_512_bf16` | 2,464.84 MB | `.safetensors` (BF16) | 1.3B-param `ElasticSLatFlowModel` |
| **Stage 2 Shape Flow (1024)** | `microsoft/TRELLIS.2-4B/ckpts/slat_flow_img2shape_dit_1_3B_1024_bf16` | 2,464.84 MB | `.safetensors` (BF16) | 1.3B-param `ElasticSLatFlowModel` |
| **Shape SC-VAE Decoder** | `microsoft/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16` | 904.55 MB | `.safetensors` (FP16) | `FlexiDualGridVaeDecoder` |
| **Shape SC-VAE Encoder** | `microsoft/TRELLIS.2-4B/ckpts/shape_enc_next_dc_f16c32_fp16` | 675.96 MB | `.safetensors` (FP16) | Used by `Trellis2TexturingPipeline` & data prep |
| **Stage 3 Tex Flow (512)** | `microsoft/TRELLIS.2-4B/ckpts/slat_flow_imgshape2tex_dit_1_3B_512_bf16` | 2,464.94 MB | `.safetensors` (BF16) | 1.3B-param `ElasticSLatFlowModel` |
| **Stage 3 Tex Flow (1024)** | `microsoft/TRELLIS.2-4B/ckpts/slat_flow_imgshape2tex_dit_1_3B_1024_bf16` | 2,464.94 MB | `.safetensors` (BF16) | 1.3B-param `ElasticSLatFlowModel` |
| **Texture SC-VAE Decoder** | `microsoft/TRELLIS.2-4B/ckpts/tex_dec_next_dc_f16c32_fp16` | 904.52 MB | `.safetensors` (FP16) | `SparseUnetVaeDecoder` (6-ch PBR output) |
| **Texture SC-VAE Encoder** | `microsoft/TRELLIS.2-4B/ckpts/tex_enc_next_dc_f16c32_fp16` | 675.96 MB | `.safetensors` (FP16) | Used for data encoding / VAE training |
| **Image Conditioner** | `facebook/dinov3-vitl16-pretrain-lvd1689m` | ~1.2 GB | HF Transformers | **`gated: manual`** — requires Meta license approval + HF token |
| **Background Removal** | `briaai/RMBG-2.0` (`pipeline.json`) / `ZhengPeng7/BiRefNet` (`BiRefNet.py` default) | ~0.9 GB | HF Transformers | **`briaai/RMBG-2.0` is `gated: auto` & Non-Commercial**; `ZhengPeng7/BiRefNet` is ungated MIT |

---

## 3. Dependencies, Python, PyTorch & CUDA Versions

Verified from `setup.sh` and `README.md`:
- **Operating System:** Tested **only on Linux** (Ubuntu). `setup.sh` uses `apt install -y libjpeg-dev` and `/tmp/extensions`.
- **Python:** `python=3.10` in `setup.sh --new-env` (`README.md` notes Python `>= 3.8`).
- **PyTorch & CUDA:** `torch==2.6.0`, `torchvision==0.21.0` with **CUDA 12.4** (`cu124` wheel index; `ROCm 6.2.4` also scripted for AMD).
- **Basic Python Packages (`--basic`):** `imageio`, `imageio-ffmpeg`, `tqdm`, `easydict`, `opencv-python-headless`, `ninja`, `trimesh`, `transformers`, `gradio==6.0.1`, `tensorboard`, `pandas`, `lpips`, `zstandard`, `utils3d` (pinned commit `9a4eb15e...`), `pillow-simd` (requires `libjpeg-dev`), `kornia`, `timm` (+ `huggingface_hub`, `safetensors` used in `models/__init__.py` & `pipelines/base.py`).
- **Compiled CUDA / Triton Extensions:**
  1. `flash-attn==2.7.3` (attention default; fallback `ATTN_BACKEND=xformers` in `trellis2/modules/attention/config.py` and `trellis2/modules/sparse/config.py` — note `sparse/attention/windowed_attn.py` **only implements `flash_attn` and `xformers`**, NOT `sdpa` or `naive`).
  2. `nvdiffrast` (`v0.4.0` from `NVlabs/nvdiffrast`) — CUDA rasterization for texture baking & rendering.
  3. `nvdiffrec` (`renderutils` branch from `JeffreyXiang/nvdiffrec`) — split-sum PBR renderer.
  4. `CuMesh` (`JeffreyXiang/CuMesh`) — CUDA mesh hole-filling, simplification, dual-contouring remesh, BVH, UV unwrapping.
  5. `FlexGEMM` (`JeffreyXiang/FlexGEMM`) — Triton-based sparse 3D convolutions & `grid_sample_3d` (default `SPARSE_CONV_BACKEND=flex_gemm`; alternatives `spconv`, `torchsparse` exist in `trellis2/modules/sparse/conv/`, though `postprocess.py` directly imports `flex_gemm.ops.grid_sample.grid_sample_3d`).
  6. `o-voxel` (`o-voxel/` local C++/CUDA extension) — requires `third_party/eigen` and C++17 NVCC compilation.

---

## 4. Image Preprocessing, Inference Interface & Output Formats

### Image Preprocessing (`Trellis2ImageTo3DPipeline.preprocess_image`)
1. Checks if input `PIL.Image` is `RGBA` with non-opaque alpha (`not np.all(alpha == 255)`).
2. Downscales if `max(width, height) > 1024` using `LANCZOS`.
3. If no valid alpha mask exists, converts to `RGB` and runs `rembg_model` (`BiRefNet` / `briaai/RMBG-2.0` at `1024x1024`).
4. Computes tight square bounding box around `alpha > 0.8 * 255` (`size = max(w, h)`), crops, premultiplies RGB by alpha (`rgb * alpha` onto black background), and returns an RGB `PIL.Image`.
5. Conditioning (`get_cond`): `DinoV3FeatureExtractor` resizes to `512x512` and/or `1024x1024`, ImageNet-normalizes, and extracts patch tokens (`1024`-dim conditioning).

### Inference Interface (`Trellis2ImageTo3DPipeline.run`)
- `pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")`
- `outputs = pipeline.run(image, num_samples=1, seed=42, sparse_structure_sampler_params={}, shape_slat_sampler_params={}, tex_slat_sampler_params={}, preprocess_image=True, return_latent=False, pipeline_type='1024_cascade', max_num_tokens=49152)`
- **Supported `pipeline_type` values:** `'512'`, `'1024'`, `'1024_cascade'` (default), `'1536_cascade'`.
- **Internal Stages:**
  1. `sample_sparse_structure` → 3D occupied coordinates (`32³` for `512`/cascades, `64³` for `1024`).
  2. `sample_shape_slat` / `sample_shape_slat_cascade` → 32-channel shape structured latent (`SparseTensor`).
  3. `sample_tex_slat` → 32-channel texture structured latent conditioned on image + normalized `shape_slat`.
  4. `decode_latent` → `List[MeshWithVoxel]` (`vertices`, `faces`, `coords`, `attrs` with 6 PBR channels: `base_color [0:3]`, `metallic [3:4]`, `roughness [4:5]`, `alpha [5:6]`).
- **Also available:** `Trellis2TexturingPipeline` (`app_texturing.py`, `example_texturing.py`) to re-texture an existing mesh from an image prompt.

### Output Representations & Export Formats
- **Native in-memory:** `MeshWithVoxel` (dual-grid mesh + sparse volumetric PBR attribute tensor).
- **Direct O-Voxel I/O (`o_voxel.io`):** `.vxz` (compressed Z-order/Hilbert sparse voxel format), `.npz`, `.ply` (point cloud).
- **Standard 3D Export (`o_voxel.postprocess.to_glb` → `trimesh.Trimesh`):**
  - Performs hole filling, BVH construction, dual-contouring remeshing (`cumesh.remeshing.remesh_narrow_band_dc`) or topology cleanup, quadric decimation (`decimation_target`), chart-based UV unwrapping (`mesh.uv_unwrap`), `nvdiffrast` UV rasterization + BVH surface projection + trilinear `grid_sample_3d` PBR baking + OpenCV `INPAINT_TELEA` UV seam dilation.
  - Produces a `trimesh.Trimesh` with `PBRMaterial` (`baseColorTexture` RGBA, `metallicRoughnessTexture` with Green=Roughness & Blue=Metallic, `alphaMode='OPAQUE'` by default).
  - Exported via `glb.export("sample.glb", extension_webp=True)` (WebP-compressed GLB; `trimesh` can also export `.gltf`, `.obj`, `.ply`, `.stl`, though PBR metallic-roughness maps are natively preserved in `.glb`/`.gltf`).

---

## 5. Training, Fine-Tuning & Dataset Requirements

- **Training Entrypoint (`train.py`):** Supports single-GPU and multi-node DDP (`--num_nodes`, `--num_gpus`, `--config`, `--output_dir`, `--load_dir`, `--ckpt`, `--data_dir`, `--tryrun`, `--profile`).
- **Supported Configs (`configs/`):**
  - SC-VAEs: `shape_vae_next_dc_f16c32_fp16.json`, `shape_vae_next_dc_f16c32_fp16_ft_512.json`, `tex_vae_next_dc_f16c32_fp16.json`, `tex_vae_next_dc_f16c32_fp16_ft_512.json`.
  - Flow DiTs: `ss_flow_img_dit_1_3B_64_bf16.json`, `slat_flow_img2shape_dit_1_3B_512_bf16.json`, `slat_flow_img2shape_dit_1_3B_512_bf16_ft1024.json`, `slat_flow_imgshape2tex_dit_1_3B_512_bf16.json`, `slat_flow_imgshape2tex_dit_1_3B_512_bf16_ft1024.json`.
- **Fine-Tuning Reality Check:**
  - `BasicTrainer.finetune_from()` supports loading initial weights via `finetune_ckpt` in config JSON, **but calls `torch.load(..., weights_only=True)`** (expects `.pt` state dicts; HF releases `.safetensors`).
  - **No LoRA / PEFT / QLoRA** exists in the repository; all trainers update full model parameters with AdamW + EMA + `LinearMemoryController` elastic checkpointing.
- **Dataset Pipeline (`data_toolkit/README.md`):**
  - Requires `open3d`, `objaverse`, `open_clip_torch`, `huggingface_hub[cli]`, and **Blender** (for `blender_script/dump_mesh.py`, `dump_pbr.py`, `render_cond.py`).
  - 7-stage pipeline: `build_metadata.py` → `download.py` → `dump_mesh.py` / `dump_pbr.py` / `asset_stats.py` → `dual_grid.py` / `voxelize_pbr.py` (resolutions `256,512,1024`) → `encode_shape_latent.py` / `encode_pbr_latent.py` / `encode_ss_latent.py` → `render_cond.py` (16 views default).

---

## 6. License & Usage Restrictions

| Component | License / Restriction | Commercial Platform Impact (Transform2Shape AI) |
|---|---|---|
| **TRELLIS.2 Code & 4B Weights** | **MIT License** (`LICENSE` file verified) | Commercial use permitted with attribution/notice. |
| **`nvdiffrast` & `nvdiffrec`** | NVIDIA Source Code License (non-commercial / research terms in NVIDIA licenses — verify exact `LICENSE.txt` before commercial deployment!) | **Legal review required** for commercial SaaS; may restrict commercial hosting of `nvdiffrast`/`nvdiffrec` rendering/baking. |
| **`briaai/RMBG-2.0`** (in `pipeline.json`) | Gated (`auto`); BRIA RMBG-2.0 carries **Non-Commercial CC-BY-NC-4.0** terms unless licensed | **Replace** with MIT-licensed `ZhengPeng7/BiRefNet` (already default in `BiRefNet.py`) or another commercial-safe segmentation model. |
| **`facebook/dinov3-vitl16-pretrain-lvd1689m`** | **`gated: manual`** — governed by Meta DINOv3 License | Must request access on Hugging Face and review Meta's DINOv3 license terms for commercial SaaS compliance. |
