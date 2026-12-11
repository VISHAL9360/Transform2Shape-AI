# Transform2Shape AI — Production System Architecture (`SYSTEM_ARCHITECTURE.md`)

## 1. Architectural Principles

1. **Decoupled Control Plane & GPU Worker Plane:** Never run heavy PyTorch/CUDA inference inside synchronous HTTP request handlers. The web API validates requests, stores uploads, enqueues jobs, and streams progress/results; an isolated GPU worker executes TRELLIS.2 natively on Windows 11 (local dev/staging on `G:`) or Linux containers (cloud prod).
2. **Multi-Stage Quality Gate (Do Not Rely on Raw Model Output Alone):** Product images in the wild vary in framing, lighting, clutter, and aspect ratio. Upstream `Trellis2ImageTo3DPipeline.preprocess_image()` does basic background removal and tight cropping, which can distort framing or clip shadows/parts. Adding deterministic image QA, padding, and post-export mesh/PBR validation prevents silent failure modes.
3. **Client-Side 3D Preview vs. Server-Side Rendering:** Offload interactive 3D inspection (orbit, PBR lighting, wireframe, UV/channel checks) to `Three.js` / `@google/model-viewer` on the browser using the exported `.glb` rather than rendering 48 server-side images with `nvdiffrast` (saving ~40–60% GPU time and VRAM spikes on 12 GB GPUs).
4. **Commercial-Safe Component Swapping:** Replace `briaai/RMBG-2.0` with MIT-licensed `ZhengPeng7/BiRefNet` (already supported by `trellis2/pipelines/rembg/BiRefNet.py`) and keep `nvdiffrast` isolated in the baking/export adapter so commercial licensing alternatives can be swapped cleanly if needed.

---

## 2. End-to-End Pipeline & Data Flow

```mermaid
flowchart LR
    A["1. Image Upload"] --> B["2. Validation & Security"]
    B --> C["3. Image Preprocessing"]
    C --> D["4. Pretrained 3D Generation (TRELLIS.2)"]
    D --> E["5. Optional Refinement"]
    E --> F["6. Geometry & Material Validation"]
    F --> G["7. Asset Export (GLB / USDZ / OBJ)"]
    G --> H["8. Web Preview & Download"]
```

### Stage-by-Stage Engineering Specification

| Stage | Inputs & Outputs | Exact Component / Implementation | Checks & Failure Handling |
|---|---|---|---|
| **1. Image Upload** | User PNG/JPEG/WebP → Object storage (`job_id/raw.*`) | Next.js / React frontend → FastAPI upload endpoint (presigned URL or multipart) | Enforce size limit (e.g., <= 20 MB), rate limiting, job ID generation. |
| **2. Validation** | Raw bytes → Verified `RGB`/`RGBA` image metadata | Python `Pillow` + `python-magic` + EXIF orientation fix (`ImageOps.exif_transpose`) | Reject corrupt/animated files, enforce min resolution (e.g., `>= 256x256`, recommended `>= 512x512`), detect blank/flat images. |
| **3. Image Preprocessing** | Raw image → Centered, padded, alpha-matted `1024x1024` RGB/RGBA + mask | `ZhengPeng7/BiRefNet` (or `RMBG` with commercial license) + aspect-preserving square padding (`10–15%` margin before tight crop) | **Critical improvement over upstream:** Upstream `preprocess_image` crops tightly (`size * 1.0`) without margin; adding ~10% padding prevents edge-clipping on wide products (shoes, keyboards, furniture). Verify foreground area ratio (`5%–90%`). |
| **4. Pretrained 3D Generation** | Preprocessed image → `MeshWithVoxel` (`vertices`, `faces`, `coords`, `attrs`) | `Trellis2ImageTo3DPipeline` (`low_vram=True` on 12 GB RTX 3060; `low_vram=False` on >= 24 GB cloud GPU) | 1. `DinoV3FeatureExtractor` (`512` & `1024`)<br>2. `SparseStructureFlowModel` + `ss_dec_conv3d_16l8_fp16`<br>3. `ElasticSLatFlowModel` (`512` → optional `1024_cascade` with `max_num_tokens` cap `16384–24576` on 12 GB)<br>4. `FlexiDualGridVaeDecoder` + `SparseUnetVaeDecoder` |
| **5. Optional Refinement** | `MeshWithVoxel` / `shape_slat` → Refined mesh/PBR | **Path A:** Multi-seed / candidate selection (cloud GPU)<br>**Path B:** `Trellis2TexturingPipeline` re-texturing for existing CAD/clean meshes<br>**Path C:** Alpha-mode correction (`MASK`/`BLEND` for translucent products; upstream defaults to `OPAQUE`) & lighting/albedo normalization | Keep optional & modular; do not run heavy refinement on 12 GB local worker by default. |
| **6. Geometry & Material Validation** | Exported `trimesh.Trimesh` → QA report JSON + Pass/Warn/Fail | `trimesh` + NumPy validation checks (CPU) | Verify: non-empty vertices/faces, finite coordinates (no `NaN`/`Inf`), bounding box normalization (`[-0.5, 0.5]`), manifold/degenerate face ratio, face count within target budget, presence & non-blankness of `baseColorTexture` and `metallicRoughnessTexture`. |
| **7. Asset Export** | `MeshWithVoxel` → `.glb` (primary), `.obj`/`.ply`/`.vxz` (optional) | `o_voxel.postprocess.to_glb(...)` (`CuMesh` remesh/decimation + UV unwrap + `nvdiffrast` PBR baking) | On RTX 3060: cap `decimation_target` (`150k–500k`), `texture_size` (`1024–2048`), `extension_webp=True` for fast web delivery. Store raw `.vxz` / latents only if user requests re-export at different LODs. |
| **8. Web Preview** | `.glb` URL + QA metadata → Interactive 3D viewport | Next.js + `Three.js` / React Three Fiber (or `<model-viewer>`) | Supports orbit/zoom, PBR environment lighting (HDRI), wireframe/clay/base-color/roughness/metallic debug views, polycount & dimension readout, and 1-click `.glb` download. |

---

## 3. Deployment Topology (Local Dev vs. Production Hybrid)

```mermaid
flowchart TB
    subgraph Client ["Browser (User)"]
        UI["Next.js Web App + Three.js PBR Viewer"]
    end

    subgraph ControlPlane ["Windows 11 Host Control Plane"]
        API["FastAPI Backend (REST + SSE/WebSocket Status)"]
        DB["PostgreSQL (Jobs, Assets, QA Metrics)"]
        Store["Local Artifact Store (G:\vishal k\data) / S3"]
        Queue["Redis / Task Queue"]
    end

    subgraph GPUPlane ["Compute Plane (Native Windows Worker Local OR Cloud GPU)"]
        Worker["PyTorch 2.6 + CUDA 12.4 Worker (TRELLIS.2)"]
    end

    UI <-->|"HTTP Upload / SSE Progress / GLB Stream"| API
    API <--> DB
    API <--> Store
    API --> Queue
    Queue --> Worker
    Worker <--> Store
    Worker -->|"Job Status & QA Metrics"| DB
```

### Runtime Separation Rationale
- **Control Plane (Native Windows 11):** FastAPI + PostgreSQL (PostgreSQL already exists on host) + Next.js (`node v22.12.0` already installed on host). Light CPU/IO footprint, zero CUDA dependency.
- **GPU Worker Plane:**
  - **Local Development / Staging:** Runs natively on **Windows 11** from `G:\vishal k\tools\miniforge3\envs\trellis2` (protecting `C:`'s 28.7 GB free space), using `TRELLIS.2` (`low_vram=True`, `512` / capped `1024_cascade`, `ATTN_BACKEND=xformers` or `flash_attn`, `triton-windows`), single-job concurrency lock (`max_concurrent_jobs = 1` to prevent 12 GB VRAM contention).
  - **Production / High-Res (`1024`–`1536_cascade`):** Identical worker Docker image deployed on remote NVIDIA L40S (48 GB) or A100/H100 (40–80 GB) with `low_vram=False` for ~3s–17s inference.
