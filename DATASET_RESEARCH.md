# Transform2Shape AI — Dataset Discovery & Evaluation Report

**Audit Date:** 2026-12-10  
**Target Storage Budget:** ~250 GB (on local `G:\` volume: `327.60 GB` free post-test-batch out of `500.00 GB`)  
**Target Architecture:** Microsoft TRELLIS.2 (`4B` flow-matching transformers + O-Voxel SC-VAE; native `.glb` / `.gltf` / `.obj` + Blender PBR dump + conditional RGBA Cycles multi-view renders)  
**Primary Domain Goal:** General-purpose commercial product & multi-category Image-to-3D generation with accurate geometry, detailed surface textures, and Physically Based Rendering (PBR: base color, metallic, roughness, normal/alpha).

---

## 1. Executive Summary

We directly probed **15 candidate 3D datasets and curation indexes** across Hugging Face Hub APIs, AWS S3 (`amazon-berkeley-objects` and `smithsonian-open-access`), Gazebo Fuel API, and Poly Haven API, and checked compatibility against TRELLIS.2's own data pipeline (`G:\t2s_env\vendor\TRELLIS.2\data_toolkit` and `trellis2\datasets\components.py`).

### Key Engineering Findings

1. **Metadata / Point-Cloud / Weight Traps Eliminated:**
   - **`JeffreyXiang/TRELLIS-500K` (`0.471 GiB` / `506 MB`)**: Contains **6 CSV metadata files only** (no `.glb` or texture binaries). Extremely valuable as an **aesthetic-score curation index** (e.g., `ABO.csv` lists `4,485` curated rows), not as raw 3D geometry.
   - **`allenai/objaverse-xl` (`1.278 GiB` / `1.372 GB`)**: Contains **6 Parquet URL/alignment index tables only** referencing external GitHub, Thingiverse, Sketchfab, and Smithsonian links — zero hosted 3D meshes inside the Hugging Face repo.
   - **`tiange/Cap3D` (`5,878.273 GiB` / `6,311.75 GB`)**: Hosts **compressed point clouds (`PointCloud_zips`), PNG renders, and CSV/PKL captions** — **does NOT contain 3D triangle meshes, UV maps, or PBR materials** required by TRELLIS.2 `dump_pbr.py` and `voxelize_pbr.py`.
   - **`Implicit-Zoo/Omniobject3D-fine` (`101.464 GiB`)**: Contains `.ckpt` model weights (22 MiB each), **not 3D meshes**. Official `OpenXDLab/OmniObject3D-New` returns `404` on Hugging Face (hosted via OpenXLab CLI with AK/SK login, ~1.2 TB).

2. **Empirical Format & Decoder Pitfalls Discovered via Test Batch Verification:**
   - **GSO `codepawl/scanned-objects-glb` (`1.916 GiB`) FAILED bare `trimesh` loading** (`list index out of range`) because its GLBs require **`EXT_meshopt_compression`**, **`EXT_texture_webp`**, and **`KHR_mesh_quantization`**. By contrast, **Official Gazebo Fuel ZIPs** (uncompressed `model.obj` + `4096×4096` `texture.png` + `model.mtl` + 5 rendered JPGs) and **`hugging-3d/google-scanned-objects` (`20.409 GiB`)** load cleanly.
   - **Smithsonian Open Access 3D `-nondraco.glb` naming quirk**: Despite the `-nondraco.glb` suffix on `USNM153798_cranium_-400-150k-2048-medium-nondraco.glb`, its glTF JSON still declares `extensionsRequired: ["KHR_draco_mesh_compression"]`, yielding `[0,0,0]` placeholder bounds without `DracoPy`. Its sibling **uncompressed `.gltf` + `.bin`** (`extensionsRequired: None`) loads cleanly (`119,694` verts, `150,000` faces). Also, paleontology/cast scans may include normal/AO maps without diffuse albedo textures, requiring per-object texture checks.
   - **Objaverse uncentered world coordinates**: Test sample `0000ecca9a234cae994be239f6fec552.glb` (`SM Yamaha MSP3`) sits at `y ∈ [-22.499, -22.274]`, confirming TRELLIS.2's bounding-box centering and scaling (`[-0.5, 0.5]`) in `voxelize_pbr.py` is mandatory.
   - **Single-stream vs Multi-Range Throughput Gap**: Downloading ABO S3 on this lab network over single-stream `curl.exe` stalled at **21.5 KiB/s** (~25s timeout on 13.88 MiB), whereas **8-way parallel HTTP Byte-Range (`HTTP 206`)** boosted ABO S3 throughput to **240.2 KiB/s (11.2× faster)**, HF CDN to **870–2,122 KiB/s**, and Poly Haven CDN to **992–2,086 KiB/s**. Large-scale downloads must use parallel byte-range workers (e.g., `aria2c` or Python thread-pool range fetcher) or institutional wired fiber.

3. **TRELLIS.2 `data_toolkit\datasets\` Gap:**
   - Upstream `TRELLIS.2` does **not** bundle dataset-specific download scripts inside `data_toolkit\datasets\` (the folder is absent in both `G:\t2s_env\vendor\TRELLIS.2` and untouched `G:\Vishal.k\TRELLIS.2-main`), while `download.py` and `build_metadata.py` document the expected `metadata.csv` schema (`sha256`, `file_identifier`, `aesthetic_score`, `captions`).

---

## 2. Candidate-by-Candidate Deep Evaluation

### Tier 1 — Primary Commercial-Safe Core Candidates (Recommended for ~250 GB Mix)

#### 1. Amazon Berkeley Objects (ABO)
- **Source:** Official AWS Open Data S3 (`https://amazon-berkeley-objects.s3.amazonaws.com/`)
- **Exact Verified Assets & Sizes (HTTP `200 OK`):**
  - `archives/abo-3dmodels.tar`: **`165,636,444,160` bytes (`154.26 GiB` / `165.64 GB`)** — contains **7,953** `.glb` 3D product models (`3dmodels/metadata/3dmodels.csv.gz` has `7,954` lines including header; `340,528` bytes). Also individually accessible via HTTP `200 OK` at `3dmodels/original/<path>`.
  - `archives/abo-listings.tar`: **`87,480,320` bytes (`83.43 MiB`)** — real Amazon product metadata linking `3dmodel_id` -> product title/category/image IDs.
  - `archives/abo-images-small.tar`: **`3,253,381,120` bytes (`3.03 GiB`)** — `256px` catalog images (vs optional `abo-images-original.tar` at `118,271,436,800` bytes / `110.15 GiB`, unnecessary for 250 GB stage since TRELLIS.2 renders unit-normalized `518px` RGBA conditioning images via `render_cond.py`).
- **Formats & PBR Materials:** Standard **glTF 2.0 `.glb`** with embedded **2K–4K PBR textures** (`baseColorTexture`, `metallicRoughnessTexture`, `normalTexture`). Test sample `B075HR7LHQ.glb` verified `extensionsRequired: None`, `3,721` verts, `6,880` faces, `UV=True`, `2048×2048` Albedo + MetallicRoughness + Normal maps.
- **Renderability / Paired Images:** Real e-commerce studio photos (`abo-images-small.tar`) AND clean `.glb` meshes directly renderable via TRELLIS.2 `render_cond.py` across arbitrary camera angles/HDRIs.
- **License:** **CC BY 4.0** (updated in 2023 from older `CC BY-NC 4.0` announcements; commercial use allowed with attribution).
- **Verdict:** **Rank #1 Backbone.** Directly satisfies realistic e-commerce product geometry + true PBR channels + TRELLIS.2 compatibility (`ABO.csv` in `TRELLIS-500K` scores `4,485` curated subset items).

#### 2. Google Scanned Objects (GSO)
- **Sources Verified:**
  - **Official Gazebo Fuel (`GoogleResearch`)**: `1,033` models listed via REST API (`https://fuel.gazebosim.org/1.0/GoogleResearch/models`), reported filesize sum **`8.099 GiB` (`8.696 GB`)**. Each model downloads cleanly as `<name>.zip` containing uncompressed `meshes/model.obj`, `meshes/model.mtl`, `4096×4096` `materials/textures/texture.png`, `model.sdf`, `metadata.pbtxt`, and 5 RGB thumbnails (`0..4.jpg`).
  - **`hugging-3d/google-scanned-objects`** (HF WebDataset): `43` `.tar` shards totaling **`20.409 GiB` (`21.914 GB`)**, `1,030` objects, un-gated, includes both raw scan files AND `trimesh`-normalized `.glb` + 5 thumbnails + structured metadata ready for TRELLIS-2 fine-tuning.
  - **`codepawl/scanned-objects-glb`** (HF): `1.916 GiB`, `6,198` files (`lods/`, `objects/`, `objects_ktx2/`, `engine/`). **Rejected due to `EXT_meshopt_compression` + `EXT_texture_webp` decoding failure in bare `trimesh`.**
  - **`Roldbach/google_scanned_objects`** (HF): `4.376 GiB` (`google_scanned_objects.zip`, `license=None`). Unofficial mirror; prefer official Gazebo Fuel or `hugging-3d`.
- **PBR & Texture Analysis:** Exceptional real photogrammetry watertight geometry & crisp **4K diffuse textures** (`(4096, 4096) RGB` verified on `Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White`), **but NO metallic/roughness PBR maps** (`SimpleMaterial`). Must supervise geometry + `baseColor` + Cycles studio renders, or assign category roughness priors when training full SV-PBR.
- **License:** **CC BY 4.0** (Copyright Google LLC).
- **Verdict:** **Rank #2 Real-Scan Consumer Benchmark & Geometry Anchor.** Essential for boxed goods, ceramics, footwear, bottles, small electronics, and printed labels.

#### 3. Poly Haven 3D Models
- **Source:** Official REST API (`https://api.polyhaven.com/assets?t=models` & `/files/{slug}`), un-gated HTTPS CDN (`dl.polyhaven.org`) with published MD5 checksums.
- **Exact Verified Assets & Sizes:** **522 models** (top categories: `props` 176, `nature` 110, `industrial` 98, `furniture` 85, `decorative` 76, `tools` 70, `containers` 68). Sampled `n=15` exact API totals extrapolate to **`~0.49 GiB` (1K)**, **`~1.20 GiB` (2K)**, **`~3.68 GiB` (4K)** for **all 522 glTF 2.0 + PBR textures**.
- **Formats & PBR Materials:** Uncompressed `.gltf` + `.bin` + explicit PBR texture maps (`Diffuse`, `nor_gl`/`nor_dx`, `arm` packed AO/Roughness/Metallic, plus separate `Rough`/`Metal`, `.blend`, `.fbx`, `.usd`). Test sample `ArmChair_01_2k.gltf` verified clean geometry (`3,758` verts, `5,626` faces) and full `2048×2048` PBR maps.
- **License:** **CC0 1.0 Universal (Public Domain)** — zero restrictions.
- **Verdict:** **Rank #1 PBR Gold Standard per GB.** Download **100% of all 522 models at 4K (~3.7 GiB)** or 2K (~1.2 GiB).

#### 4. TexVerse / TexVerse-1K (Curated Commercial PBR Subset)
- **Source:** Hugging Face `YiboZhang2001/TexVerse` (`1,326.904 GiB` in first 100k tree slice; 2K/4K/8K variants) and `YiboZhang2001/TexVerse-1K` (`1,188.808 GiB` in first 100k slice; ~10.9 TB full).
- **Exact Verified Scale & Metadata:** `858,669` unique Sketchfab models (`1,659,097` instances), including **`158,518` verified PBR assets** listed in `TexVerse_pbr_id_list.txt` (`5,231,094` bytes, downloaded & SHA256-verified). Also provides `metadata.json` (`837.4 MB`) & `caption.json` (`473.5 MB`) for filtering.
- **Test Batch Verification:** `000d8f2e77714be8a75c5b9ad0b965e0_1024.glb` (`1.86 MB`) loaded cleanly centered `[-1, 1]` with `4,001` verts, `3,844` faces, and **all 4 embedded `1024×1024` PBR maps** (`baseColor`, `metallicRoughness`, `normal`, `occlusion`).
- **License Caution (CRITICAL):** Wrapper is `ODC-By`, **individual models retain Sketchfab CC licenses**: `699,075` CC BY, `6,139` CC0, `14,624` CC BY-SA, `7,008` CC BY-ND, plus **`131,823` Non-Commercial (`CC BY-NC`, `CC BY-NC-SA`, `CC BY-NC-ND`)**. Large-scale download MUST download `metadata.json` (`837 MB`) first and filter strictly to `CC BY` / `CC0` + `TexVerse_pbr_id_list.txt`.
- **Verdict:** **Rank #3 Diversity & PBR Multiplier.** Budget **`~25 GiB`** (~2,500–4,000 commercial-safe `<= 20 MiB` PBR `.glb` assets from `TexVerse-1K`).

#### 5. Objaverse 1.0 (Curated Commercial-Safe Generalization Subset)
- **Source:** Hugging Face `allenai/objaverse` (`object-paths.json.gz` `19.8 MB` indexes **`798,759` `.glb` objects**; full dataset ~8.5–8.9 TB; first 100k API tree = `1,047.741 GiB`).
- **Test Batch Verification:** `0000ecca9a234cae994be239f6fec552.glb` (`SM Yamaha MSP3`, `CC BY`, `7,013` verts, `10,402` faces, `9` geoms, `13` textures) loaded cleanly in `trimesh`, though uncentered (`y ≈ -22.4`), confirming normalization + `faceCount`/texture-size filtering necessity.
- **License Breakdown (Official Card):** Dataset `ODC-By v1.0`; individual assets: **`~721K CC-BY 4.0`**, **`~3.5K CC0 1.0`**, `~16K CC-BY-SA`, **`~77K NC-restricted` (`~25K CC-BY-NC`, `~52K CC-BY-NC-SA`)**.
- **Verdict:** **Rank #4 Breadth Booster.** Budget **`~15 GiB`** (~1,500–2,500 LVIS-category-balanced `CC-BY 4.0`/`CC0` `.glb` assets `<= 25 MiB` each, cross-deduplicated against TexVerse by UID & `TRELLIS-500K` aesthetic score).

#### 6. Smithsonian Open Access 3D (Selective Uncompressed glTF Subset)
- **Source:** AWS Open Data `s3://smithsonian-open-access/3d/` (`https://smithsonian-open-access.s3.us-west-2.amazonaws.com/`).
- **Exact Verified Count & Size:** **`2,360` object UUID folders** (`list-type=2&delimiter=/` pagination). Full raw S3 bucket under `3d/` extrapolates from first 1,000 keys (`4.13 GiB` / `25` objects = `165.38 MiB/obj`) to **`~381.16 GiB`** due to archival `.zip` (`45.7%` of bytes) and dense `.ply` scans (`23.7%`).
- **Smart Acquisition Finding:** Pulling **only** the uncompressed `*-2048-medium.gltf` + `.bin` + textures (skipping `.zip`/`.ply` AND avoiding mislabeled Draco `-nondraco.glb` files unless Blender decodes Draco) shrinks footprint to ~6–8 MiB/object (**~10 GiB** curated textured subset). Must filter via S3 manifest for diffuse/albedo map presence (fossil casts like `USNM153798` only carry normal + AO textures).
- **License:** **CC0 1.0 Universal (Public Domain)** — zero restrictions.
- **Verdict:** **Rank #5 Organic/Geometric Complex-Shape Booster (`~10 GiB` selective budget).**

---

### Tier 2 — Conditional / Future-Phase Candidates

#### 7. OmniObject3D
- **Source & Status:** Official `omniobject3d/OmniObject3D-New` hosted via OpenDataLab / OpenXLab (`~6,000` real-scanned objects across `190` categories, **~1.2 TB compressed**, **CC BY 4.0**). Hugging Face `OpenXDLab/OmniObject3D-New` returns `404`; `Implicit-Zoo/Omniobject3D-fine` (`101.464 GiB`) holds `.ckpt` checkpoints only; `AlbertS666/OmniObject3D` (`16.892 GiB`, `license=None`) is an unverified third-party processed pack.
- **Materials:** High-res real textured scans + diffuse textures, **no PBR metallic/roughness**.
- **Verdict:** Strong **CC BY 4.0** candidate (~190 LVIS/ImageNet object classes), deferred behind Tier 1 because official access requires OpenXLab AK/SK login/CLI and the full archive (`1.2 TB`) far exceeds `250 GB` (only worthwhile later if category-selective OpenXLab mesh downloads fit remaining space).

---

### Tier 3 — Evaluated & Excluded (License, Format, or Storage Mismatch)

| Dataset | Verified Size / Count | Blocker for Commercial Transform2Shape 250 GB Budget |
| :--- | :--- | :--- |
| **HSSD-200 (`hssd/hssd-models`)** | `35.810 GiB` (`14,267` `.glb`, `gated=auto`) | **Non-Commercial (`CC BY-NC 4.0`)** — usable only for non-commercial academic evaluation, not commercial model training. |
| **3D-FUTURE / 3D-FRONT (`huanngzh/3D-Front`)** | `9,992` furniture meshes (`1,569.379 GiB` HF scene bundle) | **Non-Commercial (`CC BY-NC 4.0` / Alibaba Academic ToU)** + Tianchi downtime + furniture-only already covered commercially by ABO + Poly Haven. |
| **ShapeNetCore.v2 (`ShapeNet/ShapeNetCore`)** | `22.324 GiB` (`55` synset `.zip`s, `gated=manual`) | **Strictly Non-Commercial Academic Terms of Use** + manual approval + older CAD `.obj`/`.mtl` lacking modern PBR/high-res textures. |
| **Meta Digital Twin Catalog (DTC)** | `2,000` `.glb` PBR twins + `~260–420 GB` Aria/DSLR | **Custom Non-Commercial Research License** + portal approval + heavy video/EXR sequence footprint. |
| **Toys4k** | `~4,000` `.blend` (`~4.1 GB` official); HF mirrors `16.06–188.48 GiB` | Official Rehg Lab terms restrict redistribution/academic use (`Yang2001/toys4k_meshes` exports `.ply` without PBR while marking MIT); `.ply` / raw `.blend` less clean than ABO/GSO/Poly Haven. |
| **Objaverse-XL (`allenai/objaverse-xl`)** | `1.278 GiB` metadata Parquets (`10M+` external links) | **Metadata URL index only**; crawling heterogeneous GitHub/Thingiverse repos risks broken links, untextured CAD `.stl`/`.blend`, and mixed software licenses. |
| **Cap3D (`tiange/Cap3D`)** | `5,878.273 GiB` (`303` files: PCs, PNGs, captions) | **NOT 3D meshes** (contains point-cloud `.zip`s + multi-view PNGs + captions only). Unusable as TRELLIS.2 geometry/PBR ground truth. |

---

## 3. Multi-View Renderability Assessment

| Source | Native Paired Product Photos? | Clean Multi-View Rendering via TRELLIS.2 `render_cond.py`? | Action for Transform2Shape Training |
| :--- | :--- | :--- | :--- |
| **ABO** | **Yes** (`abo-images-small.tar` `3.03 GiB` / `abo-images-original.tar` `110.15 GiB`) | **Yes** — `.glb` meshes have clean materials & UV textures | Use **`render_cond.py`** (`518px` RGBA foreground renders) for standard TRELLIS.2 training + keep **`abo-images-small.tar`** (`256px`) for real-photo domain adaptation & eval. |
| **GSO** | **5 thumbnails (`0..4.jpg`)** per official ZIP | **Yes** — watertight `.obj` + `texture.png` | Render canonical/randomized viewpoints with `render_cond.py` (`obj` importer). |
| **Poly Haven** | Previews only | **Yes** — `.gltf` + full PBR shader nodes | Render PBR HDRI studio views directly with `render_cond.py`. |
| **Smithsonian 3D** | `scene-image-*.jpg` preview only | **Yes** — uncompressed `.gltf`+`.bin` | Filter to diffuse-textured artifacts, normalize scale, render RGBA views. |
| **Objaverse / TexVerse** | API thumbnails only | **Yes** — `.glb` embedded textures | Filter by bounding box, aesthetic score (`>= 5.0`), license, and mesh validity -> render RGBA views. |

*Platform note:* `data_toolkit\dump_pbr.py` and `render_cond.py` in upstream TRELLIS.2 invoke Linux `apt-get` Blender installation; on Windows 11, point those scripts to a native Windows Blender 4.x installation (or run preprocessing on a cloud Linux A100/H100 node where actual `train.py` runs, since the local RTX 3060 `12 GB` VRAM cannot execute full 4B training).

---

## 4. Recommended ~235 GiB Commercial-Safe Acquisition Mix

Targeting **`~235 GiB` (`~252 GB` decimal)** inside `G:\t2s_datasets\` preserves **`~92 GiB`** free headroom on `G:` (`327.60 GB` free) alongside staging/metadata/caches (with temporary streaming extraction or `E:\` staging of large `.tar` archives so we never exhaust `G:`):

| Priority | Dataset Source | Planned Subset | Target Storage | Estimated Objects | Primary Value Added |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **1** | **ABO** | Full `abo-3dmodels` `.glb` + `abo-listings` + `abo-images-small` | **157.4 GiB** | **7,953** | Commercial product silhouettes + 2K–4K PBR + real catalog photos |
| **2** | **Google Scanned Objects** | Full `hugging-3d/google-scanned-objects` (43 shards) OR Official Gazebo Fuel ZIPs (~8.1 GiB) | **20.4 GiB** *(or 8.1 GiB)* | **1,030–1,033** | Real-scanned household geometry, packaging, text/logos, shoes, bottles |
| **3** | **Poly Haven 3D** | 100% of API catalog @ **4K glTF + PBR** | **3.7 GiB** | **522** | Studio-verified full PBR (`baseColor`, `Rough`, `Metal`, `Normal`, `AO`) |
| **4** | **TexVerse-1K (Curated)** | `CC-BY` / `CC0` + `TexVerse_pbr_id_list.txt` + `<= 25 MiB` `.glb` | **25.0 GiB** | **~2,000–3,500** | High-res PBR diversity across props, electronics, vehicles, garments |
| **5** | **Objaverse 1.0 (Curated)** | `CC-BY 4.0` / `CC0` LVIS-balanced (`TRELLIS-500K` high aesthetic, `<= 25 MiB`, deduped) | **15.0 GiB** | **~1,500–2,500** | Broad open-category shape & material generalization |
| **6** | **Smithsonian Open Access 3D** | Diffuse-textured uncompressed `.gltf` + `.bin` (`CC0`) | **10.0 GiB** | **~800–1,200** | Organic/curved geometry & museum photogrammetry diversity |
| **7** | **Curation Indexes & Metadata** | `TRELLIS-500K` CSVs + `TexVerse/metadata.json` + `objaverse` LVIS/metadata shards | **1.5 GiB** | Index only | Filtering by commercial license, aesthetic score, categories, SHA256 |
| **TOTAL** | — | **Commercial-Safe General Product & Multi-Category Core** | **~233.0 GiB** | **~13,800–16,700+** | Balanced real scans + 4K PBR products + open-domain assets |
