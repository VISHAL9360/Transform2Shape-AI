# Transform2Shape AI — Dataset Acquisition & Verification Log

**Log Owner:** Transform2Shape AI Data Engineering  
**Session Date:** 2026-12-10  
**Destination Root:** `G:\t2s_datasets\` (Test Batch + Metadata Indexes Only — Bulk Download Paused Pending Approval)

---

## 1. Chronological Audit & Verification Timeline

| Timestamp (UTC) | Action | Command / Endpoint | Outcome & Telemetry |
| :---: | :--- | :--- | :--- |
| `06:15Z` | Verify drive capacity & inspect TRELLIS.2 `data_toolkit` | `Get-CimInstance Win32_LogicalDisk`; `Get-ChildItem G:\t2s_env\vendor\TRELLIS.2\data_toolkit` | Verified `G:\` = `327.63 GB` free, `E:\` = `188.20 GB` free, `C:\` = `23.36 GB` free. Confirmed upstream `data_toolkit\datasets\` directory is absent; inspected `render_cond.py`, `dump_pbr.py`, `voxelize_pbr.py`, `components.py`. |
| `06:17Z` | Probe ABO S3 HTTP headers | `curl.exe -sI https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-*.tar` | `HTTP 200 OK`: `abo-3dmodels.tar` = `165,636,444,160 B`; `abo-listings.tar` = `87,480,320 B`; `abo-images-small.tar` = `3,253,381,120 B`; `abo-images-original.tar` = `118,271,436,800 B`; `3dmodels.csv.gz` = `340,528 B`. |
| `06:19Z` | Run `probe_datasets.py` (HF API, Poly Haven, Smithsonian, Gazebo Fuel) | Python `HfApi.dataset_info`, `api.polyhaven.com/assets?t=models`, `smithsonian-open-access` XML, `fuel.gazebosim.org` | Verified exact sizes/gating/licenses across 12 HF repos + 522 Poly Haven models + Gazebo Fuel API (`task-513`, 29s). Caught HF 100k tree truncation on Objaverse/TexVerse. |
| `06:21Z` | Run `probe_datasets_part2.py` (pagination, mirrors, CSV checks) | Python `HfApi` + S3 XML pagination + Gazebo Fuel pagination + `ABO 3dmodels.csv.gz` + `TexVerse` & `Objaverse` root indexes | Confirmed `7,953` ABO models (`7,954` CSV lines), `2,360` Smithsonian `3d/` UUID folders (`~381.16 GiB` full bucket est.), `1,033` Gazebo Fuel models (`8.099 GiB`), `158,518` TexVerse PBR IDs, `798,759` Objaverse objects (`object-paths.json.gz`), `OpenXDLab/OmniObject3D-New` `404`, `Implicit-Zoo` checkpoints only (`101.46 GiB`), `TRELLIS-500K` `0.471 GiB` CSVs (`task-525`, 63s). |
| `06:22Z` | Cancelled stalled full CSV fetch -> replaced with Range peek | Cancelled `task-540` (`ObjaverseXL_sketchfab.csv` 159 MiB); ran `probe_datasets_part3.py` (`Range: bytes=0-4095`) & purged `datasets--*` from `%USERPROFILE%\.cache\huggingface` | Kept `C:\` clean. Verified exact column schemas of all 6 `TRELLIS-500K` CSVs (`ABO.csv` = `4,485` rows), README license splits (`Objaverse`, `TexVerse`, `ShapeNet`, `HSSD`), and `HTTP 200` on individual ABO `.glb` URLs (`task-546`, 17s). |
| `06:25Z` | First test batch download attempt stalled on single-stream ABO | Cancelled `task-562`; ran 25s single-stream `curl.exe` diagnostic (`task-573`) | Measured single-stream AWS S3 throughput on `B01N2PLWIL.glb` (`13.88 MiB`) at **21.5 KiB/s** (`curl (28)` timeout after `539,213 B`). Cleared partial file. Probed compact ABO models (`B075HR7LHQ.glb`, `2,007,756 B`) & confirmed `Accept-Ranges: bytes` (`HTTP 206`) on ABO S3 and Gazebo Fuel `.zip` URLs. |
| `06:28Z` | Execute parallel Byte-Range test batch download (`download_test_batch.py`) | Parallel HTTP `206` chunked `curl.exe` (`4–8` workers) into `G:\t2s_datasets\test_batch\` | **11 files (`15,537,714 B`) succeeded in 46s (`task-586`)**: ABO `B075HR7LHQ.glb` hit `240.2 KiB/s` (**11.2× speedup**); Poly Haven up to `2,086.2 KiB/s`; Objaverse up to `2,122.3 KiB/s`; Smithsonian `550.6 KiB/s`. |
| `06:29Z` | Validate geometries, UVs, and textures (`verify_test_batch.py` + binary GLB inspection) | `trimesh.load(..., process=False)` + GLB JSON chunk header parser + PIL image inspect | **Confirmed real 3D meshes** on `ABO`, `Poly Haven`, `GSO Fuel`, `Objaverse`. **Caught two critical decoder defects**: `codepawl` GLB failed (`EXT_meshopt_compression` + `EXT_texture_webp` + `KHR_mesh_quantization`) and Smithsonian `-2048-medium-nondraco.glb` still required `KHR_draco_mesh_compression` (`[0,0,0]` placeholder bounds). |
| `06:31Z` | Fetch Smithsonian uncompressed `.gltf`+`.bin` + TexVerse-1K PBR sample | Downloaded companion `-2048-medium.gltf`+`.bin`+maps, `TexVerse_pbr_id_list.txt` (`5.23 MB`), and `000d8f2e77714be8a75c5b9ad0b965e0_1024.glb` (`1.86 MB`) (`task-597`, 49s) | Confirmed **all 6 uncompressed target asset loaders** pass `trimesh` with valid bounds, UVs, and multi-channel textures/PBR maps. Final `G:\t2s_datasets\` footprint: **31 files, 38,668,978 B (`36.88 MiB`)**. |

---

## 2. Failures, Retries & Technical Findings Recorded

1. **Failure 1 (Network Throttling Retry):** `B01N2PLWIL.glb` (`14.56 MB`) stalled under single-stream HTTPS (`21.5 KiB/s`, curl timeout at `539,213 B`). **Resolution:** Cleaned partial file, selected `B075HR7LHQ.glb` (`2.01 MB`) for fast verification, and implemented 4–8 worker HTTP `206` byte-range chunking (`240.2 KiB/s` on ABO S3, `2.1 MB/s` on HF/Poly Haven).
2. **Failure 2 (Compression Decoder Incompatibility — GSO Codepawl):** `GSO_Codepawl_GLB\...\Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White.glb` threw `list index out of range` in `trimesh` (`5.2.4`) because glTF requires `EXT_meshopt_compression`, `EXT_texture_webp`, and `KHR_mesh_quantization`. **Resolution:** Switched primary GSO source to `hugging-3d/google-scanned-objects` / Official Gazebo Fuel `.zip` (`model.obj` + `4096×4096` `texture.png` passed 100%).
3. **Failure 3 (Mislabeled Draco File — Smithsonian `-nondraco.glb`):** `USNM153798_cranium_-400-150k-2048-medium-nondraco.glb` embeds `KHR_draco_mesh_compression` despite its filename, causing zero placeholder bounds without `DracoPy`. **Resolution:** Acquired companion `*-2048-medium.gltf` + `.bin` (`extensionsRequired: None`), which decoded `119,694` vertices and `150,000` faces cleanly.
4. **Metadata Trap Avoidance:** `cache` cleanup executed on `%USERPROFILE%\.cache\huggingface\hub\datasets--*` after catching `huggingface_hub` defaulting to `C:` instead of `G:\t2s_env\cache\huggingface` when `HF_HUB_CACHE` was unset. All subsequent Python scripts enforce both `HF_HOME` and `HF_HUB_CACHE` on `G:\`.

---

## 3. Verification Summary (`verify_test_batch.py`)

| File Under `G:\t2s_datasets\test_batch\` | Vertices | Faces | Bounds `[min] -> [max]` | PBR / Texture Verification | Pass? |
| :--- | :---: | :---: | :--- | :--- | :---: |
| `abo\B075HR7LHQ.glb` | 3,721 | 6,880 | `[-0.0801, 0.0, -0.0801] -> [0.0801, 0.1555, 0.0801]` | 2K BaseColor, MetallicRoughness, Normal (`PBRMaterial`) | **PASS** |
| `polyhaven\ArmChair_01\ArmChair_01_2k.gltf` | 3,758 | 5,626 | `[-0.4242, -0.0004, -0.4173] -> [0.4242, 1.0647, 0.3485]` | 2K BaseColor, MetallicRoughness, Normal (`PBRMaterial`) | **PASS** |
| `gso_fuel\...\meshes\model.obj` | 8,576 | 16,644 | `[-0.0656, -0.05, 0.0] -> [0.0651, 0.0465, 0.1146]` | `4096×4096 RGB texture.png` + `.mtl` + 5 JPG thumbs | **PASS** |
| `gso_codepawl\...\Bead_White.glb` | — | — | `list index out of range` (`EXT_meshopt_compression`) | Blocked in bare `trimesh` without meshopt/webp decoder | **REJECTED** |
| `smithsonian\...2048_nondraco.glb` | 119,694 | 150,000 | `[0.0, 0.0, 0.0] -> [0.0, 0.0, 0.0]` (`DracoPy` missing) | Normal + AO `2048×2048` (unusable vertices without DracoPy) | **WARN/SKIP** |
| `smithsonian_uncompressed\...2048-medium.gltf` | 119,694 | 150,000 | `[-32.67, -212.81, -232.26] -> [34.89, -152.35, -123.32]` | Uncompressed geometry + `2048×2048` Normal & AO maps | **PASS** |
| `objaverse\0000ecca9a234cae994be239f6fec552.glb` | 7,013 | 10,402 | `[0.2237, -22.499, -0.0858] -> [0.3637, -22.274, 0.0769]` | 9 geoms, PBR factors + 13 PNGs (needs unit normalization) | **PASS** |
| `texverse\000d8f2e77714be8a75c5b9ad0b965e0_1024.glb` | 4,001 | 3,844 | `[-1.0, -0.6033, -0.1093] -> [1.0, 0.6033, 0.1093]` | 1K BaseColor, MetallicRoughness, Normal, Occlusion (`PBRMaterial`) | **PASS** |

---

## 4. Phase-2 Execution & Verified Stop State (2026-12-10 `10:17Z`)

Executed user-approved staged acquisition strictly onto **`G:\t2s_datasets\`** (`E:\` and `C:\` untouched; temporary `.part`/`.parts` staging files cleaned after stop):

| Source Dataset | Final Status | Verified Assets (`unified_dataset_index.csv`) | Disk Footprint (`G:\t2s_datasets\`) | Geometry Spot-Check (`verify_all_acquired.py`) |
| :--- | :--- | :---: | :---: | :---: |
| **TexVerse-1K (`CC-BY` / `CC0` PBR)** | **COMPLETE (`22.00 GiB` cap)** | **`3,691`** `.glb` | **`22.064 GiB`** (`23.691 GB`) | `30/30` PASS (`0` failed) |
| **Google Scanned Objects (`GSO`, `43/43` shards)** | **COMPLETE** | **`1,030`** `.glb` (+`.obj`/4K PNG/thumbs) | **`20.401 GiB`** (`21.906 GB`) | `30/30` PASS (`0` failed) |
| **Poly Haven 4K PBR (`CC0 1.0`)** | **COMPLETE (`521/521` glTF)** | **`521`** `.gltf` + 4K PBR maps | **`15.909 GiB`** (`17.082 GB`) | `30/30` PASS (`0` failed) |
| **Amazon Berkeley Objects (`ABO` 3D)** | **PAUSED ON USER COMMAND** | **`878`** prioritized `.glb` (`TRELLIS-500K` first) | **`19.983 GiB`** (`21.457 GB`, incl. `3.03 GiB` `_staging`) | `40/40` PASS (`0` failed) |
| **Objaverse 1.0 (`CC-BY` / `CC0` LVIS)** | **PAUSED ON USER COMMAND** | **`2,148`** `.glb` | **`6.454 GiB`** (`6.930 GB`) | `30/30` PASS (`0` failed) |
| **Smithsonian Open Access 3D (`CC0`)** | **CAPPED** | **`59`** ledgered (`60` `.gltf` dirs) | **`0.025 GiB`** (`0.027 GB`) | `30/30` PASS (`0` failed) |
| **Metadata, Curation Indexes & Ledgers** | **COMPLETE** | `241` files (incl. `unified_dataset_index.csv`) | **`1.678 GiB`** (`1.802 GB`) | `100%` valid (`dup_uids=0`, `non_commercial_violations=0`) |
| **Test Batch & Acquisition Scripts** | **COMPLETE** | `28` test + `12` scripts | **`0.027 GiB`** (`0.029 GB`) | Verified |
| **GRAND TOTAL ON `G:\t2s_datasets\`** | **STOPPED CLEANLY** | **`8,327` verified 3D assets** (`21,024` files) | **`86.541 GiB` (`92.923 GB`)** | **`190/190` sampled PASSED (`0` failures)** |

* **Verified Drive Free Space at Stop:** `G:\` = **`241.05 GiB`** free | `E:\` = **`188.20 GiB`** free | `C:\` = **`22.55 GiB`** free.
* **Unified Index Generated:** `G:\t2s_datasets\metadata\unified_dataset_index.csv` (`8,327` verified commercial-safe assets, zero UID duplicates, zero NC/ND/SA license violations).
* **Ready Next Step:** Proceed with **Pretrained `TRELLIS.2-4B` Inference Service & Quality Harness** (Phase 2 of `EXECUTION_ROADMAP.md` on local RTX 3060), or provision cloud GPU (`>= 48–80 GB VRAM`) + O-Voxel preprocessing if domain fine-tuning is later required.
