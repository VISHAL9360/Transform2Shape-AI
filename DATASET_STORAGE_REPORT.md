# Transform2Shape AI — Storage Capacity, Archive Extraction & Preprocessing Budget Report

**Audit Date:** 2026-12-10  
**Primary Destination:** `G:\t2s_datasets\` (Windows NTFS volume)  
**Secondary Staging Buffer (Optional):** `E:\t2s_staging\`

---

## 1. Verified Local Drive Inventory (Live Telemetry)

Measured via `Get-CimInstance Win32_LogicalDisk` after completing test-batch acquisition:

| Drive | Volume Label | Total Capacity | Free Space (Verified) | Permitted Dataset Role |
| :---: | :--- | :---: | :---: | :--- |
| **`C:`** | OS DRIVE | 231.91 GB | **23.44 GB** | **PROHIBITED for datasets.** Windows OS + CUDA/Pagefile only. Keep HF cache explicitly locked to `G:\t2s_env\cache\huggingface`. |
| **`E:`** | New Volume | 500.00 GB | **188.20 GB** | **Recommended Temporary Archive Staging Buffer** (holds `abo-3dmodels.tar` `154.26 GiB` cleanly during extraction onto `G:`, then deleted after checksum verification). |
| **`G:`** | New Volume | 500.00 GB | **327.60 GB** | **Primary Dataset Storage (`G:\t2s_datasets\`)**. Currently hosts `G:\t2s_env\` (toolchain/models/TRELLIS.2) + `G:\vishal k\` + test batch (`36.88 MiB`). |

---

## 2. Critical Disk Math & Extraction Bottleneck Analysis

### Why In-Place `.tar` Extraction on `G:` Would Risk Exhaustion
- `abo-3dmodels.tar` is **`165,636,444,160` bytes (`154.26 GiB`)**.
- Downloading `abo-3dmodels.tar` onto `G:` **and** extracting it onto `G:` simultaneously consumes **`2 × 154.26 GiB = 308.52 GiB`**, leaving only **`~19 GiB` free out of `327.60 GB`** (violating healthy NTFS margin and breaking concurrent GSO/TexVerse storage).

### Safe Extraction Architectures (Both Avoid `G:` Overflow)
1. **Recommended Option A — Download `.tar` to `E:\t2s_staging\`, extract to `G:\t2s_datasets\abo\3dmodels\`, verify, then archive/clean staging:** Uses `E:` (`188.20 GB` free -> fits `154.26 GiB` with `~33.9 GiB` spare) and writes extracted `.glb` files straight onto `G:`.
2. **Option B — Streaming Tar Extraction or Selective `.glb` Pulling via `3dmodels.csv.gz` + `TRELLIS-500K/ABO.csv`:** Either stream `tarfile.open(..., mode='r|')` directly from HTTP response into `G:\t2s_datasets\abo\3dmodels\` (zero `.tar` file written on disk), or selectively fetch `4,485` high-aesthetic ABO models (`~88 GiB` instead of `154.26 GiB`) using `https://amazon-berkeley-objects.s3.amazonaws.com/3dmodels/original/<path>`.

---

## 3. Target ~233 GiB (~250 GB) Storage Allocation Plan

| Component | On-Disk Format on `G:\t2s_datasets\` | Target Footprint (GiB) | Target Footprint (GB) | Cumulative Used on `G:` | Remaining Free on `G:` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Test Batch (Already Verified)** | `test_batch\` + `metadata\` (31 files) | 0.04 GiB | 0.04 GB | 0.04 GiB | 327.56 GB |
| **ABO (`abo-3dmodels` + `listings` + `small images`)** | Extracted `.glb` + JSONL + 256px JPG | 157.40 GiB | 169.01 GB | 157.44 GiB | 170.16 GB |
| **GSO (`hugging-3d/google-scanned-objects` or Gazebo Fuel)** | Normalized `.glb` / `.obj` + 4K textures + thumbs | 20.41 GiB *(or 8.10)* | 21.91 GB | 177.85 GiB | 149.75 GB |
| **Poly Haven 3D (All 522 @ 4K glTF)** | `.gltf` + `.bin` + 4K JPG PBR maps | 3.68 GiB | 3.95 GB | 181.53 GiB | 146.07 GB |
| **TexVerse-1K Curated CC-BY/CC0 PBR** | 1K `.glb` (`<= 25 MiB` filtered) | 25.00 GiB | 26.84 GB | 206.53 GiB | 121.07 GB |
| **Objaverse 1.0 Curated CC-BY/CC0** | `.glb` (`<= 25 MiB` LVIS filtered) | 15.00 GiB | 16.11 GB | 221.53 GiB | 106.07 GB |
| **Smithsonian 3D Selective `.gltf`+`.bin`** | Uncompressed textured `.gltf`+`.bin`+maps | 10.00 GiB | 10.74 GB | 231.53 GiB | 96.07 GB |
| **Metadata / Curation Ledgers** | `TexVerse/metadata.json` + `TRELLIS-500K` + shards | 1.50 GiB | 1.61 GB | **233.03 GiB** | **~94.5 GB Free** |

---

## 4. Downstream Preprocessing Expansion Warning (`render_cond` + `pbr_dumps` + O-Voxel)

Before launching full TRELLIS.2 preprocessing (`data_toolkit`), account for derivative expansion:
- **`dump_pbr.py` (`pbr_dumps/*.pickle`):** Uncompressed Blender mesh + texture dumps are often **2×–4×** raw `.glb` size unless immediately pruned after `.vxz` O-Voxel creation.
- **`render_cond.py` (`24+ RGBA views @ 512–1024px PNG` per asset):** Adds ~**5–12 MB/asset** (`~75–180 GB` across `15,000` objects).
- **`voxelize_pbr.py` + `dual_grid.py` (`.vxz` compressed O-Voxels):** Compact (`~0.5–3 MB/asset` = `~15–45 GB` across `15,000` objects).
- **Operational Recommendation:** Never materialize raw meshes + uncompressed `pbr_dumps` + renders + latents all simultaneously for 15,000 objects on a `327 GB` drive. Process in **streaming chunks (e.g., 1,000 assets per batch -> delete transient `pbr_dumps/*.pickle` once `.vxz` passes checksum validation)**, OR transfer raw dataset shards cleanly to a cloud training bucket (S3/GCS/cloud NVMe `>= 1 TB`) before full-scale pre-encoding.

---

## 5. Network Throughput Reality Check (Measured on Lab Network)

Empirical speeds measured during test-batch acquisition:

| Endpoint | Single-Stream Measured Speed | Parallel HTTP Range Measured Speed | Estimated Wall Time for Full Target |
| :--- | :---: | :---: | :--- |
| **ABO AWS S3 (`us-east-1`)** | `21.5 KiB/s` *(stalled/slow)* | **`240.2 KiB/s`** (`x8` range) | `~157.4 GiB` @ `240 KiB/s` = **`~8.0 days`** (continuous single-host) -> **Run segmented parallel downloader (`aria2c`/multi-connection) or upgrade to wired Ethernet/institutional link before starting `154 GiB` archive** |
| **Gazebo Fuel API** | `~70–132 KiB/s` | `132.2 KiB/s` (`x6` range) | Prefer HF `hugging-3d` shards (faster HF CDN) |
| **Smithsonian AWS S3 (`us-west-2`)** | — | **`550.6 KiB/s`** (`x6` range) | `10 GiB` ≈ `~5.3 hours` |
| **Hugging Face CDN** | `71.5 KiB/s` (small file) | **`870.8–2,122.3 KiB/s`** (`x6` range) | `62 GiB` (`GSO+TexVerse+Objaverse`) @ `~1.5 MiB/s` ≈ `~11.8 hours` |
| **Poly Haven CDN** | `471–992 KiB/s` | **`1,963–2,086 KiB/s`** (`x4` range) | `3.7 GiB` @ `~1.8 MiB/s` ≈ **`~35 minutes`** |

---

## 6. Actual Final Stopped Storage Snapshot (`2026-12-10 10:17Z`)

| Drive / Folder | Measured Usage / Free Space | Verified Assets / Notes |
| :--- | :---: | :--- |
| **`G:\` Free Space** | **`241.05 GiB` free** | Out of `500.00 GiB` total |
| **`E:\` Free Space** | **`188.20 GiB` free** | Untouched (zero dataset files on `E:`) |
| **`C:\` Free Space** | **`22.55 GiB` free** | OS drive untouched by datasets |
| `G:\t2s_datasets\texverse_1k\` | `22.064 GiB` (`23.691 GB`) | `3,691` verified PBR `.glb` |
| `G:\t2s_datasets\gso\` | `20.401 GiB` (`21.906 GB`) | `1,030` `.glb` + `.obj` + 4K textures (`10,300` files) |
| `G:\t2s_datasets\abo\` | `19.983 GiB` (`21.457 GB`) | `878` `.glb` (`16.814 GiB` models + `3.030 GiB` staged `abo-images-small`) |
| `G:\t2s_datasets\polyhaven_4k\` | `15.909 GiB` (`17.082 GB`) | `521` 4K PBR `.gltf` (`3,485` files) |
| `G:\t2s_datasets\objaverse_1\` | `6.454 GiB` (`6.930 GB`) | `2,148` LVIS-balanced `.glb` |
| `G:\t2s_datasets\metadata\` | `1.678 GiB` (`1.802 GB`) | `241` indexes + `unified_dataset_index.csv` (`8,327` assets) |
| `G:\t2s_datasets\smithsonian_3d\` + `test_batch\` | `0.052 GiB` (`0.056 GB`) | `59` Smithsonian `.gltf` + `28` test files |
| **`G:\t2s_datasets\` Total** | **`86.541 GiB` (`92.923 GB`)** | **`21,024` files; `8,327` indexed assets; `0` NC/dup errors** |
