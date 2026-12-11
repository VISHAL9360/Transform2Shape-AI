# Transform2Shape AI — Dataset Licenses, Attribution & Compliance Matrix

**Audit Date:** 2026-12-10  
**Scope:** Legal/licensing verification for all evaluated datasets and the acquired test batch. Notice this document records technical license verification observed from official dataset cards, API responses, and S3 registries (not formal legal counsel; consult legal review prior to commercial product launch).

---

## 1. Compliance Policy for Transform2Shape AI

Because Transform2Shape AI aims to operate as a **production web platform for real users generating exportable 3D product assets**, the ~250 GB Phase-2 dataset acquisition enforces **two strict licensing tiers**:
1. **Commercial-Permissive Production Tier (`CC0 1.0`, `CC BY 4.0`, `MIT`):** Included in primary training mix (strictly honoring attribution & provenance logs where `CC BY` applies).
2. **Non-Commercial / Redistribution-Restricted Tier (`CC BY-NC`, `CC BY-NC-SA`, `CC BY-NC-ND`, `ShapeNet ToU`, `Alibaba 3D-FUTURE`, `Meta DTC`, `Toys4k No-Redistribution`):** **Excluded from production model training**, isolated only for offline academic benchmarking if separately approved.

---

## 2. Verified Dataset License Register

| Dataset | Wrapper / Collection License | Per-Asset License Breakdown | Commercial Use Allowed? | Attribution / ShareAlike / Gating Requirements | Acquisition Decision |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **Amazon Berkeley Objects (ABO)** | CC BY 4.0 | All 7,953 `.glb` models, listings & catalog images updated to **CC BY 4.0** (updated 2023; supersedes legacy 2021 `CC BY-NC 4.0` citations) | **Yes** | Attribute ABO authors / AWS Open Data Registry (Collins et al., CVPR 2022 / Amazon Science). Keep `abo_3dmodels.csv.gz` & listings provenance. | **APPROVE (Core)** |
| **Poly Haven 3D Models** | **CC0 1.0 Universal** | 100% of 522 models and PBR textures dedicated to **Public Domain (CC0)** | **Yes** | No legal attribution mandatory under CC0; optional credit to Poly Haven (`polyhaven.com`) recommended for good stewardship. | **APPROVE (All 522 @ 4K)** |
| **Google Scanned Objects (GSO)** | **CC BY 4.0** | All 1,033 official Gazebo Fuel models (`GoogleResearch`) copyright **2020 Google LLC**, **CC BY 4.0** | **Yes** | Cite Google Research ("Google Scanned Objects", Downs et al., ICRA 2022) and preserve CC BY 4.0 notice. Avoid `Roldbach` mirror (`license=None`). | **APPROVE (Full GSO)** |
| **Smithsonian Open Access 3D** | **CC0 1.0 Universal** | All 2,360 digitized museum objects under `s3://smithsonian-open-access/3d/` carry **CC0 1.0** | **Yes** | No mandatory restriction; preserve Smithsonian DPO UUID (`3d/<uuid>/`) & specimen provenance in manifest. | **APPROVE (Filtered glTF+bin)** |
| **Objaverse 1.0 (`allenai/objaverse`)** | **ODC-By v1.0** (dataset compilation) | Verified on README: `~721K CC-BY 4.0`, `~3.5K CC0 1.0`, `~16K CC-BY-SA 4.0`, **`~25K CC-BY-NC 4.0`, `~52K CC-BY-NC-SA 4.0`** | **Partial (Filtered)** | **MANDATORY FILTER:** Only download UIDs where `metadata[uid]["license"]` is `"by"` (`CC-BY 4.0`) or `"cc0"` (`CC0`). **Drop all NC and SA assets** (avoiding ShareAlike viral ambiguity on trained weights unless cleared). Maintain Sketchfab creator attribution table from `metadata/*.json.gz`. | **APPROVE ONLY `by` / `cc0` FILTERED** |
| **TexVerse / TexVerse-1K (`YiboZhang2001`)** | **ODC-By v1.0** | Verified on README: `699,075 CC BY`, `6,139 CC0`, `14,624 CC BY-SA`, `7,008 CC BY-ND`, **`88,710 CC BY-NC-SA`, `31,514 CC BY-NC`, `11,599 CC BY-NC-ND`** | **Partial (Filtered)** | **MANDATORY FILTER:** Download `metadata.json` (`837.4 MB`) first; select ONLY `CC BY` / `CC0` entries intersecting `TexVerse_pbr_id_list.txt` (`158,518` IDs). Exclude all `NC`, `SA`, and `ND` assets; cite TexVerse (`arXiv:2508.10868`) & store Sketchfab creator attribution. | **APPROVE ONLY `CC-BY` / `CC0` PBR FILTERED** |
| **TRELLIS-500K (`JeffreyXiang`)** | **MIT License** | Metadata CSVs only (`506 MB`); underlying referenced assets keep source dataset licenses | **Index: Yes** | Cite TRELLIS paper; enforce underlying source dataset license for any asset referenced by `file_identifier`. | **APPROVE AS FILTER INDEX** |
| **OmniObject3D (Official OpenXLab)** | **CC BY 4.0** | ~6,000 real-scanned objects under **CC BY 4.0** | **Yes** | Cite OmniObject3D (Wu et al., CVPR 2023). Reject unofficial `AlbertS666/OmniObject3D` (`license=None`) and `Implicit-Zoo` (`cc-by-nc-sa-4.0`, checkpoints only). | **DEFER (1.2 TB + Login)** |
| **HSSD-200 (`hssd/hssd-models`)** | **CC BY-NC 4.0** | Gated HF repo (`gated=auto`) enforcing Non-Commercial license | **No** | Strictly Non-Commercial (`NC`). Cannot be used for commercial production training. | **EXCLUDE** |
| **3D-FUTURE / 3D-FRONT** | **CC BY-NC 4.0** / Alibaba ToU | Alibaba Tianchi / `huanngzh/3D-Front` gated Terms of Use | **No** | Strictly Non-Commercial academic/educational research only. | **EXCLUDE** |
| **ShapeNetCore.v2 (`ShapeNet`)** | **ShapeNet Terms of Use** | `gated=manual` on HF (`ShapeNet/ShapeNetCore`), affiliation review | **No** | Non-commercial research/educational use; strict no-redistribution clause. | **EXCLUDE** |
| **Meta Digital Twin Catalog (DTC)** | **Meta DTC License Agreement** | Custom research agreement on `projectaria.com/datasets/dtc` | **No** | Strictly Non-Commercial research only; registration required. | **EXCLUDE** |
| **Toys4k** | **Academic / No Redistribution** | Rehg Lab official ToU (`lowshot-shapebias`); community HF mirror `Yang2001/toys4k_meshes` claims `MIT` inconsistently | **No / Disputed** | Official source prohibits redistribution and limits to academic research; do not rely on third-party MIT tag without upstream consent. | **EXCLUDE** |
| **Objaverse-XL (`allenai/objaverse-xl`)** | **ODC-By v1.0** (index only) | Heterogeneous GitHub / Thingiverse / Sketchfab creator licenses | **High Risk** | Contains uncurated GitHub repos with mixed/absent licenses & GPL/NC assets; out of scope for 250 GB. | **EXCLUDE** |
| **Cap3D (`tiange/Cap3D`)** | **ODC-By v1.0** | Captions/point clouds derived from Objaverse/ShapeNet (inherits ShapeNet NC constraints on ShapeNet split) | **N/A (No meshes)** | Attribute Cap3D (`ODC-By v1.0`) if captions used; exclude ShapeNet IDs for commercial use; not usable for 3D geometry. | **EXCLUDE** |

---

## 3. Required Attribution Bundle & Test-Batch License Caveat

- **Provenance Requirement for `CC BY 4.0` Assets (`ABO`, `GSO`, `Objaverse-BY`, `TexVerse-BY`):** Maintain an immutable metadata ledger mapping every downloaded `sha256` / UID to `(dataset, creator/owner, source_url, license)` inside `G:\t2s_datasets\metadata\attribution_ledger.parquet` (or CSV) during Phase-2 acquisition so any model training run or downstream credit table can trace exact source attribution.
- **Test-Batch Specific Notice (`000d8f2e77714be8a75c5b9ad0b965e0_1024.glb`):** During small test-batch validation, `000d8f2e77714be8a75c5b9ad0b965e0` from `YiboZhang2001/TexVerse-1K` was verified to belong to `TexVerse_pbr_id_list.txt` and pass GLB/PBR mesh validation, **but its individual Sketchfab CC sub-license was not yet resolved** because doing so requires downloading the full `837.4 MB` `metadata.json`. Before promoting any TexVerse asset (including this sample) into training, `metadata.json` **must** be downloaded and verified to confirm `CC BY` or `CC0` (excluding `NC`/`ND`/`SA`).
