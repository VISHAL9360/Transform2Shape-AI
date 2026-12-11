# Transform2Shape AI — System Audit (`SYSTEM_AUDIT.md`)

**Audit Date:** 2026-12-10  
**Target Directory:** `G:\vishal k\`  
**Active Windows User:** `TCS`  
**Audit Scope:** Read-only inspection of host hardware, OS, storage, toolchains, existing TRELLIS.2 repositories, checkpoints, application code, and network connectivity. No packages were installed, no checkpoints or datasets were downloaded, no training was started, and no upstream TRELLIS.2 files were modified.

---

## 1. Executive Summary

The lab workstation has strong CPU/RAM resources (**Intel Core i7-12700K**, **64 GB RAM**) and an **NVIDIA GeForce RTX 3060 with 12,288 MiB (12 GB) VRAM**, along with healthy secondary disk space on `G:` (**369.36 GB free**) and `E:` (**188.20 GB free**).

However, the active Windows user environment (`TCS`) is **currently unprovisioned for ML execution**:
- **No accessible Python, Git, Conda, CUDA Toolkit (`nvcc`), MSVC C++ Build Tools, Docker Desktop, or WSL2 Linux distribution** is installed for `TCS`.
- A prior Python 3.12.6 + Git installation exists under `C:\Users\USER\...` (referenced in `PATH`), to which `TCS` receives **`Access is denied`**.
- **`C:` (OS drive) has only 28.72 GB free**, making it unsafe for Hugging Face caches, WSL2 virtual disks, CUDA toolkits, or Python environments.
- Two identical ZIP extracts of Microsoft's `TRELLIS.2-main` exist (`G:\Vishal.k\TRELLIS.2-main` and `E:\TRELLIS.2-main`), **both missing the `o-voxel/third_party/eigen` git submodule (0 files)** and containing **zero downloaded model checkpoints**.
- **No Transform2Shape AI frontend or backend codebase exists yet.**

---

## 2. Operating System, Compute & Memory

| Component | Verified Value | Inspection Source |
|---|---|---|
| **OS** | Microsoft Windows 11 Pro (`10.0.26300`, 64-bit) | `Win32_OperatingSystem` |
| **CPU** | 12th Gen Intel(R) Core(TM) i7-12700K (12 Cores / 20 Logical Processors, 3.60 GHz max) | `Win32_Processor` |
| **System RAM** | 66,843,924 KB (~63.75 GiB / 64 GB total); 56,003,120 KB (~53.41 GiB free at audit) | `Win32_OperatingSystem` |
| **Primary GPU** | NVIDIA GeForce RTX 3060 (WDDM mode) | `nvidia-smi` / `Win32_VideoController` |
| **Actual GPU VRAM** | **12,288 MiB (12 GB)** *(Note: WMI `AdapterRAM` reports 4,293,918,720 bytes due to 32-bit WMI cap; `nvidia-smi` confirms 12,288 MiB)* | `nvidia-smi` |
| **Secondary GPU** | Intel(R) UHD Graphics 770 (integrated) | `Win32_VideoController` |
| **NVIDIA Driver** | `610.88` (Windows Driver `32.0.16.1088`), CUDA UMD Version `13.3` | `nvidia-smi` / `Win32_VideoController` |
| **CUDA Toolkit (`nvcc`)** | **Not installed** (`C:\Program Files\NVIDIA GPU Computing Toolkit` does not exist; `nvcc` not found) | `Test-Path` / `nvcc --version` |

---

## 3. Storage & Directory Layout

| Drive | Volume / FS | Total Size | Free Space | Status & Engineering Notes |
|---|---|---|---|---|
| `C:` | OS DRIVE (NTFS) | 231.91 GB | **28.72 GB** | **Critical bottleneck.** Do NOT place HF cache (`~/.cache/huggingface`), WSL2 VHDX, Conda envs, or datasets on `C:`. |
| `E:` | New Volume (NTFS) | 500.00 GB | **188.20 GB** | Contains `E:\TRELLIS.2-main` (271 files), `E:\ubuntu` (VMware Ubuntu 64-bit VM files), `E:\pip_temp`. |
| `G:` | New Volume (NTFS) | 500.00 GB | **369.36 GB** | **Recommended primary workspace.** Contains `G:\Vishal.k\TRELLIS.2-main` (271 files), newly created `G:\vishal k\`, `G:\DockerDesktopWSL`, `G:\Antigravity IDE`. |

---

## 4. Software, Toolchain & Runtime Availability (`TCS` User)

| Tool / Runtime | Status | Verified Details |
|---|---|---|
| **Python** | **Not available** | `where.exe python` resolves only Windows Store AppExecutionAlias (`C:\Users\TCS\AppData\Local\Microsoft\WindowsApps\python.exe`). `PATH` points to `C:\Users\USER\AppData\Local\Programs\Python\Python312`, which fails with `Access is denied`. |
| **Conda / Mamba / uv** | **Not installed** | `conda` not found in `PATH`. |
| **Git** | **Not available** | `git` not found in `PATH`; `C:\Program Files\Git` does not exist; `C:\Users\USER\AppData\Local\Programs\Git\bin` fails with `Access is denied`. |
| **GitHub CLI (`gh`)** | Installed | `gh version 2.96.0` at `C:\Program Files\GitHub CLI\gh.exe`. |
| **Node.js / npm** | Installed | `node v22.12.0` and `npm 10.9.0` at `C:\Program Files\nodejs\` (ready for web frontend development). |
| **WSL2** | Partially installed | `wsl.exe` (`v22.12.0`, Default Version 2) is installed, **but no Linux distributions are installed** (`Windows Subsystem for Linux has no installed distributions`). |
| **MSVC / Build Tools** | **Not installed** | `C:\Program Files\Microsoft Visual Studio\2022` is empty; only VS Installer exists under `C:\Program Files (x86)\Microsoft Visual Studio\Installer` and an installer binary `G:\vs_BuildTools.exe`. `E:\jaiguru\download\w64devkit\bin\gcc.exe` exists, which is MinGW/GCC (not MSVC `cl.exe` required by PyTorch CUDA extensions on Windows). |
| **Docker Desktop** | **Not installed** | `C:\Program Files\Docker\Docker\Docker Desktop.exe` not found (`docker` not in `PATH`; leftover `G:\DockerDesktopWSL` and `C:\ProgramData\DockerDesktop` directories exist). |
| **CMake** | Referenced in `PATH` | `C:\Program Files\CMake\bin` in user `PATH`. |
| **PostgreSQL** | Installed | Present under `C:\Program Files\PostgreSQL`. |
| **VS Code / PyCharm / Antigravity** | Installed | VS Code (`AppData\Local\Programs\Microsoft VS Code`), PyCharm Community 2024.1.2, Antigravity IDE (`G:\Antigravity IDE`). |

---

## 5. Existing Code, Checkpoints & Network Check

- **TRELLIS.2 Repositories Found (2 copies):**
  1. `G:\Vishal.k\TRELLIS.2-main` — 271 files (timestamp `09-12-2026 15:18`). No `.git` directory.
  2. `E:\TRELLIS.2-main` — 271 files (timestamp `09-12-2026 15:16`). No `.git` directory.
  - **Defect observed in both copies:** `o-voxel\third_party\eigen` contains **0 files** because GitHub ZIP downloads omit git submodules.
- **Model Checkpoints / Weights:** **None found.** Searched `G:\Vishal.k\TRELLIS.2-main`, `E:\TRELLIS.2-main`, and `C:\Users\TCS\.cache` (does not exist) for `*.safetensors`, `*.pt`, `*.pth`, `*.ckpt`, `*.onnx` — zero files present.
- **Transform2Shape AI Application Code:** **None found.** No custom backend API, job queue, or web frontend exists yet.
- **Network & Download Capability:** Verified working outbound HTTPS:
  - `github.com:443` TCP connection succeeded (`TcpTestSucceeded: True`).
  - `https://huggingface.co` HEAD request returned HTTP `200`, and Hugging Face REST API queries succeeded.

---

## 6. Audit Log of Commands & Changes

| Action | Target / Command | Outcome |
|---|---|---|
| Hardware, OS, GPU, disk, tool inspection | `Get-CimInstance`, `nvidia-smi`, `nvcc`, `python`, `git`, `wsl`, `where.exe` | Completed (read-only) |
| Drive & folder inspection | `Get-ChildItem` on `G:\`, `E:\`, `C:\Users\TCS`, `C:\Program Files`, `C:\Program Files (x86)` | Completed (read-only) |
| Permission & `PATH` verification | Checked `C:\Users\USER\...`, `G:\ML\.venv\pyvenv.cfg`, `G:\modell\env\pyvenv.cfg`, `nodejs`, `gh` | Confirmed stale `USER` profile references |
| Weight & project search | Recursive search for weights and `*transform*` across `G:` and `E:` | Confirmed 0 checkpoints, 0 Transform2Shape files |
| Network & HF API inspection | `Test-NetConnection github.com`, `Invoke-WebRequest/RestMethod huggingface.co` | Confirmed connectivity & fetched checkpoint manifest |
| Deliverable workspace creation | `New-Item -ItemType Directory -Path "G:\vishal k"` | Created `G:\vishal k\` (`Test-Path` = `True`) |
| TRELLIS.2 source inspection | Read `README.md`, `setup.sh`, `LICENSE`, `.gitmodules`, `app.py`, `example.py`, `train.py`, `configs/*`, `trellis2/*`, `data_toolkit/*`, `o-voxel/*` | Completed (read-only) |
