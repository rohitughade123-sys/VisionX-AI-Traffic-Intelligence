# VisionX — AI Traffic Intelligence, Multi-Object Tracking & ANPR

> End-to-end computer-vision web application for traffic analytics, multi-object vehicle & pedestrian tracking, and multi-frame Automatic Number Plate Recognition (ANPR).

## Live Demo

**[Launch VisionX Live Demo — https://visionx-portfolio.onrender.com](https://visionx-portfolio.onrender.com)**

![VisionX Number Plate OCR Demo](docs/screenshots/anpr_ocr.png)

---

## Project Overview

**VisionX** combines a **FastAPI + SQLite + OpenCV + YOLO11s + ByteTrack** computer-vision backend with a **React + TypeScript + Tailwind CSS + Recharts** interactive analytics dashboard. It supports both local GPU-accelerated video analysis and a lightweight precomputed **Try Demo** mode designed for zero-GPU portfolio hosting.

---

## Three Curated Demonstration Scenarios

VisionX separates its capabilities into three specialized, precomputed demonstrations — each displaying only the analytics relevant to its footage:

| Demo | Focus | Resolution & Default Speed | What It Demonstrates |
|---|---|---|---|
| **1. Jodhpur Intersection** | *Traffic Intelligence* | `1920×1080` · **0.5x** default | Busy 4-way urban roundabout detection, ByteTrack IDs, spatial density heatmaps, per-second flow timelines, and jitter-free counting line (`plates_enabled: false`). |
| **2. Hyderabad Highway** | *Vehicle Tracking* | `3840×2160` · **1x** default | Multi-lane bi-directional highway vehicle detection, ByteTrack stability across cars/buses/trucks, movement trails, and confidence-voted classification (`plates_enabled: false`). |
| **3. Number Plate OCR** | *Automatic Number Plate Recognition* | `3840×2160` @ 60 fps · **1x** default | Dedicated license plate localization, live plate bounding-box overlays, vehicle-to-plate association, multi-frame OCR consensus, and visual crop verification (`plates_enabled: true`). |

> **Important Note on Regional Validation:** The **Number Plate OCR** demonstration uses **Turkish registration plates** (`Pexels 34762064`, Ankara `06` / Sivas `58` / Hatay `31` series, including single-line and two-line motorcycle plates). Regional format templates for Indian Standard, Indian BH-Series, UK, EU, North America, and Oceania are implemented and unit-tested in `backend/plates/regions.yaml`, **but Indian ANPR has not yet been validated on close-range Indian footage** — Jodhpur and Hyderabad are wide-angle/overhead CCTV clips where plate OCR is intentionally disabled.

---

## Main Features

- **Object Detection & Multi-Object Tracking:**
  - **YOLO11s** (`960px` default, benchmarked at ~22.7 FPS / 589 MB RAM on RTX 3050 Laptop GPU).
  - **FPS-scaled ByteTrack** (`track_buffer = round(fps × 2.5s)`, low-threshold second-stage recovery `conf=0.12`).
  - **Confidence-weighted majority class voting** per track to eliminate car/bus/truck label flickering.
- **Multi-Frame ANPR Pipeline (`backend/plates/`):**
  - Dedicated pretrained license plate detector (`morsetechlab/yolov11-license-plate-detection`) with lower-bumper geometry filtering and foreground disambiguation to avoid neighboring vehicles and windshield banners.
  - Multi-metric crop quality scoring (plate width, Laplacian sharpness, contrast, aspect ratio, edge clipping) with temporal diversity selection.
  - Perspective deskewing, CLAHE contrast enhancement, Lanczos resizing, and two-line plate handling.
  - Primary ONNX OCR (`fast-plate-ocr` `cct-s-v2-global-model`) with optional `PaddleOCR` recognition-only fallback (with Windows oneDNN workaround `FLAGS_use_mkldnn=0`).
  - Confidence-weighted per-character multi-frame consensus with separate **Plate Detection Confidence** and **OCR Confidence**, plus honest **`UNREADABLE`** labeling whenever visual evidence is insufficient.
- **Traffic Analytics & Interactive Player:**
  - Synchronized HTML5 video player with **7 playback speeds** (`0.25x`, `0.5x`, `0.75x`, `1x`, `1.25x`, `1.5x`, `2x`), live bounding boxes, trails, plate overlays, spatial density heatmaps, and click-to-jump inspection.
  - **Hysteresis-filtered counting line** preventing duplicate counts from bounding-box jitter.
  - Browser-playable **H.264 MP4** (`libx264`, `+faststart`) annotated exports via FFmpeg.
- **Privacy & Upload Isolation:**
  - Signed `HttpOnly` session cookies (`visionx_sid`) isolate personal local uploads from curated demos.
  - Per-upload **Delete** control permanently removes the source video, annotated output, crops, plate images, and SQLite records.
  - Automatic startup cleanup for orphaned files and abandoned uploads.
  - In `VISIONX_DEMO_ONLY=1` mode, uploads are disabled and only the three curated demos are accessible.

---

## ANPR Evaluation Results (Demo 3 — Turkish Urban Street, 4K 60fps)

All results below were generated directly by the real VisionX pipeline on `Pexels 34762064` (744 frames, 12.4s) and manually verified against the saved plate crops:

- **Total unique plate entries (after track deduplication):** `29`
  - **Confirmed (`≥89%` OCR conf):** `9` — **`9 / 9` exact visual matches (100%)**
  - **Probable (`71–79%` OCR conf):** `2` — partial/distant misreads on blurred crops (`39ASG049` for distant `58AGS049`; `OOT4958` for distant `06 T 4958`), **not** counted as exact recognitions
  - **Unreadable / Uncertain:** `18` (`11` `UNREADABLE`, `7` `UNCERTAIN`)
  - **False-positive brand/banner reads:** `0`

| Verified Plate | Region | Status | Plate Det Conf | OCR Conf | Frames | Timestamp | Notes |
|---|---|---|---|---|---|---|---|
| `06*34**` | TR | Confirmed | 80% | 100% | 12 | `0:06` | Yellow taxi (exact match) |
| `06***179` | TR | Confirmed | 79% | 100% | 7 | `0:02` | Dark sedan (exact match) |
| `06***839` | TR | Confirmed | 78% | 100% | 12 | `0:11` | Dark hatchback (exact match) |
| `06**1098` | TR | Confirmed | 71% | 100% | 4 | `0:01` | Blue city bus (exact match) |
| `06***453` | TR | Confirmed | 73% | 100% | 9 | `0:10` | White car/van (exact match) |
| `58***049` | TR | Confirmed | 74% | 100% | 9 | `0:05` | Dark car (exact match) |
| `31***486` | TR | Confirmed | 59% | 99% | 1 | `0:08` | Dark car (exact match) |
| `06***257` | TR | Confirmed | 75% | 98% | 4 | `0:07` | Two-line motorcycle plate (exact match) |
| `06***336` | TR | Confirmed | 71% | 89% | 4 | `0:07` | Distant car (verified match) |

---

## Architecture

```mermaid
flowchart LR
  UI["React + Vite + Tailwind + Recharts"] -->|"/api/*"| API["FastAPI (backend/main.py)"]
  API --> DB[("SQLite WAL (vision.db)")]
  API --> TRK["tracking.py (YOLO11s + FPS ByteTrack + FFmpeg H.264)"]
  API --> ANL["analytics.py (Counts, Hysteresis Line, Heatmap)"]
  API --> PLT["plates/ (Detector, Quality, Preprocess, OCR, Regions, Consensus)"]
  API --> DEM["demos.py (3-Demo Registry & Feature Separation)"]
```

### Technology Stack
- **Backend:** Python 3.10+, FastAPI, Uvicorn, SQLite (WAL mode), OpenCV, Ultralytics YOLO11, ByteTrack, `fast-plate-ocr` (ONNX Runtime), PaddleOCR (optional fallback), Pytest.
- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Recharts, Lucide Icons.

---

## Installation & Local Execution (Windows 11)

### Prerequisites
- Python 3.10+
- Node.js 18+
- FFmpeg (optional, recommended for browser-playable H.264 annotated MP4 export)
- NVIDIA CUDA GPU recommended for fast video analysis (CPU fallback supported)

### Setup
```powershell
git clone https://github.com/rohitughade123-sys/VisionX-AI-Traffic-Intelligence.git
cd VisionX-AI-Traffic-Intelligence
.\setup.bat
```
Optional PaddleOCR fallback:
```powershell
.\setup-plates.bat
```
Copy `.env.example` to `.env` if you want to customize model weights or runtime flags.

### Run Locally
```powershell
.\run.bat
```
- **Frontend:** `http://127.0.0.1:5173/`
- **Backend API & Swagger Docs:** `http://127.0.0.1:8000/docs`

### Run Automated Tests
```powershell
.venv\Scripts\python.exe -m pytest backend\tests\test_visionx.py -v
```

---

## Demo-Only Deployment Configuration

VisionX includes a single-container `Dockerfile` and `render.yaml` designed for **Render Free Web Service** (`VISIONX_DEMO_ONLY=1`):

1. Export a clean, privacy-safe deployment bundle containing **only** the three curated demos (zero personal uploads, stripped local file paths):
   ```powershell
   .venv\Scripts\python.exe backend\export_demo_bundle.py
   ```
2. In `VISIONX_DEMO_ONLY=1` mode, the container runs FastAPI + prebuilt `frontend/dist` **without** PyTorch, YOLO, or OCR models (~100 MB RAM, well within Render's 512 MB free-tier limit).
3. Arbitrary uploads and deletion endpoints are disabled (`403`), and all non-demo IDs return `404`.

---

## Limitations & Future Improvements

- **Indian ANPR Live Validation:** Indian Standard and BH-Series plate templates are implemented and unit-tested, but a dedicated close-range Indian street/gate video is needed to benchmark real-world Indian OCR accuracy.
- **Distant / Motion-Blurred Plates:** As seen in the two `probable` misreads (`39ASG049`, `OOT4958`) and `18` unreadable detections in Demo 3, optical blur and small pixel width remain the primary bottleneck; raising the `probable` threshold or using a larger plate detector (`v1s`/`v1m`) can further reduce partial reads.
- **Occlusion Re-ID:** When a large bus temporarily occludes a car, ByteTrack may assign a new track ID after occlusion; integrating lightweight appearance Re-ID (e.g., BoT-SORT with Re-ID) is a natural next step.

---

## Demo Footage Credits & Licensing

Raw demo video files and local databases are excluded from this repository via `.gitignore`.

- **Number Plate OCR Demo:** [*Urban Traffic Scene with Buses and Cars in Motion*](https://www.pexels.com/video/urban-traffic-scene-with-buses-and-cars-in-motion-34762064/) by **Talha Uğuz** on Pexels ([Pexels License](https://www.pexels.com/license/) — free to use and modify; attribution provided).
- **Jodhpur Intersection Demo:** [*Busy Indian Intersection*](https://pixabay.com/videos/india-intersection-traffic-vehicle-8698/) by **surendrabhati** on Pixabay (Published Apr 2017 · CC0 under Pixabay Terms).
- **Hyderabad Highway Demo:** [*Highway, Transit, Hyderabad*](https://pixabay.com/videos/highway-transit-hyderabad-india-391263/) by **Azmath1** on Pixabay ([Pixabay Content License](https://pixabay.com/service/license-summary/)).

### Third-Party Dependency & Model Licenses
- Ultralytics YOLO11 & `morsetechlab/yolov11-license-plate-detection`: **AGPL-3.0**
- `fast-plate-ocr`, FastAPI, React, Vite, Tailwind CSS: **MIT**
- OpenCV, PaddleOCR, Hugging Face Hub: **Apache-2.0**
- PyTorch, NumPy: **BSD**
