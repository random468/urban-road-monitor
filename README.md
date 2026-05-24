# 🛣️ Urban Road Monitor (URM)

A CPU-friendly OpenCV project for analysing urban road and intersection footage.  
Detects vehicles via background subtraction, estimates their speeds, detects pedestrians, and produces per-lane congestion metrics — all annotated into an output video and a structured JSON session log.

---

## 📌 What Makes This Different

| Feature | Description |
|---|---|
| **MOG2 Background Subtraction** | Detects vehicles as foreground blobs — no feature-point seeding needed |
| **Gaussian DFT Filter** | Soft-rolloff frequency filter (no Gibbs ringing artefacts) |
| **Lane Congestion Monitor** | Divides the frame into N lanes and labels each CLEAR / CONGESTED |
| **Session Logger** | Saves per-frame analytics to a structured JSON file |
| **Nearest-Neighbour Velocity** | Speed estimated by matching centroids across consecutive frames |
| **TURBO Colormap Heatmap** | Perceptually uniform heatmap blended into every output frame |

---

## 🏗️ Architecture

```
Road Video
    │
    ▼
Lens Correction (OpenCV undistort)
    │
    ▼
Gaussian DFT Low-Pass Filter
    │
    ▼
MOG2 Background Subtraction → Foreground Blobs
    │
    ├──► Centroid Extraction
    │         │
    │         ├──► Velocity Estimation (nearest-neighbour + homography)
    │         └──► Lane Congestion Monitor
    │
    ├──► HOG + SVM Pedestrian Detector
    │
    ▼
Frame Renderer
    ├── Heatmap overlay (TURBO colormap)
    ├── Vehicle centroids
    ├── Pedestrian boxes
    ├── Lane status bar (bottom)
    └── Dashboard panel (top-left)
    │
    ▼
Annotated Output Video  +  Session JSON Log
```

---

## 📂 Project Structure

```
urban-road-monitor/
│
├── calibration/
│   └── camera_params.npz       ← pre-computed camera intrinsics
│
├── samples/
│   └── intersection.mp4        ← input video
│
├── reports/                    ← generated at runtime
│   ├── urm_annotated.mp4
│   └── session_log.json
│
├── screenshots/
│
├── tests/
│   └── test_core.py
│
├── run_monitor.py              ← entry point
├── settings.yaml               ← all configuration
│
├── lens_correct.py             ← camera calibration + undistort
├── noise_filter.py             ← Gaussian DFT low-pass filter
├── bg_tracker.py               ← MOG2 background subtraction
├── perspective.py              ← road homography (pixel → metres)
├── velocity_calc.py            ← per-vehicle speed estimation
├── person_detect.py            ← HOG + SVM pedestrian scanner
├── lane_analytics.py           ← per-lane congestion metrics
├── renderer.py                 ← frame annotation & heatmap
├── session_log.py              ← JSON analytics logger
│
└── requirements.txt
```

---

## ⚙️ Setup

### 1 — Clone

```bash
git clone <your-repo-url>
cd urban-road-monitor
```

### 2 — Virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running

```bash
python run_monitor.py
```

Press **Q** to stop early. The annotated video and session log are written to `reports/`.

---

## ⚙️ Configuration (`settings.yaml`)

| Key | Description |
|---|---|
| `filter_cutoff` | Gaussian σ for DFT noise filter (larger = more detail) |
| `bg_subtractor.history` | Frames used to build background model |
| `bg_subtractor.min_contour_area` | Minimum blob area to count as vehicle |
| `road_zone.src_pts` | Pixel coords of road trapezoid |
| `road_zone.dst_pts_metres` | Corresponding real-world ground coords (m) |
| `lanes.count` | Number of lanes to monitor |
| `lanes.congestion_threshold` | Vehicles per lane to trigger "CONGESTED" |
| `log_every_n_frames` | How often to write a row to the session log |

---

## 📊 Session Log Format (`reports/session_log.json`)

```json
{
  "summary": {
    "total_frames": 450,
    "peak_vehicles": 12,
    "avg_speed_kmh": 38.4,
    "total_pedestrian_detections": 7,
    "duration_s": 18.0
  },
  "frames": [
    {
      "frame": 0,
      "timestamp_s": 0.0,
      "vehicle_count": 5,
      "avg_speed_kmh": 34.2,
      "pedestrians": 0,
      "lane_congestion": [...]
    }
  ]
}
```

---

## 🧠 Computer Vision Concepts Used

| Module | Technique |
|---|---|
| `lens_correct.py`  | Chessboard camera calibration, optimal new camera matrix |
| `noise_filter.py`  | Gaussian-windowed DFT low-pass (soft rolloff) |
| `bg_tracker.py`    | MOG2 Gaussian Mixture background subtraction |
| `perspective.py`   | Planar homography (pixel → ground plane) |
| `velocity_calc.py` | Nearest-neighbour centroid matching, kinematic speed formula |
| `person_detect.py` | HOG descriptor + linear SVM, custom NMS |
| `lane_analytics.py`| Spatial binning, congestion threshold |
| `renderer.py`      | TURBO colormap heatmap, alpha blending, dashboard HUD |

---

## 📐 Key Equations

### Gaussian Low-Pass Mask

```
G(u, v) = exp(-(u² + v²) / (2σ²))
```

A smooth frequency-domain window with standard deviation σ (`filter_cutoff`).

### Ground-Plane Mapping

```
[X, Y, 1]ᵀ = H × [x, y, 1]ᵀ
```

Normalise by the third component to recover (X, Y) in metres.

### Speed Estimation

```
speed (km/h) = ||g_new − g_old|| × fps × 3.6
```

where g_new, g_old are ground-plane positions of the same vehicle
in consecutive frames.

---

## 🧪 Tests

```bash
pytest tests/
```

Covers: DFT filter, lane assignment, homography mapping, NMS utility.

---

## 🚀 Performance

| Metric | Target |
|---|---|
| Processing FPS | ≥ 12 FPS (CPU-only) |
| Resolution | 720p |
| Speed accuracy | ±20% |

---

## 🔭 Possible Extensions

- SORT / DeepSORT multi-object tracker for persistent vehicle IDs
- YOLO-based detector replacing MOG2 for better accuracy
- RTSP live-stream input
- Lane-change event detection
- Speed violation flagging with timestamp export
- Live dashboard via Flask / Streamlit

---

## 📸 Screenshots

![Demo screenshot](screenshots/screenshot.png)
![Output frame](screenshots/ss.png)

---

## 📜 License

MIT

---

## 👤 Author

Urban Road Monitor — OpenCV Computer Vision Project  
Built using classical CV techniques for CPU-only traffic analysis.
