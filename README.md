# EdgeVision: Real-Time Edge AI Telematics, DMS & ADAS 🛡️
> **Live Web Demo:** [https://edgevision-one.vercel.app](https://edgevision-one.vercel.app) *(Browser-native MediaPipe DMS & TensorFlow.js Ego-Lane ADAS on Vercel — includes a live EAR/Closure telemetry graph, radial safety gauge, timeline incident log, and real-time threshold calibration.)*

**Developer:** Srinjini Saha, Tiyasha Saha, Anurag Debnath, Ananya Shyam| B.Tech CSE (AIML)  
**Domain:** Computer Vision, Edge AI, Multithreaded Systems, Real-Time Telematics  

## 📌 Overview
EdgeVision is an end-to-end Advanced Driver Assistance System (ADAS) and Driver Monitoring System (DMS) built to run locally on edge hardware with zero cloud dependency. It processes dual real-time video streams concurrently to detect in-cabin driver fatigue/distraction and out-cabin forward collision threats, triggers offline voice warnings, captures visual incident snapshots, and streams structured telematics into a live web analytics dashboard.

---

## 🚀 Core Capabilities

### 1. In-Cabin Driver Monitoring System (DMS)
* **Drowsiness Detection (EAR):** Uses MediaPipe Face Mesh eye landmarks to compute Eye Aspect Ratio (`EAR < 0.22` over consecutive frames) and flag microsleep/fatigue (`DRIVER_DROWSINESS`).
* **Yawn Detection (MAR):** Tracks inner lip geometry via Mouth Aspect Ratio (`MAR > 0.60`) to detect early fatigue signs (`DRIVER_YAWN`).
* **Head-Pose Distraction Tracking:** Evaluates nose-to-face yaw and pitch ratios to detect drivers looking sideways (`LOOKING_AWAY`) or down (`LOOKING_DOWN`) away from the road (`DRIVER_DISTRACTION`).
* **Live HUD Overlay:** Displays real-time EAR, MAR, head orientation, and stacked non-overlapping warnings.

### 2. Out-Cabin Road Awareness (ADAS)
* **YOLOv11 Object Detection:** Detects pedestrians and vehicles (cars, motorcycles, buses, trucks) in real time using `yolo11n.pt`.
* **Ego-Lane Danger Zone (ROI) Filtering:** Projects a translucent trapezoidal lane mask onto the forward road view and uses point-in-polygon filtering (`cv2.pointPolygonTest`) on each vehicle's road-contact anchor to eliminate false alerts from adjacent lanes or parked roadside traffic.
* **Proximity & Rapid Approach Detection:** Combines bounding-box proximity thresholds with a rolling frame-area window (`deque`) to calculate closure rate (`+25%` rapid expansion) and flag fast-closing threats (`FORWARD_COLLISION_HAZARD`).

### 3. Actuation, Evidence Capture & Telematics Black Box
* **Thread-Safe Voice Alerts:** Offline Text-to-Speech (`pyttsx3`) warnings managed by a dedicated dispatcher thread with per-event cooldown timers (`3.5s`) to prevent audio deadlocks and alert spam.
* **Automated Incident Snapshots:** Automatically saves annotated `.jpg` evidence frames into `incidents/` whenever a safety violation triggers.
* **SQLite Telematics Storage:** Persists timestamped events, hazard details, and snapshot file paths in a local `edgevision_telematics.db` database with automatic schema migration.

### 4. Real-Time Streamlit Analytics Dashboard
* **Driver Safety Score & Risk Badge:** Computes a live weighted `0–100` safety score with color-coded risk classification (`SAFE`, `CAUTION`, `HIGH RISK`).
* **KPI Metrics & Breakdown Charts:** Tracks total violations, fatigue events, yawn/distraction alerts, and forward collision warnings with live 2-second auto-refresh.
* **Incident Snapshot Gallery:** Displays captured violation frames in a filterable 3-column visual evidence grid with timestamps and hazard reasons.
* **One-Click CSV Export & Reset:** Exports structured trip logs as `.csv` reports and supports clearing both SQLite records and saved snapshots from the sidebar.

---

## 🏗️ System Architecture

| Thread / Process | Module | Responsibility |
| :--- | :--- | :--- |
| **Thread 1** | `dms_worker` (`main.py`) | Webcam capture, MediaPipe Face Mesh inference, EAR/MAR/Head-Pose evaluation |
| **Thread 2** | `adas_worker` (`main.py`) | Dashcam feed, YOLOv11 inference, Ego-Lane ROI filtering, closure-rate tracking |
| **Thread 3** | `audio_worker` (`main.py`) | Debounced `pyttsx3` voice actuation, `.jpg` snapshot capture, SQLite logging |
| **Main Thread** | Display Loop (`main.py`) | Renders live In-Cabin DMS and Out-Cabin ADAS OpenCV windows |
| **Separate Process** | `dashboard.py` | Streamlit live analytics dashboard reading `edgevision_telematics.db` and `incidents/` |

---

## 🛠️ Tech Stack
* **Language:** Python 3.11
* **Computer Vision & AI:** OpenCV, MediaPipe (`0.10.11`), Ultralytics YOLOv11, NumPy
* **Audio & Concurrency:** `pyttsx3`, Python `threading`, `collections.deque`
* **Storage & Analytics UI:** SQLite3, Pandas, Streamlit

---

## ⚙️ Installation & Setup

**Prerequisite:** Install **Python 3.11** (newer experimental Python builds may lack prebuilt C++ wheels for MediaPipe).

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/srinjinisaha123/EdgeVision.git](https://github.com/srinjinisaha123/EdgeVision.git)
   cd EdgeVision
