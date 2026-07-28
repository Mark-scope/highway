# Highway Speed Detection System - Project Writeup

## Overview

A multi-threaded computer vision system for detecting speed limit violations and illegal overtaking on Ghanaian highways. The system processes video from road cameras, detects vehicles using YOLOv8, estimates speeds, identifies overtaking maneuvers, and forwards alerts via MQTT to Firebase Realtime Database for real-time monitoring.

## System Architecture

```
Video Source (USB/IP Camera)
        │
   ┌────┴────┐
   │ main.py │
   └────┬────┘
        │
   ┌────┴─────────────────────────────────────┐
   │  Thread 1: Detection + Classification    │
   │  Thread 2: Speed Estimation              │
   │  Thread 3: Overtaking Detection          │
   │  Thread 4: MQTT → Firebase Bridge        │
   └──────────────────────────────────────────┘
        │
   MQTT Broker (Mosquitto)
        │
   mqtt_firebase_bridge.py
        │
   Firebase Realtime Database
```

## Project Structure

```
highway/
├── main.py                 # Detector entry point - 4 threads
├── speed.py                # Auto-calibrated speed estimation (frame-delta)
├── overtaking.py           # Lane-aware k-means overtaking detection
├── risk.py                 # 4-mode risk scoring (Safe/Speed/Overtaking/Both)
├── anpr.py                 # License plate detection + Gemini OCR
├── mqtt_firebase_bridge.py # MQTT → Firebase Realtime Database bridge
├── firebase-key.json       # Service account key for highway-400f3
├── yolov8n.pt              # Base YOLOv8 nano model (COCO pretrained)
├── license_plate_detector.pt # Plate detection model
├── merge_datasets.py       # Dataset merging script (Roboflow + African)
├── train_yolov8.ipynb      # Colab/Vast.ai training notebook
├── dataset_test.py         # Visualize dataset with bounding boxes
├── extract_frames.py       # Extract frames from videos for annotation
├── requirements.txt        # Python dependencies
├── data/
│   ├── datasets/           # Roboflow vehicle-counter-sotfa (20,487 images)
│   ├── archive/            # Lynkeus vehicle-detection (130 images)
│   ├── Region-Specific African Road Obstacle Dataset/  # (3,236 images)
│   └── merged/             # Combined 5-class dataset (20,891 images)
│       ├── data.yaml
│       ├── images/train/   # 18,832 images
│       ├── images/val/     # 2,059 images
│       ├── labels/train/   # 18,832 label files
│       └── labels/val/     # 2,059 label files
├── vids/
│   ├── capture_1.MOV
│   ├── capture_2.MOV
│   └── A Day of Travel With Me.mp4
└── ghana_plate_frames/     # 120 extracted frames for plate annotation
```

## How It Works

### 1. Vehicle Detection (main.py)

The system loads a YOLOv8 model and processes video frames in a multi-threaded pipeline:

- **Detection Thread**: Runs YOLOv8 inference on each frame. Classifies vehicles into 5 classes: car, motorcycle, tricycle, bus, truck. Assigns persistent track IDs to vehicles across frames using centroid tracking.

- **Speed Thread**: Estimates vehicle speed using frame-to-frame centroid displacement. Uses auto-calibrated detection lines (LINE_A and LINE_B) based on observed centroid positions. Speed is calculated as pixel displacement × calibration factor.

- **Overtaking Thread**: Detects lane changes and overtaking maneuvers using k-means clustering on vehicle X-centroids. Learns lane boundaries dynamically. On one-way roads, only flags wrongful overtaking (speeding during overtake).

- **Alert Thread**: Publishes detection events to MQTT topic `highway/alerts` with 3-second deduplication per track ID.

### 2. Speed Estimation (speed.py)

```python
# Auto-calibration from observed centroid Y values
LINE_A = np.percentile(all_centroids_y, 25)  # Detection line A
LINE_B = np.percentile(all_centroids_y, 75)  # Detection line B

# Per-frame delta speed
speed = abs(delta_y) * pixels_per_frame_to_kmh
```

- Frame-to-frame centroid delta avoids cumulative drift
- Auto-calibrates detection lines from actual vehicle positions
- `REAL_WORLD_METRES = 10.0` placeholder (needs real-world calibration for accurate km/h)

### 3. Overtaking Detection (overtaking.py)

```python
# K-means clustering learns lane centers from X-centroids
kmeans = KMeans(n_clusters=2).fit(centroids_x)

# Detect lane switches
if vehicle crosses lane center → lane_switch = True

# Pedestrian walkway boundary
walkway_boundary = max(observed_x) + 50px margin
```

- One-way road mode: lane switches are NOT automatically wrongful
- Incomplete overtakes on one-way roads are NOT wrongful (vehicle may complete outside frame)
- Pedestrian violation detected when vehicle X exceeds walkway boundary

### 4. Risk Scoring (risk.py)

Four modes:
| Mode | Condition | Risk Level |
|------|-----------|------------|
| 0 | Safe | Normal speed, no overtaking |
| 1 | Speeding | Speed exceeds limit for vehicle class |
| 2 | Overtaking | Active overtake detected |
| 3 | Both | Speeding AND overtaking simultaneously |

### 5. License Plate Detection (anpr.py)

- Uses `license_plate_detector.pt` for plate detection (generic model, ~10-20% hit rate on Ghanaian plates)
- Gemini API for OCR (requires `GEMINI_API_KEY` environment variable)
- Returns plate text or "N/A" if detection fails

### 6. MQTT → Firebase Bridge (mqtt_firebase_bridge.py)

```python
# Connect to local MQTT broker
client.connect("localhost", 1883)

# On message, write to Firebase Realtime Database
db = firebase_admin.db.reference("detections")
db.push(event)
```

- Database URL: `https://highway-400f3-default-rtdb.europe-west1.firebasedatabase.app/`
- Writes alert events with vehicle type, speed, overtaking status, timestamp

## Dataset Preparation

### Problem
The base YOLOv8n model was trained on COCO (80 classes). For Ghanaian highway monitoring, we need:
- Only 5 vehicle classes (car, motorcycle, tricycle, bus, truck)
- Better detection of local vehicle types (keke/tricycle, trotro/minibus)
- More relevant training data

### Solution: Merge + Fine-tune

#### Source Datasets

| Dataset | Images | Classes | Source |
|---------|--------|---------|--------|
| Roboflow vehicle-counter-sotfa | 20,487 | bicycle, bus, car, keke, motorcycle, truck | Roboflow Universe |
| African Road Obstacle Dataset | 3,236 | 11 classes (vehicles, animals, road defects) | Research dataset |
| Lynkeus vehicle-detection | 130 | car, truck, bus, motorbike, microbus, pickup-van | Kaggle |

#### Class Mapping → 5 Classes

| Target | Roboflow Source | African Source |
|--------|----------------|----------------|
| car (0) | car (2) | Car (1) |
| motorcycle (1) | motorcycle (4) | 2 wheeled vehicles (0) |
| tricycle (2) | keke (3) | Tricycle (3) |
| bus (3) | bus (1) | bus (4) + minibus (6) |
| truck (4) | truck (5) | truck (9) |

Dropped: bicycle, Person, domestic animals, potholes, speed bump, wild animals

#### Merge Script (merge_datasets.py)

```python
# Remap classes
ROBO_MAP = {1: 3, 2: 0, 3: 2, 4: 1, 5: 4}
AFRI_MAP = {0: 1, 1: 0, 3: 2, 4: 3, 6: 3, 9: 4}

# Roboflow: preserve existing train/valid split
# African: 90/10 random split

# Output: data/merged/
# - 18,832 train images, 2,059 val images
# - 75,310 annotations kept
# - 2,832 images had only non-vehicle classes (dropped)
```

#### Final Dataset

```
data/merged/
├── data.yaml
├── images/
│   ├── train/  (18,832 .jpg)
│   └── val/    (2,059 .jpg)
└── labels/
    ├── train/  (18,832 .txt)
    └── val/    (2,059 .txt)
```

## Training on Vast.ai

### Why Vast.ai?
- Local machine: Intel Iris Xe (no CUDA), ~1-2 FPS inference
- Google Colab: Had issues
- Vast.ai: GPU rental marketplace, RTX 3090 at $0.14/hr

### Setup Steps

1. **Upload dataset to Google Drive**
   - Create `vehicle_dataset/` folder
   - Upload contents of `data/merged/`
   - Set sharing to "Anyone with the link"

2. **Rent Vast.ai instance**
   - RTX 3090 (24GB VRAM), $0.14/hr
   - pytorch/pytorch image with CUDA 12.1+

3. **Connect via Jupyter**
   - Upload `train_yolov8.ipynb`
   - Paste Google Drive folder ID
   - Run all cells

4. **Training configuration**
   ```python
   model = YOLO('yolov8n.pt')  # Nano model, ~6MB
   results = model.train(
       data=DATASET_PATH,
       epochs=50,
       imgsz=640,
       batch=16,
       patience=10,      # Early stopping
       device=0,          # GPU
       cache=True,        # Cache images in RAM
       augment=True,
       mosaic=1.0,
       mixup=0.1,
   )
   ```

5. **Estimated cost**
   - RTX 3090: ~1-2 hours for 50 epochs
   - Cost: ~$0.14-$0.28
   - Best model saved to `/workspace/runs/vehicle_detection/weights/best.pt`

6. **Download model**
   ```bash
   scp -P <PORT> root@<IP>:/workspace/runs/vehicle_detection/weights/best.pt models/yolov8_vehicle.pt
   ```

### After Training: Integration

Replace the base model and update class mappings in the main codebase:

```python
# main.py
model = YOLO("models/yolov8_vehicle.pt")  # Fine-tuned model
VEHICLES = {0, 1, 2, 3, 4}  # car, motorcycle, tricycle, bus, truck

# risk.py - Update speed limits per class
SPEED_LIMITS = {
    0: 50,   # car
    1: 40,   # motorcycle
    2: 40,   # tricycle
    3: 50,   # bus
    4: 50,   # truck
}
```

## Dependencies

```
numpy==1.26.4
opencv-python==4.10.0.84
ultralytics>=8.4.0
firebase-admin>=6.0.0
paho-mqtt>=2.0.0
Pillow>=10.0.0
```

## Running the System

### Start the MQTT broker (Mosquitto)
```bash
# Windows: start Mosquitto service
# Linux:
mosquitto -d
```

### Start the detector
```bash
python main.py
```

### Start the Firebase bridge
```bash
python mqtt_firebase_bridge.py
```

### View alerts in Firebase
- Console: https://console.firebase.google.com/project/highway-400f3/database
- Database URL: https://highway-400f3-default-rtdb.europe-west1.firebasedatabase.app/

## Known Limitations

1. **Speed accuracy**: `REAL_WORLD_METRES = 10.0` is a placeholder. Needs real-world calibration with known distances.

2. **Plate detection**: `license_plate_detector.pt` trained on generic plates, ~10-20% hit rate on Ghanaian plates. Needs fine-tuning on local data (120 frames extracted to `ghana_plate_frames/`).

3. **Single-direction camera**: Assumes road camera captures one-direction traffic. Left lane = driving lane, right lane = pedestrian walkway.

4. **SSL/TLS issue**: Local machine has broken Windows Schannel TLS. Affects git push and API calls. Requires system-level fix (reinstall Schannel, update drivers, or disable antivirus HTTPS inspection).

## Next Steps

1. ✅ Merge datasets (20,891 images, 5 classes)
2. ⏳ Train YOLOv8n on Vast.ai (in progress)
3. ⬜ Integrate fine-tuned model into main.py
4. ⬜ Update risk.py speed limits
5. ⬜ Calibrate REAL_WORLD_METRES with real measurements
6. ⬜ Fine-tune license plate detector on Ghanaian plates
7. ⬜ Add Gemini OCR integration
8. ⬜ Deploy Firebase Realtime Database rules
