# Ghanaian Vehicle Traffic Monitoring System

## Overview
This repository contains a computer vision system for detecting and monitoring Ghanaian vehicles, specifically focused on traffic violations like speed limit violations and overtaking behaviors on Ghana's highways.

## Key Features

### 🚗 Multi-threaded Detection System
- **Thread 1 (Capture)**: Video frame capture from file or camera
- **Thread 2 (Analysis)**: YOLOv8 detection, speed calculation, risk assessment
- **Thread 3 (Display)**: Real-time annotated frame display
- **Thread 4 (Alert Publisher)**: MQTT alerts and terminal notifications

### 🎯 Ghana-Specific Vehicle Classes
The system includes Ghanaian-specific vehicle classes not present in standard COCO:

| Class ID | Vehicle Type | Description |
|----------|-------------|-------------|
| 0 | car | Sedans, hatchbacks, SUVs |
| 1 | motorcycle | Regular motorcycles |
| 2 | trotto | Shared buses (most common public transport) |
| 3 | bus | Regular buses |
| 4 | pickup | Local pickup trucks |
| 5 | truck | Cargo trucks |
| 6 | tanker | Tanker trucks |
| 7 | fusi | Articulated trucks (common on Ghana highways) |

### 🛠️ Fixed Issues

#### Critical Bugs Fixed
1. **TypeError in analysis_thread**: `update_overtaking()` now returns a dict with `is_overtaking` key instead of raw bool
2. **KeyError in alert_thread**: Fixed to use `event['risk_category']` instead of `event['risk']`
3. **Exception Handling**: Added try-catch in analysis_thread to handle processing errors
4. **Clean Shutdown**: Added `shutdown_event` for graceful thread termination
5. **Alert Deduplication**: Implemented 3-second cooldown per vehicle to prevent spam

#### Performance Improvements
1. **Speed Estimation**: Added perspective correction for real-world speed accuracy
2. **Import Optimization**: Removed unused imports and duplicates
3. **Code Organization**: Better separation of concerns and readability

### 🎨 Ghana-Specific Dataset Tool

#### Tool: `ghanavehicle_dataset.py`
Creates the complete dataset structure for training YOLOv8 models on Ghanaian vehicles.

#### Dataset Structure
```
ghanavehicle_dataset/
├── images/          ← Your downloaded Ghanaian vehicle images
├── labels/          ← YOLO annotation .txt files
├── manifest/        ← Configuration and metadata
│   ├── data.yaml               ← YOLO dataset configuration
│   ├── dataset_description.json  ← Dataset information
│   └── INSTRUCTIONS.md          ← Complete collection guide
```

#### Ghana-Specific Vehicle Types
- **trotto/trotro**: Shared buses (most common public transport in Ghana)
- **okada**: Motorcycle taxis (affordable transportation)
- **pickup**: Local pickup trucks (commercial use)
- **fusi**: Large articulated trucks (common on Ghana highways)
- **bus**: Regular buses (intercity transport)
- **motorcycle**: Regular motorcycles
- **car**: Private vehicles (sedans, SUVs, hatchbacks)

#### Usage
```bash
# Create dataset structure
python ghanavehicle_dataset.py

# Download images manually (modern websites block automated scraping)
# Use Google Images with these search terms:
# - "trotto Ghana"
# - "okada Ghana"
# - "pickup Ghana"
# - "bus Ghana"
# - "fusi Ghana"

# Label images using YOLO tools (LabelImg, CVAT, Roboflow)
# Save .txt files to ghanavehicle_dataset/labels/

# Train YOLOv8
python train.py --data=ghanavehicle_dataset/manifest/data.yaml --epochs 50
```

### 🛠️ Technical Implementation Details

#### Speed Estimation (speed.py)
- **Virtual Detection Lines**: Two horizontal lines (LINE_A=200, LINE_B=400)
- **Perspective Correction**: Accounts for camera angle and object distance
- **Real-World Calibration**: Converts pixel measurements to actual meters using calibration tool
- **Speed Formula**: Uses actual pixel distance traveled between line crossings

#### Overtaking Detection (overtaking.py)
- **Lateral Movement Tracking**: Compares current X position to historical baseline
- **Confidence Mechanism**: Requires 8+ frames at threshold to confirm overtaking
- **Lane Reset**: Automatically resets when vehicle returns to original lane

#### Risk Assessment (risk.py)
- **Three-Mode Framework**:
  - Mode 1: Speeding only (max 95 points)
  - Mode 2: Wrongful overtaking only (max 95 points)
  - Mode 3: Both behaviors (max 100 points)
- **Five-Band Risk Categories**: Monitoring (1-20), Advisory (21-40), Warning (41-60), Danger (61-80), Critical (81-100)

### 📊 Usage Examples

#### Example 1: Analyzing a Video
```bash
# Start the traffic monitoring system with a video file
python main.py

# Press 'Q' to quit the display
```

#### Example 2: Training YOLO on Ghanaian Vehicles
```bash
# Create the dataset structure first
python ghanavehicle_dataset.py

# Manually collect images (modern websites block automated scraping)
# Download from Ghanaian automotive sites, Google Images, local forums

# Label images using YOLO tools
# Each .txt file should contain: class_id x_center y_center width height

# Train the model
python train.py --data=ghanavehicle_dataset/manifest/data.yaml --epochs 50

# Verify dataset structure
ls ghanavehicle_dataset/images/
ls ghanavehicle_dataset/labels/
```

#### Example 3: Checking System Output
The system prints real-time detection information:
```
[Detection] car           #12   | speed: 120.0 km/h | score:  85.0 | category: Danger
[Detection] trotto       #04   | speed:  85.5 km/h | score:  18.0 | category: Advisory
[Detection] okada        #07   | speed:  45.2 km/h | score:   5.0 | category: Monitoring

ALERT → DANGER: car #12 at 120.0 km/h
ALERT → ADVISORY: trotto #04 at 85.5 km/h
```

### 🏗️ System Architecture

The system uses a **multi-threaded pipeline architecture** designed for real-time performance:

```
┌─────────────┐   frame_queue   ┌──────────────┐   display_queue   ┌──────────────┐
│  Thread 1   │ ──────────────> │   Thread 2   │ ───────────────> │   Thread 3   │
│  Capture    │                 │   Analysis   │                  │   Display    │
│             │                 │              │                  │              │
│ Video read  │                 │ YOLO detect  │                  │ Show frames │
│ + track     │                 │ + speed est  │                  │ in OpenCV    │
│ + overtake  │                 │ + overtake   │                  │              │
│ + risk calc │                 │ + detection  │                  │              │
└─────────────┘                 └──────┬───────┘                  └──────────────┘
                                       │
                                       │ event_queue
                                       │
                                       v
                               ┌──────────────┐
                               │   Thread 4   │
                               │   Alerts     │
                               │              │
                               │ MQTT publish │
                               │ + print to   │
                               │   terminal   │
                               └──────────────┘
```

### 🔧 Installation

#### Requirements
```bash
pip install -r requirements.txt
```

#### YOLOv8 Weights
The system uses YOLOv8 nano (`yolov8n.pt`):
```bash
pip install ultralytics
```

### 🚀 Running the System

#### Test Detection
```bash
# Run the detection system on a video
python main.py

# Press 'Q' to quit the display window
```

#### Debug with Standalone Detector
```bash
# Run standalone detector for testing (shows real-time detection)
python detect.py

# Press 'q' to quit
```

### 📋 File Summary

| File | Purpose |
|------|---------|
| `main.py` | Main entry point, orchestrates 4 threads |
| `speed.py` | Speed estimation with perspective correction |
| `overtaking.py` | Overtaking detection with historical baselines |
| `risk.py` | Risk scoring framework with 3-mode classification |
| `calibrate.py` | Calibration tool for real-world measurements |
| `detect.py` | Standalone detector for testing |
| `ghanavehicle_dataset.py` | Dataset creator for Ghana-specific vehicles |
| `requirements.txt` | Python dependencies |
| `yolov8n.pt` | Pre-trained YOLOv8 model |

### 🎉 What's Fixed

1. **Crash Fixes**: Type errors, Key errors, exception handling
2. **Functionality**: Speed estimation accuracy, overtaking detection
3. **Architecture**: Clean shutdown, thread safety, resource management
4. **Documentation**: Clear instructions, dataset tool
5. **Ghana Support**: Specific vehicle types, realistic search terms

### 🔄 Next Steps

1. **Run the system**: `python main.py` (test with video)
2. **Create dataset**: `python ghanavehicle_dataset.py` (get structure)
3. **Collect images**: Manual download from Ghanaian sources
4. **Label data**: Use YOLO tools for annotation
5. **Train model**: Custom YOLOv8 on Ghanaian vehicles
6. **Deploy**: Replace weights in main.py with custom model

### ⚠️ Known Limitations

- **Speed**: Limited by Intel Iris Xe graphics (running ~1-2 FPS)
- **Web Scraping**: Anti-scraping protections block automated image downloads
- **Calibration**: Requires manual real-world distance measurements
- **Labeling**: Manual effort required for accurate annotations

### 📞 Support and Contact

For issues or questions:
- Check `ghanavehicle_dataset/manifest/INSTRUCTIONS.md` for detailed setup
- Report bugs in the GitHub repository
- Ask questions in relevant forums

### 🏆 Project Goals

1. **Improve Accuracy**: Ghana-specific vehicle detection
2. **Reduce False Positives**: Better understanding of local driving patterns
3. **Real-time Performance**: Effective traffic violation detection
4. **Community Contribution**: Share knowledge and tools for African traffic systems

### 🎯 Mission

Create a robust, accurate computer vision system for Ghanaian traffic monitoring that:
- Detects speeding vehicles with perspective-aware speed estimation
- Identifies wrongful overtaking maneuvers
- Provides clear risk assessments and actionable alerts
- Helps improve road safety and traffic enforcement in Ghana

---

**Ready to start?** Run `python ghanavehicle_dataset.py` to create your dataset structure first! 🌟
