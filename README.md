# Airport Abandoned Luggage Detection System

![Status](https://img.shields.io/badge/status-production-brightgreen)
![Python](https://img.shields.io/badge/python-3.10+-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Real-time computer vision system for detecting abandoned luggage in airport terminals using YOLOv8 object detection and DeepSORT tracking.

##  Table of Contents

- [Overview](#overview)
- [Approach](#approach)
- [Demo Video](#demo-video)
- [Dataset](#dataset)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [System Architecture](#system-architecture)
- [Configuration](#configuration)
- [Data Flow](#data-flow)
- [Web UI](#web-ui)
- [API Reference](#api-reference)
- [Troubleshooting](#troubleshooting)

---

##  Overview

This system automatically detects abandoned luggage items in airport terminals through continuous video analysis. When an item is identified as abandoned (stationary for 2+ minutes without an owner nearby), the system:

1. **Captures a snapshot** of the item
2. **Generates an alert** with detailed metadata
3. **Stores encrypted video** for context
4. **Notifies operators** via web dashboard
5. **Logs all events** for audit trails

**Key Features:**
- Real-time detection (10-20 FPS on CPU)
- Multi-object tracking with persistent IDs
- Stationarity-based abandonment scoring
- Privacy-preserving encrypted video storage
- RESTful API for integration
- Professional web dashboard
- Zero-dependency Python implementation

---

##  Approach

### 1. **Object Detection Pipeline**
`
Video Frame  YOLOv8 Detection  Multi-Object Tracking  Stationarity Analysis
`

**Algorithm:**
- **YOLOv8 Nano** for real-time object detection
  - Detects 2 classes: person and item
  - Confidence threshold: 0.35 (configurable)
  - Runs on CPU (~50-100ms per frame)

- **DeepSORT Tracker** for consistent object tracking
  - Maintains unique track IDs across frames
  - Handles occlusions and temporary disappearances
  - Confirms tracks after 3 frames (reduces noise)

### 2. **Stationarity Detection**
`
Frame N  Calculate Centroid Displacement  Check Threshold (15px)
`

**Method:**
- Monitors object movement over 5-second sliding window
- If average displacement < 15 pixels/frame  **Stationary**
- Tracks cumulative time object remains stationary

### 3. **Abandonment Scoring**
`
Score = 0.65  (time_stationary / 120s) 
      + 0.15  min(1.0, (distance - 50px) / 150px)
      + 0.20  detection_confidence
`

**Alert Triggers When:**
- Object stationary  120 seconds
- Nearest person  200 pixels away
- Abandonment score  0.45
- Person NOT claiming ownership

### 4. **Multi-Modal Output**
- **JSON Alerts**: Structured data for downstream systems
- **Snapshots**: JPEG images for visual verification
- **Video Clips**: Encrypted context video (last 30 minutes)
- **Audit Logs**: All events with timestamps

---

##  Demo Video

A demo video showing the system in action is included:

**File:** demo abandon bags.mp4

The demo shows:
- Multiple luggage items detected
- Real-time tracking with bounding boxes
- Stationarity analysis visualization
- Alert generation workflow
- Web UI dashboard with live alerts

To test with the demo video, update configs/config.yaml:
`yaml
camera:
  source: "demo abandon bags.mp4"  # Use demo video instead of webcam
`

---

##  Dataset

The system is trained on **COCO (Common Objects in Context)** dataset through YOLOv8:

- **Objects Detected:**
  - person - People in the scene
  - suitcase, ackpack, handbag - Luggage items
  - General item class for other objects

- **Model:** YOLOv8 Nano (pre-trained on COCO)
  - **Weights:** 3.2 MB
  - **Parameters:** 3.2M
  - **Speed:** 50-100ms per frame (CPU)

- **Training Strategy:**
  - Transfer learning from COCO pre-trained weights
  - No fine-tuning required for basic detection
  - Easily fine-tunable on airport-specific data for production

---

##  Installation

### Prerequisites
- Python 3.10+
- Pip package manager
- ~2GB disk space for models & storage
- Webcam or RTSP camera feed (optional)

### Setup

`ash
# 1. Clone/Extract repository
cd airport-abandon-detector

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create output directories (auto-created on first run)
mkdir -p alerts snapshots clips logs

# 4. Download YOLOv8 model (auto-downloads on first run)
# No manual step needed - model downloads automatically
`

### Verify Installation

`ash
# Test import
python -c "import app.detector; print(' Installation successful')"
`

---

##  Quick Start

### Option 1: Run with Webcam
`ash
python app/main_with_ui.py
`
Then open: **http://localhost:5001**

### Option 2: Run with Demo Video
`yaml
# Edit configs/config.yaml
camera:
  source: "demo abandon bags.mp4"
`

Then run:
`ash
python app/main_with_ui.py
`

### Option 3: Run with RTSP Camera
`yaml
# Edit configs/config.yaml
camera:
  source: "rtsp://camera-ip:554/stream"
`

---

##  System Architecture

### Component Diagram
`

  Video Source     Webcam / RTSP / File

         
         

  YOLOv8 Frame     Object detection
   Detector        (50-100ms)

         
         

  DeepSORT         Multi-object tracking
  Tracker          (Maintains track IDs)

         
    
                         
                         
  
 People   Stationarity Ring Buffer
 Tracks   Analyzer     (Encrypted)
  
                
     
           
           
      
       Alert Engine   Scoring & triggering
       (Scoring)    
      
           
           
      
       Output       
      
        Alerts       JSON files
        Snapshots    JPEG images
        Video        Encrypted
        Logs         Events
      
           
           
      
       Flask Web UI   Dashboard & API
      
`

### Core Modules

| Module | Purpose |
|--------|---------|
| detector.py | YOLOv8 object detection wrapper |
| 	racker.py | DeepSORT multi-object tracking |
| stationarity.py | Movement analysis & timing |
| lert_engine.py | Scoring, persistence, API |
| ingbuffer.py | Encrypted video storage |
| ui.py | Flask routes & endpoints |
| utils.py | Helper functions |

---

##  Configuration

Edit configs/config.yaml to customize:

### Camera Settings
`yaml
camera:
  source: 0                 # 0=webcam, or RTSP/file URL
  frame_width: 1280
  frame_height: 720
  fps: 30
`

### Detection Thresholds
`yaml
detector:
  confidence_threshold: 0.35   # Lower = more detections
  iou_threshold: 0.45

abandonment:
  T_persist: 120              # Seconds stationary
  D_person: 200               # Pixels from person
  alert_threshold: 0.45       # Min abandonment score
`

### Weighting (Impact on Alert Score)
`yaml
abandonment:
  stationarity_weight: 0.65   # 65% - Most important
  distance_weight: 0.15       # 15%
  confidence_weight: 0.20     # 20%
`

### Stationarity Parameters
`yaml
stationarity:
  window_size: 5              # Seconds of history
  displacement_epsilon: 15    # Pixels threshold
`

---

##  Data Flow

### Input
- **Source:** Webcam (camera: 0) / RTSP URL / Video file
- **Format:** RGB frames at 30 FPS (configurable)
- **Resolution:** 1280720 (configurable)

### Processing
`
Frame  Detection  Tracking  Stationarity Check  Scoring  Alert Decision
`

### Output

| Type | Location | Format | Purpose |
|------|----------|--------|---------|
| **Alerts** | lerts/ | JSON | Abandoned item data |
| **Snapshots** | snapshots/ | JPEG | Visual evidence |
| **Video** | clips/ | Encrypted | Context (last 30min) |
| **Logs** | logs/app.log | Text | All events |

**Alert JSON Example:**
`json
{
  "alert_id": 1,
  "track_id": 5,
  "class_name": "backpack",
  "snapshot_path": "snapshots/alert_00001_track_5.jpg",
  "time_stationary_secs": 125,
  "nearest_person_distance_px": 450,
  "confidence_score": 0.92,
  "abandonment_score": 0.73,
  "status": "active"
}
`

---

##  Web UI

### Dashboard (http://localhost:5001)

**Features:**
- Live MJPEG video stream
- Real-time bounding boxes (Green=people, Red=items, Orange=abandoned)
- Active alerts panel with snapshots
- System statistics (FPS, detections, tracks, alerts)
- One-click alert management

### UI Controls

| Button | Action | Effect |
|--------|--------|--------|
| **Confirm** | Genuinely abandoned | Status  "confirmed" |
| **Mark as Owned** | False alarm | Removed from active |
| **Dismiss** | Not needed | Status  "dismissed" |
| **Comment** | Add notes | Saved to alert JSON |

---

##  API Reference

### Endpoints

| Method | Endpoint | Response |
|--------|----------|----------|
| GET | / | Web dashboard HTML |
| GET | /api/video_feed | MJPEG stream |
| GET | /api/alerts?limit=20 | JSON array of alerts |
| GET | /api/stats | System statistics |
| POST | /api/alerts/<id>/confirm | Mark as abandoned |
| POST | /api/alerts/<id>/dismiss | Dismiss alert |
| POST | /api/alerts/<id>/comment | Add operator comment |

### Example Requests

**Get Recent Alerts:**
`ash
curl http://localhost:5001/api/alerts?limit=10
`

**Confirm Alert:**
`ash
curl -X POST http://localhost:5001/api/alerts/1/confirm
`

**Get Statistics:**
`ash
curl http://localhost:5001/api/stats
`

---

##  File Structure

`
airport-abandon-detector/
 README.md                    # This file
 requirements.txt             # Python dependencies
 configs/
    config.yaml             # Configuration (all settings)
 app/
    main_with_ui.py         # Entry point
    detector.py             # YOLOv8 detection
    tracker.py              # DeepSORT tracking
    stationarity.py         # Movement analysis
    alert_engine.py         # Scoring & alerts
    ringbuffer.py           # Video encryption
    ui.py                   # Flask app
    utils.py                # Helpers
    templates/
        index.html          # Web dashboard
 data/
    sample_videos/          # Test videos
 alerts/                      # Generated alerts (JSON)
 snapshots/                   # Generated snapshots (JPEG)
 clips/                       # Generated video (encrypted)
 logs/                        # Generated logs
 yolov8n.pt                  # YOLOv8 model (auto-downloaded)
`

---

##  Troubleshooting

### No Detections?
`yaml
# In config.yaml
detector:
  confidence_threshold: 0.25     # Lower threshold
`
Also check: camera focus, lighting, camera connection

### Too Many False Alerts?
`yaml
abandonment:
  T_persist: 180                 # Increase wait time
  alert_threshold: 0.6           # Increase threshold
`

### Missed Alerts?
`yaml
abandonment:
  T_persist: 90                  # Decrease wait time
  alert_threshold: 0.35          # Decrease threshold
`

### Performance Issues?
`yaml
camera:
  frame_width: 640
  frame_height: 480
  fps: 15
`
Or set device: cuda in detector section for GPU acceleration

---

##  Performance Metrics

- **Detection Latency:** 50-100ms per frame (CPU)
- **Memory Usage:** 500MB-1GB RAM
- **CPU Usage:** 30-60% single thread
- **FPS:** 10-20 FPS (1280720, YOLOv8n)
- **Alert Latency:** 120+ seconds (by design)

---

##  Contributing

Contributions welcome! Areas for enhancement:
- [ ] Multi-camera support
- [ ] Person re-identification
- [ ] SMS/Email alerts
- [ ] Mobile app
- [ ] GPU optimization
- [ ] Analytics dashboard

---

##  License

MIT License - See LICENSE file for details

---

##  Authors

Developed for Hackwise - IIM Indore Hackathon

---

##  Support

For issues or questions:
1. Check logs/app.log for error details
2. Review troubleshooting section above
3. Verify configuration in configs/config.yaml
4. Test with demo video: demo abandon bags.mp4

---

**Built with  for airport security**
