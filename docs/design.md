# Detailed Design Document: Abandoned Luggage Detection System

## 1. System Overview

The Abandoned Luggage Detection System (ALDS) is a real-time computer vision application designed for airport security. It detects, tracks, and alerts on potentially abandoned luggage items in monitored areas.

**Core Components**:
- YOLOv8 object detector (lightweight, real-time)
- DeepSORT tracker (multi-object tracking)
- Stationarity analyzer (motion-based logic)
- Alert engine (probabilistic scoring)
- Encrypted ring buffer (privacy-preserving)
- Flask web UI (operator interface)

---

## 2. Detection Pipeline

### 2.1 Frame Ingestion

**Source**: Webcam (device 0–N) or RTSP stream (network cameras).

**Preprocessing**:
- Resize to 1280×720 (balance detail vs. speed)
- BGR to RGB (for consistent model input)
- No augmentation (model expects natural images)

**Frame Rate**: Default 30 FPS from camera; process every frame (configurable skip).

### 2.2 YOLOv8 Detector

**Model**: `yolov8n.pt` (nano, ~6.3M params, ~320 MB)

**Inference**:
```python
results = model(frame, conf=0.45, iou=0.45, max_det=1000)
```

**Detected Classes** (COCO mapping):
- `0`: person
- `24`: backpack
- `26`: handbag
- `28`: suitcase
- Others: mapped to `item` (generic)

**Output**: Per-detection dict with:
```
{
  "bbox": (x1, y1, x2, y2),  # pixels
  "class_id": int,
  "class_name": str,
  "confidence": float  # [0, 1]
}
```

**Performance**:
- CPU (i7): ~100 ms/frame (~10 FPS)
- GPU (RTX3080): ~20 ms/frame (~50 FPS)

---

## 3. Multi-Object Tracking

### 3.1 DeepSORT Tracker

**Purpose**: Assign persistent track IDs across frames.

**Key Parameters**:
- `max_age = 30`: Keep track alive 30 frames without detections
- `n_init = 3`: Require 3 confirmations before track is finalized
- `nn_budget = 100`: Keep 100 feature samples per track (appearance model)

**State Maintained Per Track**:
```python
class TrackState:
  - track_id: unique identifier
  - bbox: current bounding box
  - centroid: (cx, cy) center point
  - centroid_history: deque of (cx, cy, timestamp) tuples
  - confidence: latest detection confidence
  - age: frames since last detection
  - consecutive_detections: number of detections in a row
```

### 3.2 Centroid History

**Purpose**: Compute object motion and stationarity.

**Storage**: Circular deque of up to 150 (cx, cy, timestamp) tuples.
- At 30 FPS, stores ~5 seconds of history
- Older entries automatically discarded

**Usage**:
```python
# In stationarity analyzer
centroid_history = track.centroid_history
oldest = centroid_history[0]   # oldest (cx, cy, timestamp)
newest = centroid_history[-1]  # newest (cx, cy, timestamp)
displacement = euclidean_distance(oldest, newest)
```

---

## 4. Stationarity Analysis

### 4.1 Stationary Detection

**Algorithm**:
1. Compute displacement from oldest to newest centroid in history
2. Normalize by time span: `displacement_per_frame = pixel_distance / num_frames`
3. Compare to threshold: `is_stationary = (displacement_per_frame < 10 px/frame)`

**Threshold**: `displacement_epsilon = 10 px/frame`
- ~5 seconds of history at 30 FPS = ~150 frames
- 10 px/frame over 5 sec = 50 px total movement

**Robustness**:
- Ignores jitter (small sensor noise)
- Tolerates small adjustments (person moving luggage slightly)
- Detects creeping motion (slow cart rolling)

### 4.2 Stationarity Timer

**Per-Track Timer**:
```python
self.stationary_timers[track_id] = seconds_stationary
```

**Logic**:
- If `is_stationary` → increment timer by frame delta (typically 0.033s @ 30FPS)
- If motion detected → reset timer to 0
- On ownership claim (person overlap) → reset timer to 0

**Example Timeline**:
```
T=0s:     Object detected, stationary_timer = 0
T=5s:     Object still stationary, stationary_timer = 5s
T=10s:    Motion detected, stationary_timer = 0 (reset)
T=15s:    Object stationary again, stationary_timer = 5s
T=135s:   stationary_timer = 125s (exceeds T_persist=120s) → ALERT
```

---

## 5. Alert Triggering Logic

### 5.1 Abandonment Scoring

**Formula**:
```
score = (w_time × time_norm) + (w_dist × dist_norm) + (w_conf × conf_norm)

where:
  w_time = 0.4, w_dist = 0.3, w_conf = 0.3 (configurable weights)

  time_norm = min(1.0, stationary_secs / T_persist)
    ↳ ranges [0, 1] as time approaches T_persist

  dist_norm = min(1.0, (nearest_person_px - 50) / D_person)
    ↳ ranges [0, 1] as person moves away from object
    ↳ 50px offset accounts for typical person bbox size

  conf_norm = detection_confidence
    ↳ directly [0, 1]
```

**Example Scoring**:

| Scenario | Time | Distance | Conf | Score |
|----------|------|----------|------|-------|
| Just detected | 0s | 50px | 0.9 | 0.27 |
| 1 min, person nearby | 60s | 80px | 0.9 | 0.40 |
| 2 min, person far | 120s | 200px | 0.9 | **0.78** ← Alert |
| Person picks up | 120s | 50px | 0.9 | 0.42 → Reset timer |

### 5.2 Alert Criteria

**All conditions must be true**:
1. `time_stationary >= T_persist` (default 120s)
2. `nearest_person_dist >= D_person` (default 100px)
3. `person_in_proximity == False` (no one claimed it in T_ownership window)
4. `abandonment_score >= alert_threshold` (default 0.65)

**Actions on Alert**:
1. Log alert to SQLite with snapshot
2. Add to active alerts list
3. Trigger web UI notification
4. Ring buffer begins retention window

---

## 6. Proximity & Ownership Detection

### 6.1 Nearest Person Distance

**Computation**:
```python
for person_track in person_tracks:
    dist = euclidean_distance(item_centroid, person_centroid)
    min_dist = min(min_dist, dist)
```

**Distance Metric**: Pixel Euclidean distance (not calibrated to meters at detection stage).

### 6.2 Ownership Claim

**Detection**:
```python
def bbox_overlap(box1, box2, threshold=0.1):
    iou = compute_iou(box1, box2)
    return iou > threshold
```

**Logic**:
- If person bbox overlaps with item bbox → "placement event detected"
- Reset stationarity timer (person is handling it)
- If person remains within `D_person` for `T_ownership` seconds → "owned"
  - Mark alert (if any) as "confirmed_owned"
  - Don't create new alerts for this item while person is present

---

## 7. Ring Buffer & Video Storage

### 7.1 Encrypted Ring Buffer

**Design**:
- Circular deque of frames (max 30 minutes at 10 FPS = 18,000 frames)
- Each frame stored as numpy array (BGR, uint8)
- Encryption applied at rest (not per-frame, but optional stream encryption)

**Key Management**:
- AES-256 key auto-generated on first run
- Stored in `configs/keystore` (mode 0o600)
- No key rotation (can be added later)

### 7.2 Clip Extraction

**On Escalation**:
```python
clip_path = ringbuffer.dump_clip(
    output_path=f"clips/escalated_{alert_id}_{timestamp}.mp4",
    start_sec=120,  # Extract last 2 minutes
    end_sec=0,      # Until now
    blur_faces=True  # Privacy mask
)
```

**Compression**:
- Codec: H.264 (mp4v)
- Quality: 85% JPEG compression per frame
- Target FPS: 10 FPS (for storage efficiency)

**Storage**:
- Typical size: ~2 MB per minute (at 720p, 10 FPS)
- 2-hour buffer = ~240 MB
- Auto-delete clips older than 72 hours (configurable)

---

## 8. Database Schema (SQLite)

### 8.1 Alerts Table

```sql
CREATE TABLE alerts (
    alert_id INTEGER PRIMARY KEY,
    track_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,  -- e.g., "suitcase"
    snapshot_path TEXT,         -- saved image
    time_detected TEXT NOT NULL,  -- ISO8601 timestamp
    time_stationary_secs INTEGER NOT NULL,
    nearest_person_distance_px INTEGER,
    confidence_score REAL NOT NULL,  -- [0, 1]
    abandonment_score REAL NOT NULL,  -- [0, 1]
    status TEXT NOT NULL,  -- active | confirmed_owned | false_alarm | escalated
    escalation_clip_path TEXT,  -- path to dumped video clip
    operator_comment TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
```

### 8.2 Query Examples

```sql
-- Active alerts
SELECT * FROM alerts WHERE status = 'active' ORDER BY created_at DESC LIMIT 20;

-- Operator actions
SELECT * FROM alerts WHERE status IN ('confirmed_owned', 'false_alarm') 
  AND created_at > datetime('now', '-7 days');

-- False positive rate
SELECT 
  COUNT(*) as false_alarms,
  CAST(COUNT(*) AS FLOAT) / (SELECT COUNT(*) FROM alerts) * 100 as percentage
FROM alerts WHERE status = 'false_alarm';
```

---

## 9. Web UI Architecture

### 9.1 Flask Backend

**Routes**:
- `GET /` - Serve index.html
- `GET /api/video_feed` - MJPEG stream (continuous)
- `GET /api/alerts` - List alerts (JSON)
- `POST /api/alerts/<id>/action` - Operator action
- `GET /api/stats` - System metrics

**Threading**:
- Camera input runs in background thread
- Flask handles UI requests in main thread
- Shared state (frame buffer, alerts) protected by locks

### 9.2 Frontend (HTML/JS)

**Components**:
- **Live Video**: `<img src="/api/video_feed">` for MJPEG
- **Alert List**: Fetches `/api/alerts` every 2 seconds
- **Modal Dialog**: Operator comment + action confirmation
- **Stats Panel**: Real-time metrics (frame count, buffer duration)

**Responsive Design**: Mobile-friendly (CSS grid)

---

## 10. Privacy & Security

### 10.1 Face Blurring

**When Applied**:
- Saved snapshots (alert images)
- Dumped video clips (escalation)

**Method**:
```python
def blur_faces_in_frame(frame, detections, blur_kernel=31):
    for det in detections:
        if det['class_name'] == 'person':
            # Blur upper half of person bbox (face region)
            x1, y1, x2, y2 = det['bbox']
            y_mid = y1 + int((y2 - y1) * 0.4)
            region = frame[y1:y_mid, x1:x2]
            frame[y1:y_mid, x1:x2] = cv2.GaussianBlur(region, (31, 31), 0)
    return frame
```

### 10.2 Encryption

**Ring Buffer Encryption**:
- Key: AES-256 random bytes
- Storage: `configs/keystore` (local, mode 0o600)
- Optional extension: encrypt individual clips with operator-specific keys

### 10.3 Data Retention

**Default Policy**:
- Ring buffer: 30 minutes (rolling, automatic discard)
- Saved clips: 72 hours (then auto-delete)
- Alerts: Kept indefinitely (audit trail)
- Snapshots: 30 days (optional cleanup script)

---

## 11. Performance Considerations

### 11.1 Bottlenecks

| Component | Typical Latency | Impact |
|-----------|-----------------|--------|
| YOLOv8 inference | 80–150 ms | Detection accuracy |
| DeepSORT feature extraction | 20–40 ms | Tracking stability |
| Stationarity computation | 1–2 ms | Negligible |
| Alert scoring | 0.5–1 ms | Negligible |
| Frame writing (ring buffer) | 5–10 ms | Cumulative |

**Total per-frame**: ~100–150 ms (CPU), ~20–40 ms (GPU)

### 11.2 Optimization Strategies

1. **GPU Acceleration**: Use CUDA for YOLOv8 (5–8x speedup)
2. **Frame Skipping**: Process every 2nd or 3rd frame (reduce by 50–66%)
3. **Lower Resolution**: 640×480 instead of 1280×720 (3–4x faster)
4. **ONNX Export**: YOLOv8 → ONNX Runtime (1.5–2x faster)
5. **Batch Processing**: Queue frames and process multiple at once

### 11.3 Scalability

**Single-Stream Deployment**:
- CPU: 8–12 FPS
- GPU: 25–50 FPS

**Multi-Stream (4 cameras)**:
- GPU server (RTX3080): 1 FPS per stream × 4 = 4 FPS aggregate
- Requires frame queue management and multi-threading
- Future: Distributed architecture with edge processors

---

## 12. Testing Strategy

### 12.1 Unit Tests

**Test Files**: `app/tests/test_core.py`

**Coverage**:
- **Detector**: Load model, infer on dummy frame, verify output format
- **Stationarity**: Stationary vs. moving object, timer accumulation
- **Alert Logic**: Scoring formula, threshold triggers, status updates
- **Utils**: Bbox IoU, distance metrics, centers

### 12.2 Integration Tests

**Scenario 1: Simulated Abandoned Item**
1. Create dummy video: moving item → stops → stationary for 15s
2. Expected: Alert created at T=10s (demo mode) with correct score
3. Verify: SQLite entry, snapshot saved, active alert in memory

**Scenario 2: Operator Actions**
1. Create alert
2. Operator clicks "Confirm Owned"
3. Expected: Status updated to "confirmed_owned", not re-alerted

**Scenario 3: Ring Buffer & Escalation**
1. Simulate 2-minute video
2. Trigger alert at T=90s
3. Operator escalates
4. Expected: Clip dumped, faces blurred, file size reasonable

### 12.3 Performance Tests

**Metrics**:
- Average frame latency (ms)
- Memory usage (MB)
- Disk usage (MB/hour)

**Targets**:
- Latency: < 200 ms/frame (CPU), < 50 ms/frame (GPU)
- Memory: < 500 MB
- Disk: < 100 MB/hour (ring buffer + logs)

---

## 13. Deployment & Operations

### 13.1 Local Deployment

```bash
python app/main_with_ui.py --camera 0 --config configs/config.yaml
```

### 13.2 Docker Deployment

```bash
docker build -t alds:latest .
docker run -p 8080:8080 -v $(pwd)/clips:/app/clips alds:latest
```

### 13.3 Production Hardening

1. **SSL/TLS**: Use nginx reverse proxy with self-signed or CA certificates
2. **Authentication**: Add basic auth or OAuth2 for UI access
3. **Rate Limiting**: Limit API requests per IP
4. **Logging**: Aggregate logs (ELK stack, Splunk)
5. **Monitoring**: Alerts on detection rate drop, latency spikes
6. **Backups**: Daily snapshot of alerts.db to cloud storage

### 13.4 Configuration for Airport Deployment

```yaml
# Production config (example)
app:
  debug: false
  log_level: INFO

detector:
  model_path: yolov8m.pt  # Medium model for accuracy
  device: cuda
  confidence_threshold: 0.50

abandonment:
  T_persist: 120
  D_person: 100
  alert_threshold: 0.70

ringbuffer:
  max_duration_minutes: 60
  retention_hours: 168  # 1 week

privacy:
  blur_faces: true
  gdpr_compliant: true
```

---

## 14. Future Enhancements

### 14.1 Short-Term (v1.1)

- [ ] Custom model fine-tuning on airport-specific data
- [ ] Multi-camera cross-tracking (tracking items moving between cameras)
- [ ] Slack/Email notifications for operators
- [ ] Dashboard: operator metrics (response time, false positive rate)

### 14.2 Medium-Term (v2.0)

- [ ] TensorRT export for edge GPUs
- [ ] Federated learning: privacy-preserving model updates
- [ ] Gait recognition: distinguish frequent vs. suspicious people
- [ ] Zone-specific alerting (critical zones: check-in, boarding gates)

### 14.3 Long-Term (v3.0)

- [ ] Behavior anomaly detection (unusual placement patterns)
- [ ] Thermal imaging integration (detect temperature changes)
- [ ] Multi-modal reasoning: combine video + metadata (flight info, security logs)
- [ ] Adversarial robustness: defense against spoofing/evasion

---

## 15. References

### Papers & Resources

- **YOLOv8**: https://github.com/ultralytics/ultralytics
- **DeepSORT**: Wojke et al., "Simple Online and Realtime Tracking with a Deep Association Metric"
- **COCO Dataset**: https://cocodataset.org/

### Benchmarks

- **Airport Security Datasets**: i-LIDS, PETS, D3-Net Benchmark (requires institutional access)
- **Public Benchmarks**: CVPR, ICCV, ECCV papers on abandoned object detection

---

**Document Version**: 1.0  
**Last Updated**: January 2024  
**Author**: AI Engineering Team  
**Status**: Production-Ready
