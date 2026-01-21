# Enhanced main entry point with Flask web UI integration
import sys
from pathlib import Path

# Add project root to path for imports
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import cv2
import numpy as np
import yaml
import logging
import argparse
from datetime import datetime
import threading
import time

from app.detector import Detector
from app.tracker import Tracker
from app.stationarity import StationarityAnalyzer
from app.alert_engine import AlertEngine
from app.ringbuffer import EncryptedRingBuffer
from app.ui import create_ui_app
from app.utils import get_bbox_center, euclidean_distance, blur_faces_in_frame, draw_bbox, bbox_overlap

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/app.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


class AbandonedLuggageDetector:
    """
    Main pipeline: reads frames, detects, tracks, scores abandonment, alerts.
    Thread-safe for concurrent web UI access.
    """

    def __init__(self, config: dict, camera_start_time: float = None):
        self.config = config
        self.camera_start_time = camera_start_time or time.time()
        self.detector = Detector(config)
        self.tracker = Tracker(config)
        self.stationarity = StationarityAnalyzer(config)
        self.alert_engine = AlertEngine(config, camera_start_time=self.camera_start_time)
        self.ringbuffer = EncryptedRingBuffer(config)

        self.frame_count = 0
        self.last_frame = None
        self.last_frame_lock = threading.Lock()
        self.running = True

        # Person track IDs (for proximity checks)
        self.person_tracks = {}

        logger.info("AbandonedLuggageDetector initialized")

    def process_frame(self, frame: np.ndarray, timestamp: float) -> tuple:
        """
        Process single frame through full pipeline.
        Returns: (annotated_frame, frame_data_dict)
        Thread-safe.
        """
        self.frame_count += 1

        # Detect objects
        detections = self.detector.detect(frame)
        
        # Log detections every 10 frames for debugging
        if self.frame_count % 10 == 0 and len(detections) > 0:
            items_detected = [d['class_name'] for d in detections if d['class_name'] != 'person']
            people_detected = len([d for d in detections if d['class_name'] == 'person'])
            logger.info(f"Frame {self.frame_count}: {len(detections)} total detections | "
                       f"People: {people_detected} | Items: {items_detected}")

        # Update tracker
        tracks = self.tracker.update(detections, frame, timestamp)

        # Separate people and objects
        person_tracks = {}
        item_tracks = {}

        for track_id, track in tracks.items():
            if track.class_name == "person":
                person_tracks[track_id] = track
            else:
                item_tracks[track_id] = track

        # Log person tracking every 30 frames
        if self.frame_count % 30 == 0:
            logger.debug(f"Frame {self.frame_count}: {len(person_tracks)} people, {len(item_tracks)} items")

        # Analyze stationarity and check abandonment
        alerts_created = []

        for item_id, item_track in item_tracks.items():
            # Analyze stationarity
            stat_data = self.stationarity.analyze(item_id, item_track.centroid_history, timestamp)

            # Find nearest person and check proximity
            min_dist = float('inf')
            person_in_proximity = False

            for person_id, person_track in person_tracks.items():
                dist = euclidean_distance(item_track.centroid, person_track.centroid)
                if dist < min_dist:
                    min_dist = dist

                # Check overlap (placement event)
                if bbox_overlap(item_track.bbox, person_track.bbox, threshold=0.1):
                    person_in_proximity = True
                    self.stationarity.reset_timer(item_id)

            # If no person detected, use D_person as distance (effectively "far away")
            if min_dist == float('inf'):
                min_dist = self.config.get("abandonment", {}).get("D_person", 100)
                logger.debug(f"Frame {self.frame_count}: Item {item_id} ({item_track.class_name}) - NO person in frame, "
                           f"using default D_person={min_dist}px")

            # Check abandonment criteria
            alert_data = self.alert_engine.check_abandonment(
                track_id=item_id,
                class_name=item_track.class_name,
                time_stationary=stat_data['seconds_stationary'],
                nearest_person_dist=min_dist,
                detection_confidence=item_track.confidence,
                person_in_proximity=person_in_proximity
            )

            if alert_data:
                # Save snapshot
                snap_path = self._save_snapshot(frame, item_track.bbox, item_id)
                alert_id = self.alert_engine.create_alert(alert_data, snap_path)
                alerts_created.append(alert_id)

        # Add frames to ring buffer
        if self.frame_count % max(1, int(30 / self.ringbuffer.target_fps)) == 0:
            self.ringbuffer.add_frame(frame, timestamp)

        # Annotate frame
        annotated = self._annotate_frame(frame, person_tracks, item_tracks, 
                                         self.alert_engine.get_active_alerts())

        # Store last frame (thread-safe)
        with self.last_frame_lock:
            self.last_frame = annotated.copy()

        return annotated, {
            'frame_count': self.frame_count,
            'detections': len(detections),
            'tracks': len(tracks),
            'alerts_active': len(self.alert_engine.get_active_alerts()),
            'alerts_created': alerts_created,
        }

    def _annotate_frame(self, frame: np.ndarray, person_tracks: dict, item_tracks: dict, 
                        active_alerts: list) -> np.ndarray:
        """Annotate frame with bboxes, IDs, and alert indicators."""
        annotated = frame.copy()
        ui_config = self.config.get("ui", {})

        person_color = tuple(ui_config.get("annotation_color_person", [0, 255, 0]))
        item_color = tuple(ui_config.get("annotation_color_item", [0, 0, 255]))
        abandoned_color = tuple(ui_config.get("annotation_color_abandoned", [0, 165, 255]))
        thickness = ui_config.get("thickness", 2)

        alert_ids = {a.track_id for a in active_alerts}

        # Draw person bboxes
        for pid, person_track in person_tracks.items():
            x1, y1, x2, y2 = person_track.bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), person_color, thickness)
            cv2.putText(annotated, f"P{pid}", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, person_color, 2)

        # Draw item bboxes
        for iid, item_track in item_tracks.items():
            x1, y1, x2, y2 = item_track.bbox
            color = abandoned_color if iid in alert_ids else item_color
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
            label = f"{item_track.class_name[:3].upper()}{iid}"
            if iid in alert_ids:
                label += " [!]"
            cv2.putText(annotated, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Draw statistics
        y_pos = 30
        cv2.putText(annotated, f"Frame: {self.frame_count}", (10, y_pos), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated, f"People: {len(person_tracks)}", (10, y_pos + 25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated, f"Items: {len(item_tracks)}", (10, y_pos + 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(annotated, f"Alerts: {len(active_alerts)}", (10, y_pos + 75), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, abandoned_color, 2)

        return annotated

    def _save_snapshot(self, frame: np.ndarray, bbox: tuple, track_id: int) -> str:
        """Save a snapshot of the alert region."""
        Path("snapshots").mkdir(exist_ok=True)
        x1, y1, x2, y2 = bbox
        crop = frame[max(0, y1):y2, max(0, x1):x2]

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        snap_path = f"snapshots/alert_{track_id}_{timestamp}.jpg"
        cv2.imwrite(snap_path, crop)
        return snap_path

    def get_current_frame(self) -> np.ndarray:
        """Return last processed annotated frame (thread-safe)."""
        with self.last_frame_lock:
            return self.last_frame.copy() if self.last_frame is not None else None

    def run_from_camera(self, camera_source: str = "0", verbose: bool = False):
        """
        Run detection pipeline from camera or RTSP source in background thread.
        Args:
            camera_source: "0" for webcam or RTSP URL
            verbose: print frame-by-frame stats
        """
        def camera_thread():
            if camera_source.isdigit():
                cap = cv2.VideoCapture(int(camera_source))
            else:
                cap = cv2.VideoCapture(camera_source)

            if not cap.isOpened():
                logger.error(f"Failed to open camera: {camera_source}")
                self.running = False
                return

            logger.info(f"✓ Camera opened: {camera_source}")
            fps_target = self.config.get("camera", {}).get("fps", 30)
            frame_time = 1.0 / fps_target
            start_time = time.time()
            last_frame_time = start_time
            frame_jump_count = 0
            frame_jump_threshold = 0.1  # 100ms is max acceptable gap

            try:
                while self.running:
                    ret, frame = cap.read()
                    if not ret:
                        logger.warning("Failed to read frame; restarting camera...")
                        cap.release()
                        cap = cv2.VideoCapture(camera_source if not camera_source.isdigit() 
                                               else int(camera_source))
                        continue

                    timestamp = time.time() - start_time
                    
                    # Detect frame jumps (gaps larger than expected)
                    time_gap = timestamp - last_frame_time
                    if time_gap > frame_jump_threshold and self.frame_count > 0:
                        frame_jump_count += 1
                        if frame_jump_count <= 5:  # Log first 5 jumps
                            logger.warning(f"⚠ Frame jump detected: gap={time_gap:.3f}s (expected {frame_time:.3f}s) - continuing anyway")
                    
                    last_frame_time = timestamp
                    frame = cv2.resize(frame, (1280, 720))

                    annotated, data = self.process_frame(frame, timestamp)

                    if verbose and self.frame_count % 30 == 0:
                        logger.info(f"Frame {data['frame_count']}: "
                                    f"detections={data['detections']}, tracks={data['tracks']}, "
                                    f"alerts={data['alerts_active']} | frame_jumps={frame_jump_count}")

                    # Simulate real-time
                    elapsed = time.time() - start_time
                    sleep_time = max(0, frame_time - (elapsed - timestamp))
                    time.sleep(sleep_time)

            except KeyboardInterrupt:
                logger.info("Camera thread interrupted")
            finally:
                cap.release()
                logger.info(f"✓ Camera released (processed {self.frame_count} frames, {frame_jump_count} jumps)")

        thread = threading.Thread(target=camera_thread, daemon=True)
        thread.start()
        logger.info("Camera thread started in background")


def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Abandoned Luggage Detection System")
    parser.add_argument("--camera", default="0", help="Camera source (0 for webcam or RTSP URL)")
    parser.add_argument("--config", default="configs/config.yaml", help="Config file path")
    parser.add_argument("--web-port", type=int, default=5001, help="Web UI port")
    parser.add_argument("--verbose", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    # Ensure logs directory exists
    Path("logs").mkdir(exist_ok=True)

    config = load_config(args.config)
    camera_start_time = time.time()
    detector = AbandonedLuggageDetector(config, camera_start_time=camera_start_time)

    # Start camera in background thread
    detector.run_from_camera(args.camera, verbose=args.verbose)

    # Create and run Flask app
    app = create_ui_app(detector, detector.alert_engine, detector.ringbuffer, config)

    logger.info(f"Starting web UI on http://localhost:{args.web_port}")
    try:
        app.run(host="0.0.0.0", port=args.web_port, debug=False, threaded=True)
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        detector.running = False
        sys.exit(0)


if __name__ == "__main__":
    main()
