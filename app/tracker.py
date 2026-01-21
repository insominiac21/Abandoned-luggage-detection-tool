# Object tracking wrapper: maintains track identity across frames using centroid matching
from typing import Dict, List, Tuple, Any
import numpy as np
import logging
from collections import deque
from app.utils import get_bbox_center, euclidean_distance

logger = logging.getLogger(__name__)


class TrackState:
    """State for a single tracked object across frames."""

    def __init__(self, track_id: int, class_name: str, bbox: Tuple[int, int, int, int], 
                 confidence: float, timestamp: float):
        self.track_id = track_id
        self.class_name = class_name
        self.bbox = bbox
        self.confidence = confidence
        self.timestamp = timestamp
        self.centroid = get_bbox_center(bbox)
        self.centroid_history = deque([(self.centroid, timestamp)], maxlen=150)
        self.age = 0
        self.consecutive_detections = 1
        self.last_detection_time = timestamp

    def update(self, bbox: Tuple[int, int, int, int], confidence: float, timestamp: float):
        """Update track with new detection."""
        self.bbox = bbox
        self.confidence = confidence
        self.centroid = get_bbox_center(bbox)
        self.centroid_history.append((self.centroid, timestamp))
        self.consecutive_detections += 1
        self.last_detection_time = timestamp

    def age_by_one(self):
        """Increment age when no detection occurs."""
        self.age += 1
        self.consecutive_detections = 0


class Tracker:
    """
    Multi-object tracker using centroid-based association.
    Maintains track state including centroid history for stationarity analysis.
    Python 3.12 compatible (no deprecated dependencies).
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize tracker.
        Args:
            config: config dict with 'tracker' key
        """
        self.config = config.get("tracker", {})
        self.max_age = self.config.get("max_age", 30)
        self.n_init = self.config.get("n_init", 3)
        self.min_confidence = self.config.get("min_confidence", 0.3)
        self.max_distance = self.config.get("max_distance", 100)  # Max pixels between centroids

        self.tracks: Dict[int, TrackState] = {}
        self.next_track_id = 1
        self.frame_count = 0

        logger.info(f"Tracker initialized: max_age={self.max_age}, n_init={self.n_init}, max_distance={self.max_distance}px")

    def update(self, detections: List[Dict[str, Any]], frame: np.ndarray, 
               timestamp: float) -> Dict[int, TrackState]:
        """
        Update tracker with detections from current frame using centroid matching.
        Args:
            detections: list of detection dicts from detector
            frame: current frame (unused in centroid tracking but kept for compatibility)
            timestamp: current frame timestamp (seconds)
        Returns:
            dict of track_id -> TrackState for confirmed tracks
        """
        self.frame_count += 1

        # Centroid-based association: match detections to existing tracks
        current_ids = set()
        updated_tracks = {}
        matched_detections = set()

        # Try to match each existing track with a detection
        for track_id, track in list(self.tracks.items()):
            best_match = None
            best_distance = self.max_distance
            best_idx = -1

            # Find closest detection (by centroid distance)
            for idx, det in enumerate(detections):
                if det["confidence"] < self.min_confidence or idx in matched_detections:
                    continue

                det_centroid = get_bbox_center(det["bbox"])
                distance = euclidean_distance(track.centroid, det_centroid)

                if distance < best_distance:
                    best_distance = distance
                    best_match = det
                    best_idx = idx

            if best_match is not None:
                # Update existing track with matched detection
                x1, y1, x2, y2 = best_match["bbox"]
                track.update((x1, y1, x2, y2), best_match["confidence"], timestamp)
                current_ids.add(track_id)
                matched_detections.add(best_idx)
                updated_tracks[track_id] = track
            else:
                # No match found for this track
                track.age_by_one()
                if track.age <= self.max_age:
                    current_ids.add(track_id)
                    updated_tracks[track_id] = track

        # Create new tracks for unmatched detections
        for idx, det in enumerate(detections):
            if idx not in matched_detections and det["confidence"] >= self.min_confidence:
                x1, y1, x2, y2 = det["bbox"]
                track_id = self.next_track_id
                self.next_track_id += 1

                self.tracks[track_id] = TrackState(
                    track_id=track_id,
                    class_name=det["class_name"],
                    bbox=(x1, y1, x2, y2),
                    confidence=det["confidence"],
                    timestamp=timestamp
                )
                current_ids.add(track_id)
                updated_tracks[track_id] = self.tracks[track_id]

        # Clean up old tracks
        dead_ids = set(self.tracks.keys()) - current_ids
        for dead_id in dead_ids:
            del self.tracks[dead_id]

        return updated_tracks

    def get_all_tracks(self) -> Dict[int, TrackState]:
        """Return all active tracks."""
        return self.tracks.copy()

    def get_track(self, track_id: int) -> TrackState:
        """Get a specific track by ID."""
        return self.tracks.get(track_id)
