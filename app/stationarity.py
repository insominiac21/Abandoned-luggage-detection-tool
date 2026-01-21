# Stationarity detection: compute object motion and flag stationary objects
from typing import Dict, Any, Tuple
import logging
from collections import deque
import numpy as np

logger = logging.getLogger(__name__)


class StationarityAnalyzer:
    """
    Analyzes object motion to detect stationarity.
    Tracks displacement over time windows and timers for alert triggering.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize analyzer.
        Args:
            config: config dict with 'stationarity' and 'abandonment' keys
        """
        self.station_config = config.get("stationarity", {})
        self.abandon_config = config.get("abandonment", {})

        self.window_size = self.station_config.get("window_size", 5)
        self.displacement_epsilon = self.station_config.get("displacement_epsilon", 10)
        self.demo_mode = self.abandon_config.get("demo_mode", False)

        # Timers per track_id
        self.stationary_timers: Dict[int, float] = {}  # track_id -> seconds_stationary
        self.displacement_history: Dict[int, deque] = {}  # track_id -> deque of displacements
        self._last_times: Dict[int, float] = {}  # track_id -> last analysis time

        logger.info(f"StationarityAnalyzer initialized: window={self.window_size}s, epsilon={self.displacement_epsilon}px")

    def analyze(self, track_id: int, centroid_history: deque, current_time: float) -> Dict[str, Any]:
        """
        Analyze stationarity for a track with error tolerance for frame jumps.
        Args:
            track_id: unique track identifier
            centroid_history: deque of (centroid, timestamp) tuples
            current_time: current frame timestamp (seconds)
        Returns:
            dict with keys:
                'is_stationary': bool
                'seconds_stationary': float
                'avg_displacement': float (pixels/second)
                'displacement_per_frame': float
        """
        if len(centroid_history) < 2:
            if track_id not in self.stationary_timers:
                self.stationary_timers[track_id] = 0.0
            return {
                'is_stationary': False,
                'seconds_stationary': 0.0,
                'avg_displacement': 0.0,
                'displacement_per_frame': 0.0,
            }

        centroid_list = list(centroid_history)
        oldest_centroid, oldest_time = centroid_list[0]
        newest_centroid, newest_time = centroid_list[-1]
        time_span = newest_time - oldest_time

        # Compute displacement over window with frame jump tolerance
        if time_span > 0:
            pixel_distance = np.sqrt((newest_centroid[0] - oldest_centroid[0]) ** 2 +
                                     (newest_centroid[1] - oldest_centroid[1]) ** 2)
            avg_displacement = pixel_distance / time_span
            displacement_per_frame = pixel_distance / max(len(centroid_list) - 1, 1)
            
            # Add 15% error tolerance for small frame jumps
            # If object is mostly still (within 15px + tolerance), consider stationary
            error_tolerance = self.displacement_epsilon * 0.15  # 15% buffer
            effective_threshold = self.displacement_epsilon + error_tolerance
        else:
            avg_displacement = 0.0
            displacement_per_frame = 0.0
            effective_threshold = self.displacement_epsilon

        # Check if stationary with tolerance
        is_stationary = displacement_per_frame < effective_threshold

        # Update stationary timer with frame jump tolerance
        if is_stationary:
            if track_id not in self.stationary_timers:
                self.stationary_timers[track_id] = 0.0
            # Handle frame jumps: detect and tolerate reasonable time deltas
            time_delta = current_time - self._get_last_time(track_id)
            # If time delta is reasonable (between 0.01s and 0.5s), use it; else use 0.033
            if 0.01 < time_delta < 0.5:
                self.stationary_timers[track_id] += time_delta
            else:
                self.stationary_timers[track_id] += 0.033  # Default 30fps frame
        else:
            self.stationary_timers[track_id] = 0.0

        self._set_last_time(track_id, current_time)

        return {
            'is_stationary': is_stationary,
            'seconds_stationary': self.stationary_timers[track_id],
            'avg_displacement': avg_displacement,
            'displacement_per_frame': displacement_per_frame,
        }

    def reset_timer(self, track_id: int):
        """Reset stationarity timer for a track (e.g., when person touches object)."""
        if track_id in self.stationary_timers:
            self.stationary_timers[track_id] = 0.0

    def get_stationary_time(self, track_id: int) -> float:
        """Get current stationary time for a track (seconds)."""
        return self.stationary_timers.get(track_id, 0.0)

    def _get_last_time(self, track_id: int) -> float:
        return self._last_times.get(track_id, 0.0)

    def _set_last_time(self, track_id: int, time: float):
        self._last_times[track_id] = time

    def cleanup_track(self, track_id: int):
        """Clean up state for a dead track."""
        self.stationary_timers.pop(track_id, None)
        self.displacement_history.pop(track_id, None)
        self._last_times.pop(track_id, None)
