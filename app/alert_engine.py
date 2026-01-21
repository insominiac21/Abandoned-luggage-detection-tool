# Alert engine: scoring, triggering, persistence to JSON, and operator actions
import logging
from typing import Dict, List, Any, Optional
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import json
from pathlib import Path
import glob
import time

logger = logging.getLogger(__name__)


@dataclass
class Alert:
    """Alert record."""
    alert_id: int
    track_id: int
    class_name: str
    snapshot_path: str
    time_detected: str
    time_stationary_secs: int
    nearest_person_distance_px: int
    confidence_score: float
    abandonment_score: float
    status: str  # 'active', 'confirmed_owned', 'false_alarm', 'escalated'
    escalation_clip_path: Optional[str] = None
    operator_comment: str = ""
    created_at: str = ""
    updated_at: str = ""


class AlertEngine:
    """
    Scoring and alert management system.
    Creates alerts based on abandonment criteria and persists to JSON files with camera start timestamps.
    """

    def __init__(self, config: Dict[str, Any], camera_start_time: float = None):
        """
        Initialize alert engine with JSON storage.
        Args:
            config: config dict with 'alert_engine' and 'abandonment' keys
            camera_start_time: timestamp when camera started (in seconds since epoch)
        """
        self.config = config
        self.alert_config = config.get("alert_engine", {})
        self.abandon_config = config.get("abandonment", {})

        # JSON storage directory
        self.alerts_dir = Path(self.alert_config.get("alerts_dir", "alerts"))
        self.alerts_dir.mkdir(exist_ok=True, parents=True)
        
        # Camera start time - reference point for all timestamps
        self.camera_start_time = camera_start_time or time.time()
        self.camera_start_datetime = datetime.fromtimestamp(self.camera_start_time).isoformat()
        
        self.max_alerts = self.alert_config.get("max_alerts", 500)
        self.alert_threshold = self.abandon_config.get("alert_threshold", 0.65)

        self.T_persist = self.abandon_config.get("T_persist_demo" if self.abandon_config.get("demo_mode") else "T_persist", 120)
        self.T_ownership = self.abandon_config.get("T_ownership", 60)
        self.D_person = self.abandon_config.get("D_person", 100)

        self.distance_weight = self.abandon_config.get("distance_weight", 0.3)
        self.stationarity_weight = self.abandon_config.get("stationarity_weight", 0.4)
        self.confidence_weight = self.abandon_config.get("confidence_weight", 0.3)

        self.active_alerts: Dict[int, Alert] = {}
        self.alert_counter = 0

        logger.info(f"AlertEngine initialized: alerts_dir={self.alerts_dir}, camera_start={self.camera_start_datetime}")

    def _init_db(self):
        """Initialize JSON storage directory."""
        self.alerts_dir.mkdir(exist_ok=True, parents=True)
        logger.info(f"Alerts directory ready: {self.alerts_dir.absolute()}")

    def compute_abandonment_score(self, time_stationary: float, nearest_person_dist: float, 
                                  detection_confidence: float, zone_risk: float = 0.5) -> float:
        """
        Compute abandonment confidence score as weighted sum.
        Args:
            time_stationary: seconds stationary (normalized to [0, 1] by T_persist)
            nearest_person_dist: pixel distance to nearest person
            detection_confidence: model confidence [0, 1]
            zone_risk: zone risk multiplier [0, 1]
        Returns:
            score in [0, 1]
        """
        # Normalize time_stationary: score increases toward 1 as time approaches T_persist
        time_score = min(1.0, time_stationary / max(self.T_persist, 1.0))

        # Distance score: higher if person is far away
        # Normalize to [0, 1]: 1 if dist > D_person, 0 if dist ≈ 0
        dist_score = min(1.0, max(0.0, (nearest_person_dist - 50) / max(self.D_person, 1.0)))

        # Weighted sum
        score = (self.stationarity_weight * time_score +
                 self.distance_weight * dist_score +
                 self.confidence_weight * detection_confidence)

        return min(1.0, score * zone_risk)

    def check_abandonment(self, track_id: int, class_name: str, time_stationary: float,
                          nearest_person_dist: float, detection_confidence: float,
                          person_in_proximity: bool) -> Optional[Dict[str, Any]]:
        """
        Check if object meets abandonment criteria and create alert if needed.
        Args:
            track_id: object track ID
            class_name: class name (suitcase, backpack, etc.)
            time_stationary: seconds object has been stationary
            nearest_person_dist: pixel distance to nearest person
            detection_confidence: model confidence
            person_in_proximity: whether a person is within T_ownership
        Returns:
            alert dict if triggered, else None
        """
        score = self.compute_abandonment_score(time_stationary, nearest_person_dist, detection_confidence)

        # Log every 5 seconds for items that might trigger
        if time_stationary % 5 < 0.1:  # Approximately every 5 seconds
            logger.info(
                f"Track {track_id} ({class_name}): time={time_stationary:.1f}s (need {self.T_persist}s) | "
                f"dist={nearest_person_dist:.0f}px (need >{self.D_person}) | "
                f"person_near={person_in_proximity} | score={score:.3f} (need {self.alert_threshold})"
            )

        # Criteria: time threshold met, person far away, and score above threshold
        if (time_stationary >= self.T_persist and 
            nearest_person_dist >= self.D_person and 
            not person_in_proximity and
            score >= self.alert_threshold):
            
            logger.info(f"✓✓✓ ALERT TRIGGERED ✓✓✓: {class_name} (ID:{track_id}) | score={score:.3f} | time={time_stationary:.1f}s | dist={nearest_person_dist:.0f}px")
            return {
                "track_id": track_id,
                "class_name": class_name,
                "time_stationary": time_stationary,
                "nearest_person_dist": nearest_person_dist,
                "detection_confidence": detection_confidence,
                "abandonment_score": score,
            }
        return None

    def create_alert(self, alert_data: Dict[str, Any], snapshot_path: str = None) -> int:
        """
        Create and persist a new alert as JSON file.
        Args:
            alert_data: dict from check_abandonment()
            snapshot_path: path to saved snapshot image
        Returns:
            alert_id
        """
        self.alert_counter += 1
        alert_id = self.alert_counter
        now = datetime.utcnow().isoformat()
        
        # Calculate elapsed time from camera start
        elapsed_from_start = datetime.utcnow().timestamp() - self.camera_start_time

        try:
            alert = Alert(
                alert_id=alert_id,
                track_id=alert_data["track_id"],
                class_name=alert_data["class_name"],
                snapshot_path=snapshot_path or "",
                time_detected=now,
                time_stationary_secs=int(alert_data["time_stationary"]),
                nearest_person_distance_px=int(alert_data["nearest_person_dist"]),
                confidence_score=alert_data["detection_confidence"],
                abandonment_score=alert_data["abandonment_score"],
                status="active",
                created_at=now,
                updated_at=now
            )

            # Create JSON file with timestamp from camera start
            alert_dict = asdict(alert)
            alert_dict["camera_start_time"] = self.camera_start_datetime
            alert_dict["seconds_from_camera_start"] = round(elapsed_from_start, 2)
            
            filename = f"{self.alerts_dir}/alert_{alert_id:05d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(filename, 'w') as f:
                json.dump(alert_dict, f, indent=2)

            self.active_alerts[alert_id] = alert
            logger.info(f"Alert {alert_id} saved to {filename}")
            return alert_id
        except Exception as e:
            logger.error(f"Failed to create alert: {e}")
            return -1

    def update_alert_status(self, alert_id: int, status: str, clip_path: str = None, comment: str = ""):
        """
        Update alert status (confirmed, false alarm, escalated).
        Saves updated alert as new JSON file.
        Args:
            alert_id: alert ID
            status: new status
            clip_path: escalation clip path (if applicable)
            comment: operator comment
        """
        now = datetime.utcnow().isoformat()
        try:
            if alert_id in self.active_alerts:
                alert = self.active_alerts[alert_id]
                alert.status = status
                if clip_path:
                    alert.escalation_clip_path = clip_path
                alert.operator_comment = comment
                alert.updated_at = now
                
                # Save updated alert to JSON
                alert_dict = asdict(alert)
                elapsed_from_start = datetime.utcnow().timestamp() - self.camera_start_time
                alert_dict["camera_start_time"] = self.camera_start_datetime
                alert_dict["seconds_from_camera_start"] = round(elapsed_from_start, 2)
                
                filename = f"{self.alerts_dir}/alert_{alert_id:05d}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_updated.json"
                with open(filename, 'w') as f:
                    json.dump(alert_dict, f, indent=2)
                
                logger.info(f"Alert {alert_id} updated to status: {status}, saved to {filename}")
        except Exception as e:
            logger.error(f"Failed to update alert: {e}")

    def get_active_alerts(self) -> List[Alert]:
        """Return all active alerts."""
        return [a for a in self.active_alerts.values() if a.status == "active"]

    def get_all_alerts(self, limit: int = 100) -> List[Alert]:
        """Fetch alerts from JSON files in descending order by creation time."""
        try:
            json_files = sorted(glob.glob(str(self.alerts_dir / "alert_*.json")), reverse=True)[:limit]
            alerts = []
            
            for json_file in json_files:
                try:
                    with open(json_file, 'r') as f:
                        data = json.load(f)
                        # Convert dict back to Alert object
                        alert = Alert(
                            alert_id=data["alert_id"],
                            track_id=data["track_id"],
                            class_name=data["class_name"],
                            snapshot_path=data["snapshot_path"],
                            time_detected=data["time_detected"],
                            time_stationary_secs=data["time_stationary_secs"],
                            nearest_person_distance_px=data["nearest_person_distance_px"],
                            confidence_score=data["confidence_score"],
                            abandonment_score=data["abandonment_score"],
                            status=data["status"],
                            escalation_clip_path=data.get("escalation_clip_path"),
                            operator_comment=data.get("operator_comment", ""),
                            created_at=data["created_at"],
                            updated_at=data["updated_at"]
                        )
                        alerts.append(alert)
                except Exception as e:
                    logger.warning(f"Failed to read alert file {json_file}: {e}")
            
            return alerts
        except Exception as e:
            logger.error(f"Failed to fetch alerts: {e}")
            return []

    def get_alert_by_id(self, alert_id: int) -> Optional[Alert]:
        """Fetch a specific alert by ID from active alerts or JSON files."""
        if alert_id in self.active_alerts:
            return self.active_alerts[alert_id]
        
        try:
            # Search for alert JSON file
            json_files = glob.glob(str(self.alerts_dir / f"alert_{alert_id:05d}_*.json"))
            if json_files:
                with open(json_files[0], 'r') as f:
                    data = json.load(f)
                    alert = Alert(
                        alert_id=data["alert_id"],
                        track_id=data["track_id"],
                        class_name=data["class_name"],
                        snapshot_path=data["snapshot_path"],
                        time_detected=data["time_detected"],
                        time_stationary_secs=data["time_stationary_secs"],
                        nearest_person_distance_px=data["nearest_person_distance_px"],
                        confidence_score=data["confidence_score"],
                        abandonment_score=data["abandonment_score"],
                        status=data["status"],
                        escalation_clip_path=data.get("escalation_clip_path"),
                        operator_comment=data.get("operator_comment", ""),
                        created_at=data["created_at"],
                        updated_at=data["updated_at"]
                    )
                    return alert
        except Exception as e:
            logger.error(f"Failed to fetch alert {alert_id}: {e}")
        
        return None
