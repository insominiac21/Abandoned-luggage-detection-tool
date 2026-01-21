# Flask web UI: live video stream, alerts, operator actions
from flask import Flask, render_template, jsonify, request, send_file
from flask_cors import CORS
import cv2
import logging
import io
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


def create_ui_app(detector, alert_engine, ringbuffer, config):
    """
    Create Flask app for web UI.
    Args:
        detector: AbandonedLuggageDetector instance
        alert_engine: AlertEngine instance
        ringbuffer: EncryptedRingBuffer instance
        config: config dict
    """
    app = Flask(__name__)
    CORS(app)

    # Configuration
    app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max upload

    @app.route("/")
    def index():
        """Home page."""
        return render_template("index.html", app_name=config.get("app", {}).get("name", "Abandoned Luggage Detector"))

    @app.route("/api/health")
    def health():
        """Health check endpoint."""
        return jsonify({"status": "ok", "timestamp": datetime.utcnow().isoformat()})

    @app.route("/api/video_feed")
    def video_feed():
        """MJPEG video stream."""
        def generate():
            while detector.running:
                frame = detector.get_current_frame()
                if frame is None:
                    continue

                # Compress frame
                ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ret:
                    continue

                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n'
                       b'Content-Length: ' + str(len(buffer)).encode() + b'\r\n\r\n' +
                       buffer.tobytes() + b'\r\n')

        return app.response_class(
            generate(),
            mimetype='multipart/x-mixed-replace; boundary=frame'
        )

    @app.route("/api/alerts", methods=["GET"])
    def get_alerts():
        """Fetch all alerts."""
        alerts = alert_engine.get_all_alerts(limit=request.args.get("limit", 50, type=int))
        return jsonify([
            {
                "alert_id": a.alert_id,
                "track_id": a.track_id,
                "class_name": a.class_name,
                "time_detected": a.time_detected,
                "time_stationary_secs": a.time_stationary_secs,
                "nearest_person_distance_px": a.nearest_person_distance_px,
                "confidence_score": round(a.confidence_score, 3),
                "abandonment_score": round(a.abandonment_score, 3),
                "status": a.status,
                "snapshot_path": a.snapshot_path,
            }
            for a in alerts
        ])

    @app.route("/api/alerts/<int:alert_id>", methods=["GET"])
    def get_alert(alert_id):
        """Fetch specific alert."""
        alert = alert_engine.get_alert_by_id(alert_id)
        if alert is None:
            return jsonify({"error": "Alert not found"}), 404

        return jsonify({
            "alert_id": alert.alert_id,
            "track_id": alert.track_id,
            "class_name": alert.class_name,
            "time_detected": alert.time_detected,
            "time_stationary_secs": alert.time_stationary_secs,
            "nearest_person_distance_px": alert.nearest_person_distance_px,
            "confidence_score": round(alert.confidence_score, 3),
            "abandonment_score": round(alert.abandonment_score, 3),
            "status": alert.status,
            "snapshot_path": alert.snapshot_path,
            "escalation_clip_path": alert.escalation_clip_path,
            "operator_comment": alert.operator_comment,
        })

    @app.route("/api/alerts/<int:alert_id>/action", methods=["POST"])
    def alert_action(alert_id):
        """Operator action on alert: confirm/false/escalate."""
        data = request.json
        action = data.get("action", "").lower()
        comment = data.get("comment", "")

        if action == "confirm_owned":
            alert_engine.update_alert_status(alert_id, "confirmed_owned", comment=comment)
            return jsonify({"status": "ok", "message": "Alert confirmed as owned"})

        elif action == "false_alarm":
            alert_engine.update_alert_status(alert_id, "false_alarm", comment=comment)
            return jsonify({"status": "ok", "message": "Alert marked as false alarm"})

        elif action == "escalate":
            # Dump clip from ring buffer
            clip_path = ringbuffer.dump_clip(
                output_path=f"clips/escalated_{alert_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4",
                start_sec=120,  # Last 2 minutes
                blur_faces=config.get("privacy", {}).get("blur_faces", True)
            )
            alert_engine.update_alert_status(alert_id, "escalated", clip_path=clip_path, comment=comment)
            return jsonify({
                "status": "ok", 
                "message": "Alert escalated",
                "clip_path": clip_path or ""
            })

        return jsonify({"status": "error", "message": "Invalid action"}), 400

    @app.route("/api/snapshots/<path:filename>")
    def get_snapshot(filename):
        """Serve snapshot image."""
        try:
            return send_file(f"snapshots/{filename}", mimetype="image/jpeg")
        except Exception as e:
            logger.error(f"Failed to serve snapshot: {e}")
            return jsonify({"error": "Snapshot not found"}), 404

    @app.route("/api/clips/<path:filename>")
    def get_clip(filename):
        """Serve clip video."""
        try:
            return send_file(f"clips/{filename}", mimetype="video/mp4")
        except Exception as e:
            logger.error(f"Failed to serve clip: {e}")
            return jsonify({"error": "Clip not found"}), 404

    @app.route("/api/stats")
    def get_stats():
        """Get system statistics."""
        buf_stats = ringbuffer.get_buffer_stats()
        return jsonify({
            "frame_count": detector.frame_count,
            "active_alerts": len(alert_engine.get_active_alerts()),
            "ring_buffer": {
                "num_frames": buf_stats["num_frames"],
                "duration_secs": buf_stats["duration_secs"],
                "max_duration_secs": buf_stats["max_duration_secs"],
            },
            "detector_info": detector.detector.get_model_info(),
            "timestamp": datetime.utcnow().isoformat(),
        })

    @app.errorhandler(404)
    def not_found(error):
        return jsonify({"error": "Not found"}), 404

    return app
