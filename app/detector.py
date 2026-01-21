# YOLOv8 detector wrapper: loads model, runs inference, maps classes
from ultralytics import YOLO
from typing import Dict, List, Tuple, Any
import numpy as np
import logging

logger = logging.getLogger(__name__)


class Detector:
    """
    YOLOv8-based object detector for people and luggage.
    Supports detection of: person, suitcase, backpack, handbag.
    """

    # COCO class name to our label mapping
    COCO_CLASS_MAPPING = {
        0: "person",      # person
        24: "backpack",   # backpack
        26: "handbag",    # handbag
        28: "suitcase",   # suitcase
    }

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize detector with YOLOv8 model.
        Args:
            config: config dict with 'detector' key containing model_path, device, etc.
        """
        self.config = config.get("detector", {})
        self.model_path = self.config.get("model_path", "yolov8n.pt")
        self.device = self.config.get("device", "cpu")
        self.conf_threshold = self.config.get("confidence_threshold", 0.45)
        self.iou_threshold = self.config.get("iou_threshold", 0.45)
        self.max_det = self.config.get("max_det", 1000)

        logger.info(f"Loading YOLOv8 model: {self.model_path} on device: {self.device}")
        try:
            self.model = YOLO(self.model_path)
            self.model.to(self.device)
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def detect(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """
        Run inference on a single frame.
        Args:
            frame: input image (BGR, numpy array)
        Returns:
            list of detection dicts:
                {
                    'bbox': (x1, y1, x2, y2),
                    'class_id': int,
                    'class_name': str,
                    'confidence': float,
                }
        """
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            max_det=self.max_det,
            verbose=False
        )

        detections = []
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = self.COCO_CLASS_MAPPING.get(class_id, "item")

                    # Only keep detections of interest
                    if class_name in ["person", "suitcase", "backpack", "handbag", "item"]:
                        detections.append({
                            "bbox": (x1, y1, x2, y2),
                            "class_id": class_id,
                            "class_name": class_name,
                            "confidence": conf,
                        })

        return detections

    def get_model_info(self) -> Dict[str, Any]:
        """Return model metadata."""
        return {
            "model_path": self.model_path,
            "device": self.device,
            "conf_threshold": self.conf_threshold,
            "iou_threshold": self.iou_threshold,
        }
