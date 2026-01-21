# Utility functions: bbox operations, calibration, distance metrics
import numpy as np
from typing import Tuple, List, Dict, Any
import cv2


def get_bbox_center(bbox: Tuple[int, int, int, int]) -> Tuple[float, float]:
    """
    Compute centroid of a bounding box.
    Args:
        bbox: (x1, y1, x2, y2) in pixel coordinates
    Returns:
        (cx, cy) centroid coordinates
    """
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return cx, cy


def compute_iou(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
    """
    Compute Intersection over Union (IoU) between two bounding boxes.
    Args:
        box1, box2: (x1, y1, x2, y2)
    Returns:
        float: IoU value [0, 1]
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    # Intersection
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)

    if xi2 < xi1 or yi2 < yi1:
        return 0.0

    inter_area = (xi2 - xi1) * (yi2 - yi1)
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area

    return inter_area / union_area if union_area > 0 else 0.0


def euclidean_distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Compute Euclidean distance between two points."""
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def pixel_to_meters(pixel_distance: float, config: Dict[str, Any]) -> float:
    """
    Convert pixel distance to approximate meters using calibration.
    Args:
        pixel_distance: distance in pixels
        config: config dict with 'calibration' key
    Returns:
        distance in meters (approximate)
    """
    calib = config.get("calibration", {})
    ref_px = calib.get("reference_distance_pixels", 100)
    ref_m = calib.get("reference_distance_meters", 1.0)
    return (pixel_distance / ref_px) * ref_m if ref_px > 0 else 0.0


def blur_faces_in_frame(frame: np.ndarray, detections: List[Dict], blur_kernel: int = 31) -> np.ndarray:
    """
    Blur person faces detected in frame.
    Args:
        frame: input image (BGR)
        detections: list of detection dicts with 'bbox' and 'class_name'
        blur_kernel: Gaussian blur kernel size (odd number)
    Returns:
        frame with blurred faces
    """
    for det in detections:
        if det.get("class_name") == "person" and "bbox" in det:
            x1, y1, x2, y2 = det["bbox"]
            # Blur upper half of bbox (typically face area)
            y_mid = y1 + int((y2 - y1) * 0.4)
            region = frame[y1:y_mid, x1:x2]
            frame[y1:y_mid, x1:x2] = cv2.GaussianBlur(region, (blur_kernel, blur_kernel), 0)
    return frame


def draw_bbox(frame: np.ndarray, bbox: Tuple[int, int, int, int], label: str = "", 
              color: Tuple[int, int, int] = (0, 255, 0), thickness: int = 2) -> np.ndarray:
    """
    Draw bounding box on frame.
    Args:
        frame: input image (BGR)
        bbox: (x1, y1, x2, y2)
        label: text label
        color: BGR color tuple
        thickness: line thickness
    Returns:
        annotated frame
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    if label:
        cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame


def bbox_overlap(box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int], 
                 threshold: float = 0.1) -> bool:
    """Check if two bboxes overlap above threshold."""
    iou = compute_iou(box1, box2)
    return iou > threshold
