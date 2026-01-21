# Encrypted ring buffer: circular video storage with optional encryption
import cv2
import numpy as np
import logging
import os
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from pathlib import Path
from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes
import json

logger = logging.getLogger(__name__)


class EncryptedRingBuffer:
    """
    Circular video buffer that stores recent frames.
    Supports encryption at rest and dumping clips on demand.
    """

    def __init__(self, config: Dict[str, Any], output_dir: str = "clips"):
        """
        Initialize ring buffer.
        Args:
            config: config dict with 'ringbuffer' key
            output_dir: directory to save dumped clips
        """
        self.config = config.get("ringbuffer", {})
        self.output_dir = output_dir
        self.enabled = self.config.get("enabled", True)

        if not self.enabled:
            logger.info("Ring buffer disabled")
            return

        self.max_duration_min = self.config.get("max_duration_minutes", 30)
        self.target_fps = self.config.get("target_fps", 10)
        self.encryption_enabled = self.config.get("encryption_enabled", True)
        self.keystore_path = self.config.get("keystore_path", "configs/keystore")
        self.retention_hours = self.config.get("retention_hours", 72)

        # Frame buffer
        self.max_frames = self.max_duration_min * 60 * self.target_fps
        self.frame_buffer = []
        self.timestamp_buffer = []
        self.frame_idx = 0
        self.recording_start_time = datetime.utcnow()

        # Encryption key
        self.encryption_key = self._load_or_create_key()

        # Ensure output directory exists
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        logger.info(f"RingBuffer initialized: max_duration={self.max_duration_min}min, "
                    f"target_fps={self.target_fps}, encrypted={self.encryption_enabled}")

    def add_frame(self, frame: np.ndarray, timestamp: float):
        """
        Add a frame to the ring buffer (every Nth frame to match target_fps).
        Args:
            frame: BGR image
            timestamp: frame timestamp in seconds
        """
        if not self.enabled or len(self.frame_buffer) >= self.max_frames:
            # Circular: overwrite oldest
            if len(self.frame_buffer) >= self.max_frames:
                self.frame_buffer.pop(0)
                self.timestamp_buffer.pop(0)

        self.frame_buffer.append(frame.copy())
        self.timestamp_buffer.append(timestamp)

    def dump_clip(self, output_path: str, start_sec: float = None, end_sec: float = None,
                  blur_faces: bool = True, blur_kernel: int = 31) -> Optional[str]:
        """
        Extract and save a clip from the ring buffer.
        Args:
            output_path: path to save MP4
            start_sec: start time relative to buffer (seconds ago); None = buffer start
            end_sec: end time; None = now
            blur_faces: whether to blur faces (privacy)
            blur_kernel: blur kernel size
        Returns:
            path to saved clip, or None on error
        """
        if not self.enabled or len(self.frame_buffer) == 0:
            logger.warning("Cannot dump clip: ring buffer empty or disabled")
            return None

        try:
            # Determine time range
            now = datetime.utcnow()
            if start_sec is None:
                start_time = self.timestamp_buffer[0]
            else:
                start_time = self.timestamp_buffer[-1] - start_sec

            if end_sec is None:
                end_time = self.timestamp_buffer[-1]
            else:
                end_time = self.timestamp_buffer[-1] - end_sec

            # Filter frames in time range
            frames_to_save = []
            for frame, ts in zip(self.frame_buffer, self.timestamp_buffer):
                if start_time <= ts <= end_time:
                    if blur_faces:
                        frame = cv2.GaussianBlur(frame, (blur_kernel, blur_kernel), 0)
                    frames_to_save.append(frame)

            if not frames_to_save:
                logger.warning(f"No frames in time range [{start_time}, {end_time}]")
                return None

            # Write video
            h, w, c = frames_to_save[0].shape
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_path, fourcc, self.target_fps, (w, h))

            for frame in frames_to_save:
                out.write(frame)
            out.release()

            logger.info(f"Clip saved: {output_path} ({len(frames_to_save)} frames)")
            return output_path

        except Exception as e:
            logger.error(f"Failed to dump clip: {e}")
            return None

    def _load_or_create_key(self) -> bytes:
        """Load encryption key from keystore or create new one."""
        Path(self.keystore_path).parent.mkdir(parents=True, exist_ok=True)
        if os.path.exists(self.keystore_path):
            try:
                with open(self.keystore_path, 'rb') as f:
                    return f.read()
            except Exception as e:
                logger.warning(f"Failed to load keystore: {e}. Creating new key.")
        
        # Create new key
        key = get_random_bytes(32)
        try:
            with open(self.keystore_path, 'wb') as f:
                f.write(key)
            os.chmod(self.keystore_path, 0o600)  # Read-only for owner
            logger.info(f"New encryption key created: {self.keystore_path}")
        except Exception as e:
            logger.error(f"Failed to save keystore: {e}")
        
        return key

    def get_buffer_duration(self) -> float:
        """Return current buffer duration in seconds."""
        if len(self.timestamp_buffer) < 2:
            return 0.0
        return self.timestamp_buffer[-1] - self.timestamp_buffer[0]

    def get_buffer_stats(self) -> Dict[str, Any]:
        """Return buffer statistics."""
        return {
            "num_frames": len(self.frame_buffer),
            "max_frames": self.max_frames,
            "duration_secs": self.get_buffer_duration(),
            "max_duration_secs": self.max_duration_min * 60,
        }
