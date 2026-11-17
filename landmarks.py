"""MediaPipe landmark source (Mohit owns this -- starter version so the pipeline runs).

Needs the Hand Landmarker model file. Download once into models/:
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .interface import HandLandmarks

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "hand_landmarker.task"


class MediaPipeLandmarkSource:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL, min_conf: float = 0.5) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Hand Landmarker model not found at {model_path}. See asl/landmarks.py for the URL."
            )
        self._mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> HandLandmarks | None:
        # VIDEO mode requires strictly increasing timestamps.
        timestamp_ms = max(timestamp_ms, self._last_ts + 1)
        self._last_ts = timestamp_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        if not result.hand_landmarks:
            return None
        lms = result.hand_landmarks[0]
        points = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
        handed = result.handedness[0][0].category_name if result.handedness else "Right"
        return HandLandmarks(points=points, handedness=handed, timestamp_ms=timestamp_ms)

    def close(self) -> None:
        self._landmarker.close()
