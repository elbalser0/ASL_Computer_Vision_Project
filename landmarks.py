from __future__ import annotations      # allow newer type hints

from pathlib import Path    # work with file paths

import cv2              # OpenCV image tools
import numpy as np      # numpy for number arrays

from interface import HandLandmarks     # hand points class

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"     # model file location


# MediaPipe hand tracker for Mohit

class MediaPipeLandmarkSource:                                                                      # finds hand points
    def __init__(self, model_path: str | Path = DEFAULT_MODEL, min_conf: float = 0.5) -> None:      # set up tracker
        import mediapipe as mp                                                                      # load the MediaPipe library
        from mediapipe.tasks.python import BaseOptions, vision                                      # MediaPipe task tools

        model_path = Path(model_path)                                                                       # make it a path
        if not model_path.exists():                                                                         # model file missing
            raise FileNotFoundError(                                                                        # stop with message
                f"Hand Landmarker model not found at {model_path}. See README step 2 for the download."     # explain the problem
            )
        self._mp = mp                                                       # keep library handle
        options = vision.HandLandmarkerOptions(                             # hand tracker settings list
            base_options=BaseOptions(model_asset_path=str(model_path)),     # which model file
            running_mode=vision.RunningMode.VIDEO,                          # video frame mode
            num_hands=1,                                                    # track one hand
            min_hand_detection_confidence=min_conf,                         # find hand score
            min_hand_presence_confidence=min_conf,                          # hand present score
            min_tracking_confidence=min_conf,                               # keep tracking score
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)       # build the tracker
        self._last_ts = -1                                                          # last frame time

    # Find hand points in one frame

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> HandLandmarks | None:         # frame to hand
        timestamp_ms = max(timestamp_ms, self._last_ts + 1)                                     # time must increase
        self._last_ts = timestamp_ms                                                            # remember this time
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)                                        # fix color order
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)                # wrap for MediaPipe
        result = self._landmarker.detect_for_video(image, timestamp_ms)                         # run the tracker
        if not result.hand_landmarks:                                                           # no hand found
            return None                                                                         # nothing to return
        lms = result.hand_landmarks[0]                                                          # first hand only
        points = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)                     # points to array
        handed = result.handedness[0][0].category_name if result.handedness else "Right"        # left or right
        return HandLandmarks(points=points, handedness=handed, timestamp_ms=timestamp_ms)       # build hand object

    def close(self) -> None:        # shut down tracker
        self._landmarker.close()    # free its memory
