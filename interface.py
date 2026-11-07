"""Model interface: the contract between MediaPipe (Mohit), the static model (Daniel),
the motion path (Mohit) and the caption display (Joshua).

Data flow per webcam frame:

    frame --LandmarkSource--> HandLandmarks | None
          --StaticRecognizer--> Prediction | None      (24 static letters)
          --MotionRecognizer--> Prediction | None      (J / Z, event-based)
          --fuse()-->           Prediction | None
          --CaptionBuilder-->   caption text

See docs/INTERFACE.md for the written version.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from .labels import LETTERS, MOTION_LETTERS, STATIC_LETTERS

NUM_LANDMARKS = 21  # MediaPipe Hand Landmarker


@dataclass(frozen=True)
class HandLandmarks:
    """One detected hand in one frame.

    points: float32 array of shape (21, 3) -- MediaPipe normalized x, y in [0, 1]
            (image coordinates) and z (relative depth). Index order = MediaPipe order
            (0 = wrist, 4 = thumb tip, 8 = index tip, ...).
    handedness: "Left" or "Right" as reported by MediaPipe.
    timestamp_ms: capture time in milliseconds (monotonic).
    """

    points: np.ndarray
    handedness: Literal["Left", "Right"]
    timestamp_ms: int

    def __post_init__(self) -> None:
        pts = np.asarray(self.points, dtype=np.float32)
        if pts.shape != (NUM_LANDMARKS, 3):
            raise ValueError(f"points must be (21, 3), got {pts.shape}")
        object.__setattr__(self, "points", pts)

    def normalized(self) -> np.ndarray:
        """Translation/scale-invariant features: wrist at origin, scaled by the
        wrist -> middle-finger MCP distance. Shape (21, 3). Suggested (not required)
        static-model input so train and live features match."""
        pts = self.points - self.points[0]
        scale = float(np.linalg.norm(pts[9, :2])) or 1.0
        return pts / scale


@dataclass(frozen=True)
class Prediction:
    letter: str
    confidence: float  # 0..1
    source: Literal["static", "motion", "manual"]
    timestamp_ms: int
    top_k: tuple[tuple[str, float], ...] = field(default=())  # optional, for debugging

    def __post_init__(self) -> None:
        if self.letter not in LETTERS:
            raise ValueError(f"unknown letter {self.letter!r}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1]")
        if self.source == "static" and self.letter in MOTION_LETTERS:
            raise ValueError("static recognizer must not output J or Z")


@runtime_checkable
class LandmarkSource(Protocol):
    """Mohit: wraps OpenCV frame -> MediaPipe Hand Landmarker."""

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> HandLandmarks | None: ...

    def close(self) -> None: ...


@runtime_checkable
class StaticRecognizer(Protocol):
    """Daniel: per-frame classifier over the 24 STATIC_LETTERS.
    Return None if not confident enough to say anything."""

    def predict(self, hand: HandLandmarks) -> Prediction | None: ...


@runtime_checkable
class MotionRecognizer(Protocol):
    """Mohit: keeps its own landmark sequence buffer. Called every frame (hand may be
    None when no hand is visible). Returns a Prediction ONLY on the frame a J or Z
    gesture completes -- i.e. one event per gesture, not one per frame."""

    def update(self, hand: HandLandmarks | None) -> Prediction | None: ...

    def reset(self) -> None: ...


def fuse(static: Prediction | None, motion: Prediction | None) -> Prediction | None:
    """Combine both paths for one frame. A completed motion gesture wins, because the
    hand passes through static-looking poses (I for J, D/X for Z) while moving."""
    if motion is not None:
        return motion
    return static


__all__ = [
    "HandLandmarks",
    "Prediction",
    "LandmarkSource",
    "StaticRecognizer",
    "MotionRecognizer",
    "fuse",
    "STATIC_LETTERS",
    "MOTION_LETTERS",
]
