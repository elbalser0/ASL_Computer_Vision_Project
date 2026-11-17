from __future__ import annotations      # allow newer type hints

from dataclasses import dataclass, field                    # simple data classes
from typing import Literal, Protocol, runtime_checkable     # type hint helper tools

import numpy as np      # numpy for number arrays

from labels import LETTERS, MOTION_LETTERS, STATIC_LETTERS      # shared letter lists

NUM_LANDMARKS = 21      # points per hand


# Hand points for one video frame

@dataclass(frozen=True)                     # read only data
class HandLandmarks:                        # one detected hand
    points: np.ndarray                      # 21 by 3 points
    handedness: Literal["Left", "Right"]    # which hand it is
    timestamp_ms: int                       # frame time in ms

    def __post_init__(self) -> None:                                        # runs after creation
        pts = np.asarray(self.points, dtype=np.float32)                     # convert to float array
        if pts.shape != (NUM_LANDMARKS, 3):                                 # check array shape
            raise ValueError(f"points must be (21, 3), got {pts.shape}")    # stop on bad shape
        object.__setattr__(self, "points", pts)                             # save converted points

    def normalized(self) -> np.ndarray:                     # position free points
        pts = self.points - self.points[0]                  # move wrist to zero
        scale = float(np.linalg.norm(pts[9, :2])) or 1.0    # hand size for scaling
        return pts / scale                                  # same size every hand


# One letter guess from a model

@dataclass(frozen=True)                                         # read only data
class Prediction:                                               # one model guess
    letter: str                                                 # the guessed letter value
    confidence: float                                           # score from 0 to 1
    source: Literal["static", "motion", "manual"]               # where guess came from
    timestamp_ms: int                                           # frame time in ms
    top_k: tuple[tuple[str, float], ...] = field(default=())    # best few guesses

    def __post_init__(self) -> None:                                        # runs after creation
        if self.letter not in LETTERS:                                      # reject unknown letters
            raise ValueError(f"unknown letter {self.letter!r}")             # stop on bad letter
        if not 0.0 <= self.confidence <= 1.0:                               # score must fit range
            raise ValueError("confidence must be in [0, 1]")                # stop on bad score
        if self.source == "static" and self.letter in MOTION_LETTERS:       # static cannot do motion
            raise ValueError("static recognizer must not output J or Z")    # stop on J or Z


# Shapes each team part must follow

@runtime_checkable                                                                              # allow isinstance checks
class LandmarkSource(Protocol):                                                                 # Mohit hand tracker
    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> HandLandmarks | None: ...     # frame to hand

    def close(self) -> None: ...    # free the tracker


@runtime_checkable                                                      # allow isinstance checks
class StaticRecognizer(Protocol):                                       # Daniel letter model
    def predict(self, hand: HandLandmarks) -> Prediction | None: ...    # hand to letter


@runtime_checkable                                                              # allow isinstance checks
class MotionRecognizer(Protocol):                                               # Mohit J Z detector
    def update(self, hand: HandLandmarks | None) -> Prediction | None: ...      # called every frame

    def reset(self) -> None: ...    # clear saved frames


# Pick one guess from both paths

def fuse(static: Prediction | None, motion: Prediction | None) -> Prediction | None:    # merge two guesses
    if motion is not None:                                                              # motion event happened
        return motion                                                                   # motion guess wins
    return static                                                                       # otherwise use static


__all__ = [                 # names other files import
    "HandLandmarks",        # hand points class
    "Prediction",           # the guess data class
    "LandmarkSource",       # the hand tracker shape
    "StaticRecognizer",     # static model shape
    "MotionRecognizer",     # motion model shape
    "fuse",                 # the merge guess function
    "STATIC_LETTERS",       # 24 static letters
    "MOTION_LETTERS",       # J and Z
]
