"""Recognizer adapters and placeholders.

- SklearnStaticRecognizer: wraps any trained model with predict_proba (Daniel can drop
  in a scikit-learn pipeline saved with joblib). Swap for a PyTorch adapter if needed --
  only the StaticRecognizer protocol matters.
- NullMotionRecognizer: placeholder until Mohit's J/Z detector lands.
- ScriptedRecognizer: replays a fixed prediction sequence (used by word tests).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from .interface import HandLandmarks, Prediction
from .labels import STATIC_ID_TO_LABEL


def static_features(hand: HandLandmarks) -> np.ndarray:
    """Shared feature vector for the static model: normalized (21,3) flattened -> (63,).
    Mirror left hands so one model serves both."""
    pts = hand.normalized().copy()
    if hand.handedness == "Left":
        pts[:, 0] *= -1
    return pts.reshape(-1)


class SklearnStaticRecognizer:
    def __init__(self, model, min_conf: float = 0.0, classes: Iterable | None = None) -> None:
        self.model = model
        self.min_conf = min_conf
        raw = list(classes if classes is not None else getattr(model, "classes_", range(24)))
        # classes may be letters or integer ids
        self.classes = [c if isinstance(c, str) else STATIC_ID_TO_LABEL[int(c)] for c in raw]

    @classmethod
    def load(cls, path: str | Path, **kw) -> "SklearnStaticRecognizer":
        import joblib

        return cls(joblib.load(path), **kw)

    def predict(self, hand: HandLandmarks) -> Prediction | None:
        probs = self.model.predict_proba(static_features(hand)[None, :])[0]
        order = np.argsort(probs)[::-1][:3]
        best = int(order[0])
        if probs[best] < self.min_conf:
            return None
        return Prediction(
            letter=self.classes[best],
            confidence=float(probs[best]),
            source="static",
            timestamp_ms=hand.timestamp_ms,
            top_k=tuple((self.classes[int(i)], float(probs[i])) for i in order),
        )


class NullStaticRecognizer:
    def predict(self, hand: HandLandmarks) -> Prediction | None:
        return None


class NullMotionRecognizer:
    def update(self, hand: HandLandmarks | None) -> Prediction | None:
        return None

    def reset(self) -> None:
        pass


class ScriptedRecognizer:
    """Replays predictions in order; each call to next() returns the next item."""

    def __init__(self, items: Iterable[Prediction | None]) -> None:
        self._items = list(items)
        self._i = 0

    def next(self) -> Prediction | None:
        if self._i >= len(self._items):
            return None
        item = self._items[self._i]
        self._i += 1
        return item
