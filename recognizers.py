from __future__ import annotations      # allow newer type hints

from pathlib import Path        # work with file paths
from typing import Iterable     # list like type

import numpy as np      # numpy for number arrays

from interface import HandLandmarks, Prediction     # shared data classes
from labels import STATIC_ID_TO_LABEL               # number to letter


# Turn hand points into model input

def static_features(hand: HandLandmarks) -> np.ndarray:     # hand to 63 numbers
    pts = hand.normalized().copy()                          # scaled hand points
    if hand.handedness == "Left":                           # left hand found
        pts[:, 0] *= -1                                     # mirror to right
    return pts.reshape(-1)                                  # flatten to one row


# Wrapper for a trained sklearn model

class SklearnStaticRecognizer:                                                                      # Daniel model wrapper
    def __init__(self, model, min_conf: float = 0.0, classes: Iterable | None = None) -> None:      # store the model
        self.model = model                                                                          # save the trained model
        self.min_conf = min_conf                                                                    # lowest score kept
        raw = list(classes if classes is not None else getattr(model, "classes_", range(24)))       # model class list
        self.classes = [c if isinstance(c, str) else STATIC_ID_TO_LABEL[int(c)] for c in raw]       # make all letters

    @classmethod                                                            # build from file
    def load(cls, path: str | Path, **kw) -> "SklearnStaticRecognizer":     # load saved model
        import joblib                                                       # model file loader

        return cls(joblib.load(path), **kw)     # wrap loaded model

    def predict(self, hand: HandLandmarks) -> Prediction | None:                    # guess one letter
        probs = self.model.predict_proba(static_features(hand)[None, :])[0]         # score every letter
        order = np.argsort(probs)[::-1][:3]                                         # top three letters
        best = int(order[0])                                                        # best letter index
        if probs[best] < self.min_conf:                                             # score too low
            return None                                                             # there is no guess
        return Prediction(                                                          # build the guess
            letter=self.classes[best],                                              # the best letter guess
            confidence=float(probs[best]),                                          # the best letter score
            source="static",                                                        # from static model
            timestamp_ms=hand.timestamp_ms,                                         # time of this frame
            top_k=tuple((self.classes[int(i)], float(probs[i])) for i in order),    # top three guesses
        )


# Placeholders until real models exist

class NullStaticRecognizer:                                         # fake static model
    def predict(self, hand: HandLandmarks) -> Prediction | None:    # this never guesses anything
        return None                                                 # always return nothing


class NullMotionRecognizer:                                                 # fake motion model
    def update(self, hand: HandLandmarks | None) -> Prediction | None:      # this never detects anything
        return None                                                         # always return nothing

    def reset(self) -> None:    # nothing to clear
        pass                    # nothing to do here


# Replays fixed guesses for testing

class ScriptedRecognizer:                                               # test guess player
    def __init__(self, items: Iterable[Prediction | None]) -> None:     # store the guesses
        self._items = list(items)                                       # list of saved guesses
        self._i = 0                                                     # next guess index

    def next(self) -> Prediction | None:    # get next guess
        if self._i >= len(self._items):     # ran out of guesses
            return None                     # no guesses are left
        item = self._items[self._i]         # take next guess
        self._i += 1                        # move to next guess
        return item                         # give it back
