import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from asl.captions import CaptionBuilder, CaptionConfig
from asl.interface import (HandLandmarks, MotionRecognizer, Prediction,
                           StaticRecognizer, fuse)
from asl.labels import LETTERS, MOTION_LETTERS, STATIC_LETTERS
from asl.recognizers import (NullMotionRecognizer, NullStaticRecognizer,
                             SklearnStaticRecognizer, static_features)

F = 33  # ms per frame


def hand(t=0, handed="Right", seed=0):
    rng = np.random.default_rng(seed)
    return HandLandmarks(rng.random((21, 3)), handed, t)


def P(letter, conf=0.9, src="static", t=0):
    return Prediction(letter, conf, src, t)


def feed(cb, letter, ms, start, conf=0.9, src="static", hand_present=True):
    t = start
    for _ in range(ms // F):
        cb.update(P(letter, conf, src, t) if letter else None, hand_present, t)
        t += F
    return t


# ---- labels / interface ----------------------------------------------------
def test_labels():
    assert len(LETTERS) == 26 and len(STATIC_LETTERS) == 24
    assert MOTION_LETTERS == {"J", "Z"} and not MOTION_LETTERS & set(STATIC_LETTERS)


def test_landmark_shape_validated():
    with pytest.raises(ValueError):
        HandLandmarks(np.zeros((20, 3)), "Right", 0)


def test_prediction_validation():
    with pytest.raises(ValueError):
        P("J", src="static")  # static path can't emit J
    with pytest.raises(ValueError):
        P("A", conf=1.5)
    with pytest.raises(ValueError):
        P("?")


def test_normalized_is_translation_invariant():
    h1 = hand()
    h2 = HandLandmarks(h1.points + 0.1, "Right", 0)
    assert np.allclose(h1.normalized(), h2.normalized(), atol=1e-5)


def test_fuse_prefers_motion():
    assert fuse(P("I"), P("J", src="motion")).letter == "J"
    assert fuse(P("I"), None).letter == "I"
    assert fuse(None, None) is None


def test_placeholders_satisfy_protocols():
    assert isinstance(NullStaticRecognizer(), StaticRecognizer)
    assert isinstance(NullMotionRecognizer(), MotionRecognizer)


# ---- caption rules -----------------------------------------------------------
def test_hold_required():
    cb = CaptionBuilder()
    feed(cb, "A", 400, 0)
    assert cb.text == ""
    feed(cb, "A", 400, 400)
    assert cb.text == "A"


def test_long_hold_does_not_repeat():
    cb = CaptionBuilder()
    feed(cb, "A", 5000, 0)
    assert cb.text == "A"


def test_double_letter_needs_release():
    cb = CaptionBuilder()
    t = feed(cb, "L", 800, 0)
    t = feed(cb, None, 400, t)          # relax, hand still visible
    feed(cb, "L", 800, t)
    assert cb.text == "LL"


def test_low_confidence_ignored():
    cb = CaptionBuilder()
    feed(cb, "B", 2000, 0, conf=0.5)
    assert cb.text == ""


def test_flicker_resets_hold():
    cb = CaptionBuilder()
    t = 0
    for i in range(40):  # alternating A/S never stable
        cb.update(P("A" if i % 2 else "S", t=t), True, t)
        t += F
    assert cb.text == ""


def test_motion_immediate_and_blocks_static():
    cb = CaptionBuilder()
    cb.update(P("J", src="motion"), True, 0)
    assert cb.text == "J"
    feed(cb, "I", 400, F)  # end pose looks like I -- within cooldown
    assert cb.text == "J"


def test_space_after_hand_leaves():
    cb = CaptionBuilder()
    t = feed(cb, "A", 800, 0)
    t = feed(cb, None, 2000, t, hand_present=False)
    assert cb.text == "A "
    feed(cb, None, 3000, t, hand_present=False)
    assert cb.text == "A "  # only one space


def test_manual_controls():
    cb = CaptionBuilder()
    cb.update(P("H", src="manual"), True, 0)
    cb.update(P("I", src="manual"), True, F)
    assert cb.text == "HI"
    cb.backspace()
    assert cb.text == "H"
    cb.clear()
    assert cb.text == ""


def test_display_truncates():
    cb = CaptionBuilder(CaptionConfig(max_chars=10))
    cb.text = "ABCDEFGHIJKLMNOP"
    assert cb.display_text() == "...JKLMNOP" and len(cb.display_text()) == 10


# ---- adapters / overlay ---------------------------------------------------------
def test_sklearn_adapter():
    from sklearn.linear_model import LogisticRegression

    X = np.stack([static_features(hand(seed=i)) for i in range(48)])
    y = [STATIC_LETTERS[i % 24] for i in range(48)]
    rec = SklearnStaticRecognizer(LogisticRegression(max_iter=200).fit(X, y))
    pred = rec.predict(hand(t=5, seed=3))
    assert pred.source == "static" and pred.letter in STATIC_LETTERS and pred.timestamp_ms == 5
    assert len(pred.top_k) == 3


def test_left_hand_mirrored():
    r = hand(handed="Right")
    l = HandLandmarks(r.points, "Left", 0)
    fr, fl = static_features(r).reshape(21, 3), static_features(l).reshape(21, 3)
    assert np.allclose(fr[:, 0], -fl[:, 0])


def test_overlay_draws():
    from asl.overlay import draw_caption_bar, draw_landmarks, draw_status

    frame = np.zeros((480, 640, 3), np.uint8)
    draw_landmarks(frame, hand())
    draw_status(frame, P("A"), ("A", 0.5), 30.0, "test")
    draw_caption_bar(frame, "HELLO WORLD")
    assert frame.any()
