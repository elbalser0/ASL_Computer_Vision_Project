import sys                  # python system helper tools
from pathlib import Path    # work with file paths

import numpy as np      # numpy for number arrays
import pytest           # pytest test framework tool

sys.path.insert(0, str(Path(__file__).resolve().parent))    # let imports find modules

from captions import CaptionBuilder, CaptionConfig                          # caption building rule classes
from interface import (HandLandmarks, MotionRecognizer, Prediction,         # shared data classes
                           StaticRecognizer, fuse)                          # model shapes and merge
from labels import LETTERS, MOTION_LETTERS, STATIC_LETTERS                  # shared letter lists
from recognizers import (NullMotionRecognizer, NullStaticRecognizer,        # fake models for now
                             SklearnStaticRecognizer, static_features)      # model wrapper and features

F = 33      # ms per frame


@pytest.mark.parametrize("error", [FileNotFoundError("missing hand model"), ImportError("missing mediapipe")])
def test_tracking_failure_stops_before_opening_camera(monkeypatch, capsys, error):
    import app

    monkeypatch.setattr(sys, "argv", ["app.py"])

    def fail_pipeline(args):
        raise error

    def unexpected_camera(*args, **kwargs):
        pytest.fail("Tracking failure must not open a webcam in keyboard mode")

    monkeypatch.setattr(app, "build_pipeline", fail_pipeline)
    monkeypatch.setattr(app.cv2, "VideoCapture", unexpected_camera)
    assert app.main() == 1
    message = capsys.readouterr().err
    assert str(error) in message
    assert "--keyboard" in message


# Small helpers to build test data

def hand(t=0, handed="Right", seed=0):                      # make a random hand
    rng = np.random.default_rng(seed)                       # random number maker
    return HandLandmarks(rng.random((21, 3)), handed, t)    # random hand points


def P(letter, conf=0.9, src="static", t=0):     # make a guess quickly
    return Prediction(letter, conf, src, t)     # build the guess


def feed(cb, letter, ms, start, conf=0.9, src="static", hand_present=True):         # feed many frames
    t = start                                                                       # remember the start time
    for _ in range(ms // F):                                                        # loop over each frame
        cb.update(P(letter, conf, src, t) if letter else None, hand_present, t)     # send one frame
        t += F                                                                      # next frame time
    return t                                                                        # give back end time


# Tests for labels and data classes

def test_labels():                                                                      # letter lists correct
    assert len(LETTERS) == 26 and len(STATIC_LETTERS) == 24                             # right letter counts
    assert MOTION_LETTERS == {"J", "Z"} and not MOTION_LETTERS & set(STATIC_LETTERS)    # J Z kept separate


def test_landmark_shape_validated():                    # bad shape is rejected
    with pytest.raises(ValueError):                     # expect an error
        HandLandmarks(np.zeros((20, 3)), "Right", 0)    # only 20 points


def test_prediction_validation():       # bad guesses rejected
    with pytest.raises(ValueError):     # expect an error
        P("J", src="static")            # static cannot output J
    with pytest.raises(ValueError):     # expect an error
        P("A", conf=1.5)                # score above one
    with pytest.raises(ValueError):     # expect an error
        P("?")                          # not a letter


def test_normalized_is_translation_invariant():                         # position does not matter
    h1 = hand()                                                         # make the first hand
    h2 = HandLandmarks(h1.points + 0.1, "Right", 0)                     # same hand moved
    assert np.allclose(h1.normalized(), h2.normalized(), atol=1e-5)     # results should match


def test_fuse_prefers_motion():                                 # motion beats static
    assert fuse(P("I"), P("J", src="motion")).letter == "J"     # motion guess wins
    assert fuse(P("I"), None).letter == "I"                     # static used alone
    assert fuse(None, None) is None                             # nothing gives nothing


def test_placeholders_satisfy_protocols():                          # placeholders fit shapes
    assert isinstance(NullStaticRecognizer(), StaticRecognizer)     # static shape matches
    assert isinstance(NullMotionRecognizer(), MotionRecognizer)     # motion shape matches


# Tests for the caption building rules

def test_hold_required():       # must hold to add
    cb = CaptionBuilder()       # make a fresh builder
    feed(cb, "A", 400, 0)       # hold too short
    assert cb.text == ""        # nothing added yet
    feed(cb, "A", 400, 400)     # keep holding the letter
    assert cb.text == "A"       # now it is added


def test_long_hold_does_not_repeat():       # no repeats while holding
    cb = CaptionBuilder()                   # make a fresh builder
    feed(cb, "A", 5000, 0)                  # hold five seconds
    assert cb.text == "A"                   # added only once


def test_double_letter_needs_release():     # double letters need pause
    cb = CaptionBuilder()                   # make a fresh builder
    t = feed(cb, "L", 800, 0)               # sign the first L
    t = feed(cb, None, 400, t)              # relax the hand
    feed(cb, "L", 800, t)                   # sign the second L
    assert cb.text == "LL"                  # both are added


def test_low_confidence_ignored():      # weak guesses are ignored
    cb = CaptionBuilder()               # make a fresh builder
    feed(cb, "B", 2000, 0, conf=0.5)    # low score hold
    assert cb.text == ""                # nothing was added


def test_flicker_resets_hold():                                 # flicker never adds
    cb = CaptionBuilder()                                       # make a fresh builder
    t = 0                                                       # remember the start time
    for i in range(40):                                         # switch every frame
        cb.update(P("A" if i % 2 else "S", t=t), True, t)       # A then S
        t += F                                                  # next frame time
    assert cb.text == ""                                        # nothing was added


def test_motion_immediate_and_blocks_static():      # motion adds right away
    cb = CaptionBuilder()                           # make a fresh builder
    cb.update(P("J", src="motion"), True, 0)        # J motion event
    assert cb.text == "J"                           # J added now
    feed(cb, "I", 400, F)                           # I pose after J
    assert cb.text == "J"                           # I is blocked


def test_space_after_hand_leaves():                     # space when hand leaves
    cb = CaptionBuilder()                               # make a fresh builder
    t = feed(cb, "A", 800, 0)                           # add letter A
    t = feed(cb, None, 2000, t, hand_present=False)     # hand gone two seconds
    assert cb.text == "A "                              # space was added
    feed(cb, None, 3000, t, hand_present=False)         # hand stays gone
    assert cb.text == "A "                              # still one space


def test_manual_controls():                     # keyboard controls work
    cb = CaptionBuilder()                       # make a fresh builder
    cb.update(P("H", src="manual"), True, 0)    # type the letter H
    cb.update(P("I", src="manual"), True, F)    # type the letter I
    assert cb.text == "HI"                      # both letters were added
    cb.backspace()                              # delete last letter
    assert cb.text == "H"                       # I is gone
    cb.clear()                                  # clear the whole caption
    assert cb.text == ""                        # caption is empty


def test_display_truncates():                                                       # long text is cut
    cb = CaptionBuilder(CaptionConfig(max_chars=10))                                # short display limit
    cb.text = "ABCDEFGHIJKLMNOP"                                                    # set a long caption
    assert cb.display_text() == "...JKLMNOP" and len(cb.display_text()) == 10       # keeps the end


# Tests for model wrapper and drawing

def test_sklearn_adapter():                                 # model wrapper works
    from sklearn.linear_model import LogisticRegression     # simple test model

    X = np.stack([static_features(hand(seed=i)) for i in range(48)])                                # fake training inputs
    y = [STATIC_LETTERS[i % 24] for i in range(48)]                                                 # fake training letters
    rec = SklearnStaticRecognizer(LogisticRegression(max_iter=200).fit(X, y))                       # train and wrap
    pred = rec.predict(hand(t=5, seed=3))                                                           # guess one hand
    assert pred.source == "static" and pred.letter in STATIC_LETTERS and pred.timestamp_ms == 5     # guess looks right
    assert len(pred.top_k) == 3                                                                     # three top guesses


def test_left_hand_mirrored():                                                          # left hand is flipped
    r = hand(handed="Right")                                                            # make a right hand
    l = HandLandmarks(r.points, "Left", 0)                                              # same points left
    fr, fl = static_features(r).reshape(21, 3), static_features(l).reshape(21, 3)       # features for both
    assert np.allclose(fr[:, 0], -fl[:, 0])                                             # x values flipped


def test_overlay_draws():                                                   # drawing does not crash
    from overlay import draw_caption_bar, draw_landmarks, draw_status       # the screen drawing functions

    frame = np.zeros((480, 640, 3), np.uint8)               # blank black frame
    draw_landmarks(frame, hand())                           # draw a hand
    draw_status(frame, P("A"), ("A", 0.5), 30.0, "test")    # draw status box
    draw_caption_bar(frame, "HELLO WORLD")                  # draw caption bar
    assert frame.any()                                      # something was drawn
