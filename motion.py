# motion.py
from __future__ import annotations

from collections import deque
from dataclasses import replace

import numpy as np

from interface import HandLandmarks, Prediction

# Set to your camera's width / height (e.g. 16/9 for most webcams) and do NOT change it
# after recording samples, or recorded and live features will disagree.
ASPECT = 4 / 3

WRIST, MIDDLE_MCP = 0, 9
FINGERS = {"index": (6, 8), "middle": (10, 12), "ring": (14, 16), "pinky": (18, 20)}  # (PIP, TIP)


def _extended(pts: np.ndarray, finger: str) -> bool:
    pip, tip = FINGERS[finger]
    return np.linalg.norm(pts[tip] - pts[WRIST]) > 1.15 * np.linalg.norm(pts[pip] - pts[WRIST])


def _resample(pts: np.ndarray, n: int = 32) -> np.ndarray | None:
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if d[-1] < 1e-9:
        return None
    t = np.linspace(0, d[-1], n)
    return np.c_[np.interp(t, d, pts[:, 0]), np.interp(t, d, pts[:, 1])]


def _normalize(pts: np.ndarray) -> np.ndarray:
    pts = pts - pts.mean(axis=0)
    return pts / max(np.ptp(pts, axis=0).max(), 1e-9)


def tracked_tip(hand: HandLandmarks):
    """(mode, tip_xy, hand_size) if the handshape is J (pinky only) or Z (index only), else None."""
    pts = hand.points[:, :2].astype(float) * np.array([ASPECT, 1.0])
    ext = {f: _extended(pts, f) for f in FINGERS}
    if ext["pinky"] and not (ext["index"] or ext["middle"] or ext["ring"]):
        mode, tip = "J", 20
    elif ext["index"] and not (ext["middle"] or ext["ring"] or ext["pinky"]):
        mode, tip = "Z", 8
    else:
        return None
    size = max(float(np.linalg.norm(pts[WRIST] - pts[MIDDLE_MCP])), 1e-6)
    return mode, pts[tip], size


def motion_features(path: np.ndarray, size: float, handed: str) -> np.ndarray | None:
    """66 numbers: 32 resampled (x, y) points + path length + bbox width/height (in hand sizes)."""
    p = np.asarray(path, float).copy()
    if handed == "Left":
        p[:, 0] *= -1  # mirror left hand to right, same idea as static_features
    rs = _resample(p)
    if rs is None:
        return None
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) / size
    extent = np.ptp(p, axis=0) / size
    return np.r_[_normalize(rs).ravel(), length, extent]


def _make_templates() -> dict[str, list[np.ndarray]]:
    z = np.array([(0, 0), (1, 0), (0, 1), (1, 1)], float)
    theta = np.linspace(0, np.pi, 12)
    hook = np.c_[0.3 + 0.3 * np.cos(theta), 0.7 + 0.3 * np.sin(theta)]
    j = np.vstack([[0.6, 0.0], [0.6, 0.7], hook])
    out = {}
    for letter, path in (("Z", z), ("J", j)):
        dense = np.vstack([np.linspace(a, b, 20, endpoint=False) for a, b in zip(path[:-1], path[1:])] + [path[-1:]])
        base = _normalize(_resample(dense))
        out[letter] = [base, base * np.array([-1, 1])]
    return out


class TrajectoryMotionRecognizer:
    """Template-based J/Z. Handshape gate -> fingertip path -> _classify()."""

    def __init__(self, window_ms=1200, min_path=1.2, active_extent=0.6, max_dist=0.18,
                 cooldown_ms=800, latch_ms=700, gate_grace_ms=300) -> None:
        self.window_ms, self.min_path, self.active_extent = window_ms, min_path, active_extent
        self.max_dist, self.cooldown_ms, self.latch_ms = max_dist, cooldown_ms, latch_ms
        self.gate_grace_ms = gate_grace_ms  # ignore handshape dropouts shorter than this mid-stroke
        self.templates = _make_templates()
        self.buf: deque[tuple[int, float, float]] = deque()
        self.mode: str | None = None
        self.latched: tuple[Prediction, int] | None = None
        self.cool_until = 0
        self.busy = False

    def _clear_path(self) -> None:
        self.buf.clear()
        self.mode = None

    def reset(self) -> None:
        self._clear_path()
        self.latched, self.cool_until, self.busy = None, 0, False

    def _classify(self, mode, path, size, handed):
        rs = _resample(path)
        if rs is None:
            return None
        rs = _normalize(rs)
        dist = min(float(np.linalg.norm(rs - t, axis=1).mean()) for t in self.templates[mode])
        return (mode, 1.0 - dist / self.max_dist) if dist <= self.max_dist else None

    def update(self, hand: HandLandmarks | None) -> Prediction | None:
        if hand is None:
            self._clear_path()
            self.latched, self.busy = None, False
            return None
        now = hand.timestamp_ms

        if self.latched is not None:  # keep a fired letter alive long enough for CaptionBuilder's hold
            pred, until = self.latched
            if now < until:
                self.busy = True
                return replace(pred, timestamp_ms=now)
            self.latched = None
        if now < self.cool_until:
            self.busy = True
            return None

        tracked = tracked_tip(hand)
        if tracked is None:
            if self.buf and now - self.buf[-1][0] <= self.gate_grace_ms:
                return None  # brief handshape flicker while moving: keep the stroke, skip this frame
            self._clear_path()
            self.busy = False
            return None
        mode, tip_xy, size = tracked
        if mode != self.mode:
            self._clear_path()
            self.mode = mode

        self.buf.append((now, float(tip_xy[0]), float(tip_xy[1])))
        while self.buf and now - self.buf[0][0] > self.window_ms:
            self.buf.popleft()

        path = np.array([(x, y) for _, x, y in self.buf])
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) / size if len(path) > 1 else 0.0
        extent = float(np.ptp(path, axis=0).max()) / size
        self.busy = extent >= self.active_extent  # lets app.py suppress the static guess mid-stroke
        if len(path) < 10 or length < self.min_path:
            return None

        result = self._classify(mode, path, size, hand.handedness)
        if result is None:
            return None
        letter, conf = result
        pred = Prediction(letter, float(min(max(conf, 0.0), 1.0)), "motion", now)
        self.latched = (pred, now + self.latch_ms)
        self.cool_until = now + self.cooldown_ms
        self._clear_path()
        self.busy = True
        return pred


class TrainedMotionRecognizer(TrajectoryMotionRecognizer):
    """Same gate and buffer, but a trained classifier decides. Fires once the fingertip pauses."""

    def __init__(self, model_path, min_prob=0.6, pause_ms=200, **kw) -> None:
        super().__init__(**kw)
        import joblib

        self.model = joblib.load(model_path)
        if hasattr(self.model, "n_jobs"):
            self.model.n_jobs = 1  # avoid thread-pool overhead on a single row per frame
        self.classes = list(self.model.classes_)  # expects "J", "Z", "none"
        self.min_prob, self.pause_ms = min_prob, pause_ms

    def _classify(self, mode, path, size, handed):
        t_end = self.buf[-1][0]
        recent = np.array([(x, y) for t, x, y in self.buf if t_end - t <= self.pause_ms])
        if len(recent) < 3 or np.ptp(recent, axis=0).max() / size > 0.25:
            return None  # still moving: wait for the stroke to finish
        feats = motion_features(path, size, handed)
        if feats is None:
            return None
        probs = self.model.predict_proba(feats[None, :])[0]
        p = float(probs[self.classes.index(mode)])
        return (mode, p) if p >= self.min_prob else None