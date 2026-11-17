"""OpenCV drawing for the caption display."""
from __future__ import annotations

import cv2
import numpy as np

from .interface import HandLandmarks, Prediction

# MediaPipe hand skeleton connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE, BLACK = (255, 255, 255), (0, 0, 0)
GREEN, AMBER, CYAN = (80, 200, 80), (0, 191, 255), (255, 200, 0)


def draw_landmarks(frame: np.ndarray, hand: HandLandmarks) -> None:
    h, w = frame.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, _ in hand.points]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], GREEN, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(frame, p, 3, WHITE, -1, cv2.LINE_AA)


def draw_caption_bar(frame: np.ndarray, text: str) -> None:
    h, w = frame.shape[:2]
    bar_h = 70
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), BLACK, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    scale = 1.1
    # shrink if too wide
    while scale > 0.5 and cv2.getTextSize(text + "_", FONT, scale, 2)[0][0] > w - 30:
        scale -= 0.05
    cv2.putText(frame, text + "_", (15, h - 25), FONT, scale, WHITE, 2, cv2.LINE_AA)


def draw_status(
    frame: np.ndarray,
    pred: Prediction | None,
    pending: tuple[str | None, float],
    fps: float,
    mode: str,
) -> None:
    # Current prediction box (top-left)
    cv2.rectangle(frame, (10, 10), (230, 110), BLACK, -1)
    if pred is not None:
        color = CYAN if pred.source == "motion" else WHITE
        cv2.putText(frame, pred.letter, (20, 85), FONT, 2.4, color, 4, cv2.LINE_AA)
        cv2.putText(frame, f"{pred.confidence:.2f}", (100, 50), FONT, 0.7, WHITE, 1, cv2.LINE_AA)
        cv2.putText(frame, pred.source, (100, 80), FONT, 0.6, color, 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "-", (20, 85), FONT, 2.4, (120, 120, 120), 4, cv2.LINE_AA)

    # Hold progress bar
    letter, prog = pending
    if letter is not None:
        cv2.rectangle(frame, (10, 115), (230, 125), (60, 60, 60), -1)
        cv2.rectangle(frame, (10, 115), (10 + int(220 * prog), 125), AMBER, -1)

    # FPS / mode (top-right)
    w = frame.shape[1]
    label = f"{mode} | {fps:4.1f} fps"
    tw = cv2.getTextSize(label, FONT, 0.55, 1)[0][0]
    cv2.putText(frame, label, (w - tw - 10, 25), FONT, 0.55, WHITE, 1, cv2.LINE_AA)


def draw_help(frame: np.ndarray, lines: list[str]) -> None:
    x = frame.shape[1] - 300
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (x, 50 + 20 * i), FONT, 0.45, WHITE, 1, cv2.LINE_AA)
