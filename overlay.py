from __future__ import annotations      # allow newer type hints

import cv2              # OpenCV drawing tools
import numpy as np      # numpy for number arrays

from interface import HandLandmarks, Prediction     # shared data classes


# Lines that connect the hand points

HAND_CONNECTIONS = [                                    # pairs of joined points
    (0, 1), (1, 2), (2, 3), (3, 4),                     # thumb finger joint pairs
    (0, 5), (5, 6), (6, 7), (7, 8),                     # index finger joint pairs
    (5, 9), (9, 10), (10, 11), (11, 12),                # middle finger joint pairs
    (9, 13), (13, 14), (14, 15), (15, 16),              # ring finger joint pairs
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),    # pinky and palm
]


# Font and colors used on screen

FONT = cv2.FONT_HERSHEY_SIMPLEX                                     # font for all text
WHITE, BLACK = (255, 255, 255), (0, 0, 0)                           # black and white colors
GREEN, AMBER, CYAN = (80, 200, 80), (0, 191, 255), (255, 200, 0)    # green amber and cyan


# Draw the hand skeleton on frame

def draw_landmarks(frame: np.ndarray, hand: HandLandmarks) -> None:     # draw hand lines
    h, w = frame.shape[:2]                                              # get the frame size
    pts = [(int(x * w), int(y * h)) for x, y, _ in hand.points]         # points to pixels
    for a, b in HAND_CONNECTIONS:                                       # each bone line
        cv2.line(frame, pts[a], pts[b], GREEN, 2, cv2.LINE_AA)          # draw green line
    for p in pts:                                                       # loop over each joint
        cv2.circle(frame, p, 3, WHITE, -1, cv2.LINE_AA)                 # draw white dot


# Draw caption bar at the bottom

def draw_caption_bar(frame: np.ndarray, text: str) -> None:                                 # bottom caption bar
    h, w = frame.shape[:2]                                                                  # get the frame size
    bar_h = 70                                                                              # height of caption bar
    overlay = frame.copy()                                                                  # copy for see through
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), BLACK, -1)                               # black bar shape
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)                                   # blend bar in
    scale = 1.1                                                                             # starting text size
    while scale > 0.5 and cv2.getTextSize(text + "_", FONT, scale, 2)[0][0] > w - 30:       # text too wide
        scale -= 0.05                                                                       # shrink the text
    cv2.putText(frame, text + "_", (15, h - 25), FONT, scale, WHITE, 2, cv2.LINE_AA)        # draw caption text


# Draw current letter and status info

def draw_status(                            # top status panel
    frame: np.ndarray,                      # image to draw on
    pred: Prediction | None,                # the current letter guess
    pending: tuple[str | None, float],      # how long letter held
    fps: float,                             # frames per second
    mode: str,                              # current app mode
) -> None:
    cv2.rectangle(frame, (10, 10), (230, 110), BLACK, -1)                                               # black letter box
    if pred is not None:                                                                                # there is a guess
        color = CYAN if pred.source == "motion" else WHITE                                              # motion shown cyan
        cv2.putText(frame, pred.letter, (20, 85), FONT, 2.4, color, 4, cv2.LINE_AA)                     # draw the big letter
        cv2.putText(frame, f"{pred.confidence:.2f}", (100, 50), FONT, 0.7, WHITE, 1, cv2.LINE_AA)       # draw the score number
        cv2.putText(frame, pred.source, (100, 80), FONT, 0.6, color, 1, cv2.LINE_AA)                    # draw the guess source
    else:                                                                                               # there is no guess
        cv2.putText(frame, "-", (20, 85), FONT, 2.4, (120, 120, 120), 4, cv2.LINE_AA)                   # draw a gray dash

    letter, prog = pending                                                          # hold letter and progress
    if letter is not None:                                                          # something being held
        cv2.rectangle(frame, (10, 115), (230, 125), (60, 60, 60), -1)               # gray bar background
        cv2.rectangle(frame, (10, 115), (10 + int(220 * prog), 125), AMBER, -1)     # amber progress fill

    w = frame.shape[1]                                                                  # get the frame width
    label = f"{mode} | {fps:4.1f} fps"                                                  # mode and speed
    tw = cv2.getTextSize(label, FONT, 0.55, 1)[0][0]                                    # measure the label width
    cv2.putText(frame, label, (w - tw - 10, 25), FONT, 0.55, WHITE, 1, cv2.LINE_AA)     # top right label


# Draw the keyboard help text

def draw_help(frame: np.ndarray, lines: list[str]) -> None:                                 # help text lines
    x = frame.shape[1] - 300                                                                # left edge of help
    for i, line in enumerate(lines):                                                        # each help line
        cv2.putText(frame, line, (x, 50 + 20 * i), FONT, 0.45, WHITE, 1, cv2.LINE_AA)       # draw one line
