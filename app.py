"""Live captioning demo.

    python app.py                                   # webcam + MediaPipe, no models yet
    python app.py --keyboard                        # no MediaPipe: type letters to test captions
    python app.py --static-model models/static.joblib
    python app.py --record recordings/demo.mp4 --log logs/session.csv

Keys: Esc/q quit (q only outside keyboard mode) | Backspace delete | Space space |
      Tab clear | in --keyboard mode a-z append that letter (j/z go through the motion path)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

from asl.captions import CaptionBuilder, CaptionConfig
from asl.interface import Prediction, fuse
from asl.overlay import draw_caption_bar, draw_help, draw_landmarks, draw_status
from asl.recognizers import NullMotionRecognizer, NullStaticRecognizer
from asl.labels import MOTION_LETTERS

KEY_ESC, KEY_TAB, KEY_SPACE = 27, 9, 32
KEY_BACKSPACE = {8, 127}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--keyboard", action="store_true", help="skip MediaPipe; type letters")
    ap.add_argument("--hand-model", default=None, help="path to hand_landmarker.task")
    ap.add_argument("--static-model", default=None, help="joblib static classifier")
    ap.add_argument("--min-conf", type=float, default=CaptionConfig.min_conf)
    ap.add_argument("--hold-ms", type=int, default=CaptionConfig.hold_ms)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--record", default=None, help="save annotated video (demo fallback)")
    ap.add_argument("--log", default=None, help="CSV log of predictions/appends")
    return ap.parse_args()


def build_pipeline(args):
    landmarks = None
    if not args.keyboard:
        from asl.landmarks import DEFAULT_MODEL, MediaPipeLandmarkSource

        try:
            landmarks = MediaPipeLandmarkSource(args.hand_model or DEFAULT_MODEL)
        except (FileNotFoundError, ImportError) as e:
            print(f"[warn] MediaPipe unavailable ({e}); falling back to --keyboard mode", file=sys.stderr)

    static = NullStaticRecognizer()
    if args.static_model:
        from asl.recognizers import SklearnStaticRecognizer

        static = SklearnStaticRecognizer.load(args.static_model)

    # TODO(Mohit): replace with the J/Z motion recognizer when ready.
    motion = NullMotionRecognizer()
    return landmarks, static, motion


def main() -> int:
    args = parse_args()
    landmarks, static, motion = build_pipeline(args)
    keyboard_mode = landmarks is None
    mode = "keyboard" if keyboard_mode else ("static+motion" if args.static_model else "landmarks only")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Could not open camera {args.camera}", file=sys.stderr)
        return 1

    captions = CaptionBuilder(CaptionConfig(min_conf=args.min_conf, hold_ms=args.hold_ms))
    writer = None
    log_file = log = None
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        log_file = open(args.log, "w", newline="")
        log = csv.writer(log_file)
        log.writerow(["t_ms", "hand", "letter", "confidence", "source", "appended", "caption"])

    t0 = time.monotonic()
    fps, last = 0.0, time.monotonic()
    help_lines = ["Esc: quit  Tab: clear", "Bksp: delete  Space: space"]
    if keyboard_mode:
        help_lines.append("a-z: type letter (j/z = motion)")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)
            now_ms = int((time.monotonic() - t0) * 1000)

            hand = landmarks.detect(frame, now_ms) if landmarks else None
            s_pred = static.predict(hand) if hand is not None else None
            m_pred = motion.update(hand)
            pred = fuse(s_pred, m_pred)

            key = cv2.waitKey(1) & 0xFF
            if key == KEY_ESC or (key == ord("q") and not keyboard_mode):
                break
            elif key in KEY_BACKSPACE:
                captions.backspace()
            elif key == KEY_SPACE:
                captions.add_space()
            elif key == KEY_TAB:
                captions.clear()
            elif keyboard_mode and ord("a") <= key <= ord("z"):
                letter = chr(key).upper()
                src = "motion" if letter in MOTION_LETTERS else "manual"
                pred = Prediction(letter, 1.0, src, now_ms)

            appended = captions.update(pred, hand_present=hand is not None or keyboard_mode, now_ms=now_ms)

            # draw
            if hand is not None:
                draw_landmarks(frame, hand)
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            draw_status(frame, pred, captions.pending(now_ms), fps, mode)
            draw_help(frame, help_lines)
            draw_caption_bar(frame, captions.display_text())

            if log:
                log.writerow([
                    now_ms, int(hand is not None),
                    pred.letter if pred else "", f"{pred.confidence:.3f}" if pred else "",
                    pred.source if pred else "", appended or "", captions.text,
                ])
            if args.record:
                if writer is None:
                    Path(args.record).parent.mkdir(parents=True, exist_ok=True)
                    h, w = frame.shape[:2]
                    writer = cv2.VideoWriter(args.record, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
                writer.write(frame)

            cv2.imshow("ASL Fingerspelling Captions", frame)
    finally:
        cap.release()
        if writer:
            writer.release()
        if log_file:
            log_file.close()
        if landmarks:
            landmarks.close()
        cv2.destroyAllWindows()
    print("Final caption:", captions.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
