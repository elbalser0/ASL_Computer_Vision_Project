# record_static.py
"""Capture your own static-letter samples from the webcam.

Press a letter key (a-z except j/z) and hold that handshape. After a short countdown
the script grabs a burst of frames. Move your hand a little (angle, distance) during
the burst for more variety. Raw landmarks are saved, so samples stay valid even if
static_features() changes; train_static.py --extra turns them into features.
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np

from labels import STATIC_LETTERS
from landmarks import DEFAULT_MODEL, MediaPipeLandmarkSource

COUNTDOWN_MS, BURST_FRAMES, FRAME_GAP_MS = 1000, 30, 80


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default="data/static_own.joblib")
    ap.add_argument("--no-mirror", action="store_true", help="must match how you run app.py")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    samples = joblib.load(out) if out.exists() else []  # list of {"label","points","handed"}
    counts = Counter(s["label"] for s in samples)

    src = MediaPipeLandmarkSource(DEFAULT_MODEL)
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(args.camera, backend)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {args.camera}")

    t0 = time.monotonic()
    rec = None
    msg = "press a letter (not j/z) to record, Backspace undoes last burst, Esc quits"
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not args.no_mirror:
            frame = cv2.flip(frame, 1)
        now = int((time.monotonic() - t0) * 1000)
        hand = src.detect(frame, now)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if rec is None and key == 8 and samples:  # Backspace: drop the last burst
            last = samples[-1]["burst"]
            samples = [s for s in samples if s["burst"] != last]
            joblib.dump(samples, out)
            counts = Counter(s["label"] for s in samples)
            msg = f"removed last burst | totals {dict(sorted(counts.items()))}"
        elif rec is None and key != 255 and chr(key).upper() in STATIC_LETTERS:
            rec = {"label": chr(key).upper(), "start": now + COUNTDOWN_MS, "next": 0, "got": []}
        elif rec is None and key in (ord("j"), ord("J"), ord("z"), ord("Z")):
            msg = "J and Z are motion letters: use record_motion.py"

        if rec is not None and now >= rec["start"] and now >= rec["next"] and hand is not None:
            rec["got"].append({"label": rec["label"], "points": hand.points.copy(), "handed": hand.handedness})
            rec["next"] = now + FRAME_GAP_MS
            if len(rec["got"]) >= BURST_FRAMES:
                burst_id = max((s["burst"] for s in samples), default=-1) + 1
                samples.extend({**s, "burst": burst_id} for s in rec["got"])
                joblib.dump(samples, out)
                counts = Counter(s["label"] for s in samples)
                msg = f"saved {rec['label']} | totals {dict(sorted(counts.items()))}"
                print(msg)
                rec = None

        status = msg
        if rec is not None:
            status = (f"GET READY ({rec['label']})" if now < rec["start"]
                      else f"RECORDING {rec['label']} {len(rec['got'])}/{BURST_FRAMES}")
        cv2.putText(frame, status[:70], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(frame, "hand: " + ("yes" if hand else "NO"), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 0) if hand else (0, 0, 255), 2)
        cv2.imshow("record static", frame)

    cap.release()
    src.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
