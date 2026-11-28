# record_motion.py
from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import joblib
import numpy as np

from landmarks import DEFAULT_MODEL, MediaPipeLandmarkSource
from motion import ASPECT, tracked_tip

KEYS = {ord("j"): "J", ord("z"): "Z", ord("n"): "none"}
COUNTDOWN_MS, RECORD_MS = 1000, 1500


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--out", default="data/motion/samples.joblib")
    ap.add_argument("--no-mirror", action="store_true", help="must match how you run app.py")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    samples = joblib.load(out) if out.exists() else []
    src = MediaPipeLandmarkSource(DEFAULT_MODEL)
    cap = cv2.VideoCapture(args.camera)
    ok, frame = cap.read()
    if ok:
        print(f"frame {frame.shape[1]}x{frame.shape[0]} -> ASPECT should be ~{frame.shape[1] / frame.shape[0]:.3f}")

    t0 = time.monotonic()
    rec = None
    msg = "j / z / n to record, Esc to quit"
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if not args.no_mirror:
            frame = cv2.flip(frame, 1)
        now = int((time.monotonic() - t0) * 1000)
        hand = src.detect(frame, now)
        tr = tracked_tip(hand) if hand is not None else None

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if rec is None and key in KEYS:
            rec = {"label": KEYS[key], "start": now + COUNTDOWN_MS, "xy": [], "size": [], "mode": None, "hand": [], "frames": 0, "seen": 0, "shapes": Counter()}

        if rec is not None:
            if now >= rec["start"]:
                rec["frames"] += 1
                rec["seen"] += hand is not None
                rec["shapes"][tr[0] if tr else "-"] += 1
            if now >= rec["start"] and tr is not None:
                mode, tip, size = tr
                rec["mode"] = rec["mode"] or mode
                if mode == rec["mode"]:
                    rec["xy"].append(tip)
                    rec["size"].append(size)
                    rec["hand"].append(hand.handedness)
            if now >= rec["start"] + RECORD_MS:
                label, n = rec["label"], len(rec["xy"])
                if n < 15:
                    msg = (f"discarded: only {n} tracked frames | camera frames {rec['frames']}, "
                           f"hand seen {rec['seen']}, shapes {dict(rec['shapes'])}")
                elif label != "none" and rec["mode"] != label:
                    msg = f"discarded: handshape was {rec['mode']} mode, expected {label}"
                else:
                    samples.append({"label": label, "mode": rec["mode"], "path": np.array(rec["xy"]),
                                    "size": float(np.mean(rec["size"])),
                                    "handed": Counter(rec["hand"]).most_common(1)[0][0]})
                    joblib.dump(samples, out)
                    counts = Counter(s["label"] for s in samples)
                    msg = f"saved {label} | totals {dict(counts)}"
                print(msg)
                rec = None

        status = msg
        if rec is not None:
            status = f"GET READY ({rec['label']})" if now < rec["start"] else f"RECORDING {rec['label']}"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"shape: {tr[0] if tr else '-'}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.imshow("record motion", frame)

    cap.release()
    src.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()