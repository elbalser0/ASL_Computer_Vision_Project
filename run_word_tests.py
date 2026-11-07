"""End-to-end word tests.

1) simulate -- sanity-check the caption logic with synthetic prediction streams
   (no camera/models needed):
       python scripts/run_word_tests.py simulate
2) score -- score live trials recorded by the team. Fill a CSV with columns
   word,output,seconds  (one row per attempt), then:
       python scripts/run_word_tests.py score results/live_trials.csv
   Reports word accuracy, letter accuracy (1 - CER) and mean time per word.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from asl.captions import CaptionBuilder, CaptionConfig  # noqa: E402
from asl.interface import Prediction  # noqa: E402
from asl.labels import MOTION_LETTERS  # noqa: E402

FRAME_MS = 33  # ~30 fps


def load_words(path: Path) -> list[str]:
    return [l.strip().upper() for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")]


def synth_stream(word: str, hold_ms=800, gap_ms=400, conf=0.9, noise_every=0):
    """Yield (pred, hand_present, t_ms) frames for fingerspelling `word`."""
    t = 0
    prev = None
    for i, ch in enumerate(word):
        if ch == prev or (i > 0 and ch not in MOTION_LETTERS):
            # short relax between letters (required for doubles); hand still visible
            for _ in range(gap_ms // FRAME_MS):
                yield None, True, t
                t += FRAME_MS
        if ch in MOTION_LETTERS:
            # motion detector fires a single event at gesture end
            for _ in range(10):
                yield None, True, t
                t += FRAME_MS
            yield Prediction(ch, conf, "motion", t), True, t
            t += FRAME_MS
        else:
            n = hold_ms // FRAME_MS
            for k in range(n):
                p = Prediction(ch, conf, "static", t)
                if noise_every and k % noise_every == noise_every - 1:
                    p = Prediction(ch, 0.4, "static", t)  # low-confidence blip
                yield p, True, t
                t += FRAME_MS
        prev = ch
    # drop hand -> word gap
    for _ in range(2000 // FRAME_MS):
        yield None, False, t
        t += FRAME_MS


def simulate(words: list[str]) -> int:
    fails = 0
    for w in words:
        cb = CaptionBuilder(CaptionConfig())
        for pred, hand, t in synth_stream(w):
            cb.update(pred, hand, t)
        out = cb.text.strip()
        ok = out == w
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {w:<8} -> {out!r}")
    print(f"\n{len(words) - fails}/{len(words)} passed")
    return 1 if fails else 0


def edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, dp[0] = dp[0], i
        for j, cb in enumerate(b, 1):
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))
    return dp[-1]


def score(csv_path: Path) -> int:
    rows = list(csv.DictReader(open(csv_path)))
    if not rows:
        print("no rows")
        return 1
    correct = errs = chars = 0
    secs = []
    for r in rows:
        w, o = r["word"].strip().upper(), r["output"].strip().upper()
        correct += w == o
        errs += edit_distance(w, o)
        chars += len(w)
        if r.get("seconds"):
            secs.append(float(r["seconds"]))
    n = len(rows)
    print(f"attempts:        {n}")
    print(f"word accuracy:   {correct / n:.1%}")
    print(f"letter accuracy: {1 - errs / chars:.1%}  (1 - character error rate)")
    if secs:
        print(f"mean time/word:  {sum(secs) / len(secs):.1f} s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("--words", default=str(ROOT / "tests" / "word_cases.txt"))
    c = sub.add_parser("score")
    c.add_argument("csv")
    a = ap.parse_args()
    if a.cmd == "simulate":
        return simulate(load_words(Path(a.words)))
    return score(Path(a.csv))


if __name__ == "__main__":
    raise SystemExit(main())
