from __future__ import annotations      # allow newer type hints

import argparse             # command line options
import csv                  # read results files
import sys                  # python system helper tools
from pathlib import Path    # work with file paths

ROOT = Path(__file__).resolve().parent      # repo main folder
sys.path.insert(0, str(ROOT))               # let imports find modules

from captions import CaptionBuilder, CaptionConfig      # caption building rule classes
from interface import Prediction                        # the guess data class
from labels import MOTION_LETTERS                       # J and Z

FRAME_MS = 33       # about 30 fps


# Read the list of test words

def load_words(path: Path) -> list[str]:                                                                        # read word file
    return [l.strip().upper() for l in path.read_text().splitlines() if l.strip() and not l.startswith("#")]    # skip blanks and notes


# Make fake frames for one word

def synth_stream(word: str, hold_ms=800, gap_ms=400, conf=0.9, noise_every=0):      # fake signing frames
    t = 0                                                                           # remember the start time
    prev = None                                                                     # no previous letter yet
    for i, ch in enumerate(word):                                                   # loop over each letter
        if ch == prev or (i > 0 and ch not in MOTION_LETTERS):                      # needs a pause
            for _ in range(gap_ms // FRAME_MS):                                     # frames for the pause
                yield None, True, t                                                 # hand but no guess
                t += FRAME_MS                                                       # next frame time
        if ch in MOTION_LETTERS:                                                    # J or Z
            for _ in range(10):                                                     # motion in progress
                yield None, True, t                                                 # no guess yet
                t += FRAME_MS                                                       # next frame time
            yield Prediction(ch, conf, "motion", t), True, t                        # one motion event
            t += FRAME_MS                                                           # next frame time
        else:                                                                       # it is a static letter
            n = hold_ms // FRAME_MS                                                 # frames to hold
            for k in range(n):                                                      # each held frame
                p = Prediction(ch, conf, "static", t)                               # a steady strong guess
                if noise_every and k % noise_every == noise_every - 1:              # add some noise
                    p = Prediction(ch, 0.4, "static", t)                            # weak guess blip
                yield p, True, t                                                    # send the frame
                t += FRAME_MS                                                       # next frame time
        prev = ch                                                                   # remember this letter
    for _ in range(2000 // FRAME_MS):                                               # hand leaves frame
        yield None, False, t                                                        # no hand frame
        t += FRAME_MS                                                               # next frame time


# Check caption rules with fake frames

def simulate(words: list[str]) -> int:                              # run fake tests
    fails = 0                                                       # failed word count
    for w in words:                                                 # each test word
        cb = CaptionBuilder(CaptionConfig())                        # fresh caption builder
        for pred, hand, t in synth_stream(w):                       # each fake frame
            cb.update(pred, hand, t)                                # feed the frame
        out = cb.text.strip()                                       # get the final caption
        ok = out == w                                               # did it match
        fails += not ok                                             # count the failed words
        print(f"{'PASS' if ok else 'FAIL'}  {w:<8} -> {out!r}")     # print the result
    print(f"\n{len(words) - fails}/{len(words)} passed")            # print the total
    return 1 if fails else 0                                        # error code if fails


# Count letter mistakes between two words

def edit_distance(a: str, b: str) -> int:                                               # count letter edits
    dp = list(range(len(b) + 1))                                                        # first table row
    for i, ca in enumerate(a, 1):                                                       # each letter of a
        prev, dp[0] = dp[0], i                                                          # start new row
        for j, cb in enumerate(b, 1):                                                   # each letter of b
            prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb))       # pick the cheapest edit
    return dp[-1]                                                                       # return total edit count


# Score real live trials from CSV

def score(csv_path: Path) -> int:                                                       # score live results
    rows = list(csv.DictReader(open(csv_path)))                                         # read all rows
    if not rows:                                                                        # file is empty
        print("no rows")                                                                # tell the user
        return 1                                                                        # exit with error
    correct = errs = chars = 0                                                          # start the counters
    secs = []                                                                           # time per word
    for r in rows:                                                                      # loop over each attempt
        w, o = r["word"].strip().upper(), r["output"].strip().upper()                   # target and output
        correct += w == o                                                               # count exact matches
        errs += edit_distance(w, o)                                                     # count letter errors
        chars += len(w)                                                                 # count target letters
        if r.get("seconds"):                                                            # time was recorded
            secs.append(float(r["seconds"]))                                            # save the time
    n = len(rows)                                                                       # number of attempts
    print(f"attempts:        {n}")                                                      # show attempt count
    print(f"word accuracy:   {correct / n:.1%}")                                        # show word accuracy
    print(f"letter accuracy: {1 - errs / chars:.1%}  (1 - character error rate)")       # show letter accuracy
    if secs:                                                                            # have time data
        print(f"mean time/word:  {sum(secs) / len(secs):.1f} s")                        # show average time
    return 0                                                                            # exit with success


# Pick simulate or score from command

def main() -> int:                                                      # script entry point
    ap = argparse.ArgumentParser()                                      # make the option parser
    sub = ap.add_subparsers(dest="cmd", required=True)                  # two sub commands
    s = sub.add_parser("simulate")                                      # add the simulate command
    s.add_argument("--words", default=str(ROOT / "word_cases.txt"))     # word list file
    c = sub.add_parser("score")                                         # add the score command
    c.add_argument("csv")                                               # results file path
    a = ap.parse_args()                                                 # read the options
    if a.cmd == "simulate":                                             # simulate was chosen
        return simulate(load_words(Path(a.words)))                      # run fake tests
    return score(Path(a.csv))                                           # score live results


if __name__ == "__main__":      # run as a script
    raise SystemExit(main())    # start the script
