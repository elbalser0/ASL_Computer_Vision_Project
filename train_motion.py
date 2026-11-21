# train_motion.py
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from motion import motion_features


def augment(path: np.ndarray, size: float, rng) -> np.ndarray:
    c = path.mean(axis=0)
    th = np.deg2rad(rng.uniform(-12, 12))
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    p = (path - c) @ rot.T * rng.uniform(0.9, 1.1, size=2) + c
    return p + rng.normal(0, 0.02 * size, p.shape)


def featurize(samples, copies, rng):
    X, y = [], []
    for s in samples:
        variants = [s["path"]] + [augment(s["path"], s["size"], rng) for _ in range(copies)]
        for p in variants:
            f = motion_features(p, s["size"], s["handed"])
            if f is not None:
                X.append(f)
                y.append(s["label"])
    return np.array(X), np.array(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/motion/samples.joblib")
    ap.add_argument("--out", default="models/motion_rf.joblib")
    ap.add_argument("--copies", type=int, default=15)
    args = ap.parse_args()

    samples = joblib.load(args.data)
    counts = Counter(s["label"] for s in samples)
    print("samples:", dict(counts))
    if min(counts.get(k, 0) for k in ("J", "Z", "none")) < 10:
        raise SystemExit("Need at least ~10 samples of each of J, Z, none.")

    rng = np.random.default_rng(0)
    labels = [s["label"] for s in samples]
    train, test = train_test_split(samples, test_size=0.25, stratify=labels, random_state=0)
    X_tr, y_tr = featurize(train, args.copies, rng)
    X_te, y_te = featurize(test, 0, rng)

    clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0).fit(X_tr, y_tr)
    print(classification_report(y_te, clf.predict(X_te)))

    X_all, y_all = featurize(samples, args.copies, rng)
    clf.fit(X_all, y_all)  # final model on everything
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()