from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python.vision.hand_landmarker import HandLandmarker
from mediapipe.tasks.python import BaseOptions, vision
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from interface import HandLandmarks
from labels import STATIC_LETTERS
from landmarks import DEFAULT_MODEL
from recognizers import static_features

IMG_EXT = {".jpg", ".jpeg", ".png"}


def make_detector() -> HandLandmarker:
    opts = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(DEFAULT_MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(opts)


def extract(detector, path: Path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        return None
    rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.hand_landmarks:
        return None
    pts = np.array([[p.x, p.y, p.z] for p in res.hand_landmarks[0]], dtype=np.float32)
    handed = res.handedness[0][0].category_name if res.handedness else "Right"
    return static_features(HandLandmarks(pts, handed, 0)), handed


def build_dataset(data_dir: Path, per_class: int):
    letters = set(STATIC_LETTERS)
    rng = np.random.default_rng(0)
    X, y, hands = [], [], Counter()
    with make_detector() as detector:
        for folder in sorted(p for p in data_dir.iterdir() if p.is_dir()):
            label = folder.name.upper()
            if label not in letters:
                print(f"skipping folder {folder.name!r} (not a static letter)")
                continue
            imgs = [p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT]
            if per_class:
                imgs = [imgs[i] for i in rng.permutation(len(imgs))[:per_class]]
            ok = 0
            for img in imgs:
                out = extract(detector, img)
                if out is None:
                    continue
                feats, handed = out
                X.append(feats); y.append(label); hands[handed] += 1; ok += 1
            print(f"{label}: {ok}/{len(imgs)} images had a hand")
    print("handedness counts:", dict(hands))
    return np.array(X), np.array(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing A/, B/, C/ ...")
    ap.add_argument("--out", default="models/static_rf.joblib")
    ap.add_argument("--cache", default="data/static_features.npz")
    ap.add_argument("--per-class", type=int, default=0, help="limit images per letter (0 = all)")
    ap.add_argument("--extra", default="data/static_own.joblib", help="own samples from record_static.py")
    ap.add_argument("--extra-weight", type=int, default=5, help="repeat own samples this many times")
    args = ap.parse_args()

    cache = Path(args.cache)
    if cache.exists():
        z = np.load(cache)
        X, y = z["X"], z["y"]
        print(f"loaded cached features from {cache}")
    else:
        X, y = build_dataset(Path(args.data), args.per_class)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, X=X, y=y)

    # Own samples from record_static.py are stored as raw landmarks and featurized here, so they
    # never go stale when static_features() changes. They are repeated --extra-weight times so a
    # few hundred of them are not drowned out by the dataset.
    if args.extra and Path(args.extra).exists():
        own = joblib.load(args.extra)
        X_own = np.array([static_features(HandLandmarks(s["points"], s["handed"], 0)) for s in own])
        y_own = np.array([s["label"] for s in own])
        print(f"own samples: {dict(Counter(y_own))} (x{args.extra_weight})")
        X = np.vstack([X] + [X_own] * args.extra_weight)
        y = np.concatenate([y] + [y_own] * args.extra_weight)

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0)
    clf.fit(X_tr, y_tr)
    print(classification_report(y_te, clf.predict(X_te)))

    clf.fit(X, y)  # final model on all data
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()