"""Score URLs with the trained phishing detector.

Usage:
  python predict.py "http://paypal-secure.example.com/verify"
  python predict.py "http://[2001:db8::1]/account/verify"
  python predict.py url1 url2 url3
  python predict.py            # interactive: paste URLs, blank line to quit

If the model file is missing, run `python train.py` first.
"""

import sys
from pathlib import Path

import joblib
import numpy as np

from features import explain, extract_features

MODEL_PATH = Path(__file__).resolve().parent / "phishing_detector.joblib"

PHISHING_THRESHOLD = 0.5


def load():
    if not MODEL_PATH.exists():
        sys.exit("model not found - run `python train.py` first")
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle["feature_names"]


def score(model, feature_names, url: str) -> float:
    feats = extract_features(url)
    X = np.array([[feats[name] for name in feature_names]], dtype=np.float32)
    return float(model.predict_proba(X)[0, 1])


def report(model, feature_names, url: str):
    p = score(model, feature_names, url)
    verdict = "PHISHING" if p >= PHISHING_THRESHOLD else "legitimate"
    print(f"\n{url}")
    print(f"  -> {verdict} (phishing probability {p:.2%})")
    reasons = explain(url)
    if reasons:
        print("  red flags: " + "; ".join(reasons))
    else:
        print("  no lexical red flags")


def main():
    model, feature_names = load()
    urls = sys.argv[1:]
    if urls:
        for u in urls:
            report(model, feature_names, u)
        return
    print("paste a URL and hit enter (blank line to quit)")
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            break
        report(model, feature_names, line)


if __name__ == "__main__":
    main()
