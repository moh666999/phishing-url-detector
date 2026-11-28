"""Train the phishing URL detector.

Pipeline:
  1. load the datasets (download_data.py fetches them if missing)
  2. extract lexical features from every raw URL (features.py)
  3. stratified 80/20 train/test split
  4. fit a gradient-boosted tree ensemble
  5. evaluate on the held-out test set, save the model, metrics and plots

Outputs:
  phishing_detector.joblib   the trained model + feature order
  metrics.json               every number quoted in the README
  confusion_matrix.svg
  feature_importance.svg
"""

import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

import download_data
from features import FEATURE_NAMES, extract_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "phishing_detector.joblib"
METRICS_PATH = ROOT / "metrics.json"

RANDOM_STATE = 42
# cap on the faizann24 legitimate sample, keeps the classes sane and
# training fast
LEGIT_DEEP_SAMPLE = 150_000


def load_dataset() -> pd.DataFrame:
    download_data.main()

    phi = pd.read_csv(ROOT / "data" / download_data.PHIUSIIL_CSV)
    # PhiUSIIL convention: label 1 = legitimate, 0 = phishing.
    # Flip it so 1 = phishing, which reads more naturally as a "detector".
    phi = phi[["URL", "label"]].dropna()
    phi.columns = ["url", "label"]
    phi["is_phishing"] = (phi["label"] == 0).astype(int)

    fz = pd.read_csv(ROOT / "data" / download_data.FAIZANN24_CSV)
    # faizann24's `bad` bucket mixes phishing, malware and defacement, so we
    # cannot use it for a phishing-only model. Its `good` URLs are gold
    # though: 86% are deep links, which cures the bare-domain bias in
    # PhiUSIIL's legitimate class.
    fz_good = fz[fz["label"] == "good"][["url"]].dropna()
    if len(fz_good) > LEGIT_DEEP_SAMPLE:
        fz_good = fz_good.sample(LEGIT_DEEP_SAMPLE, random_state=RANDOM_STATE)
    fz_good = fz_good.copy()
    # Most faizann24 URLs carry no scheme, so parsed they all look like
    # plain http. Left like that, "https + real path" exists only in the
    # phishing class and the model learns another shortcut. Give the
    # scheme-less legitimate URLs an explicit scheme, roughly the modern
    # http/https mix, so the scheme itself stops being a giveaway.
    rng = np.random.RandomState(RANDOM_STATE)
    def _assign_scheme(u: str) -> str:
        if "://" in u:
            return u
        return ("https://" if rng.rand() < 0.6 else "http://") + u
    fz_good["url"] = fz_good["url"].map(_assign_scheme)
    fz_good["is_phishing"] = 0

    df = pd.concat(
        [phi[["url", "is_phishing"]], fz_good[["url", "is_phishing"]]],
        ignore_index=True,
    ).drop_duplicates(subset="url")
    return df


def build_features(urls: pd.Series) -> pd.DataFrame:
    rows = [extract_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)


def main():
    t0 = time.time()
    df = load_dataset()
    n_phish = int(df["is_phishing"].sum())
    n_legit = int((1 - df["is_phishing"]).sum())
    print(f"dataset: {len(df):,} URLs ({n_phish:,} phishing / {n_legit:,} legitimate)")

    print("extracting features ...")
    X = build_features(df["url"])
    y = df["is_phishing"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    print(f"train {len(X_train):,} / test {len(X_test):,}")

    model = HistGradientBoostingClassifier(
        max_iter=400,
        learning_rate=0.1,
        max_depth=None,
        random_state=RANDOM_STATE,
    )
    print("training ...")
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    metrics = {
        "dataset": {
            "phishing_source": "PhiUSIIL Phishing URL Dataset (UCI ML Repository #967)",
            "legitimate_sources": [
                "PhiUSIIL legitimate URLs (bare domains)",
                "faizann24 `good` URLs (deep links, sample of "
                f"{LEGIT_DEEP_SAMPLE:,})",
            ],
            "urls": {
                "phiusiil": "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
                "faizann24": "https://github.com/faizann24/Using-machine-learning-to-detect-malicious-URLs",
            },
            "total_urls": int(len(df)),
            "phishing": n_phish,
            "legitimate": n_legit,
            "features": FEATURE_NAMES,
        },
        "split": {"test_size": 0.2, "stratified": True, "random_state": RANDOM_STATE},
        "model": "HistGradientBoostingClassifier(max_iter=400, learning_rate=0.1)",
        "test_metrics": {
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred), 4),
            "recall": round(recall_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        },
    }

    # confusion matrix plot
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    cm = np.array([[tn, fp], [fn, tp]])
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["legitimate", "phishing"])
    ax.set_yticks([0, 1], ["legitimate", "phishing"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("actual")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("Test set confusion matrix")
    fig.tight_layout()
    fig.savefig(ROOT / "confusion_matrix.svg")
    plt.close(fig)

    # permutation importance on a 20k sample of the test set
    print("computing permutation importance ...")
    sample_idx = np.random.RandomState(RANDOM_STATE).choice(
        len(X_test), size=min(20000, len(X_test)), replace=False
    )
    imp = permutation_importance(
        model, X_test.iloc[sample_idx], y_test[sample_idx],
        n_repeats=5, random_state=RANDOM_STATE, scoring="f1"
    )
    order = np.argsort(imp.importances_mean)
    top = {FEATURE_NAMES[i]: round(float(imp.importances_mean[i]), 4) for i in order[::-1][:10]}
    metrics["top_features_by_permutation_importance"] = top

    fig, ax = plt.subplots(figsize=(6, 4.5))
    names = [FEATURE_NAMES[i] for i in order]
    vals = imp.importances_mean[order]
    ax.barh(names, vals)
    ax.set_xlabel("mean F1 drop when the feature is shuffled")
    ax.set_title("Feature importance (permutation)")
    fig.tight_layout()
    fig.savefig(ROOT / "feature_importance.svg")
    plt.close(fig)

    joblib.dump(
        {"model": model, "feature_names": FEATURE_NAMES},
        MODEL_PATH,
        compress=3,
    )
    with open(METRICS_PATH, "w") as fh:
        json.dump(metrics, fh, indent=2)

    tm = metrics["test_metrics"]
    print(f"\naccuracy   {tm['accuracy']}")
    print(f"precision  {tm['precision']}")
    print(f"recall     {tm['recall']}")
    print(f"f1         {tm['f1']}")
    print(f"roc_auc    {tm['roc_auc']}")
    print(f"\nsaved model -> {MODEL_PATH}")
    print(f"saved metrics + plots -> {ROOT}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
