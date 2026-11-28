# Phishing URL Detector

A small machine learning model that scores how likely a URL is to be a
phishing link, using only the URL string itself. No network calls, no WHOIS,
no page fetches: it can judge a link the moment it shows up in an email, a
chat message or a log line, before anyone clicks it.

## How it works in 3 lines

1. `features.py` turns a raw URL into 25 lexical features: length and
   structure, plus classic red flags (raw IP host, `@` decoys, punycode,
   brand names outside the real domain, lure keywords like "verify" and
   "login", URL shorteners, odd ports).
2. `train.py` trains a gradient-boosted tree ensemble
   (scikit-learn's `HistGradientBoostingClassifier`) on ~385k labeled URLs
   from two public datasets, then evaluates it on a held-out test split.
3. `predict.py` scores any URL you paste and prints the probability plus the
   specific red flags that fired, so a human can see *why*.

## The data

| Source | What we take from it | Why |
| --- | --- | --- |
| [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) (UCI ML Repository #967, 2024) | All of it: 134,850 legitimate + 100,945 phishing URLs | The core dataset, published with *Computers & Security* |
| [faizann24 malicious-URL dataset](https://github.com/faizann24/Using-machine-learning-to-detect-malicious-URLs) | A 150,000 sample of its `good` URLs only | Its legitimate URLs are deep links (86% have real paths), which fixes a bias described below |

Final training set after dedup: **385,366 URLs** (100,520 phishing /
284,846 legitimate), split 80/20 stratified.

Two data traps this project had to fix, because both made the model look
great on paper and useless in the real world:

1. **Bare-domain bias.** Every legitimate URL in PhiUSIIL is a bare domain
   (`https://www.example.com`, no path). Trained on that alone, the model
   learns "has a path = phishing" and flags `https://github.com/<you>` as
   100% phishing. The faizann24 legitimate deep links break that shortcut.
2. **Scheme shortcut.** PhiUSIIL's legitimate URLs are 100% HTTPS, and the
   faizann24 URLs carry no scheme at all (which parses as HTTP). Left like
   that, "https with a path" exists only in the phishing class. The
   scheme-less legitimate URLs get an explicit `http://` or `https://`
   prefix (roughly the modern 40/60 mix) so the scheme stops being a
   giveaway on its own.

## Results

Held-out test set: 77,074 URLs the model never saw in training.

| Metric | Score |
| --- | --- |
| Accuracy | 0.9628 |
| Precision (of things it flags, how many really are phishing) | 0.9463 |
| Recall (of all phishing, how much it catches) | 0.9088 |
| F1 | 0.9272 |
| ROC-AUC | 0.9896 |

False-positive rate on legitimate URLs: 1.8%.

![Confusion matrix](confusion_matrix.svg)

![Feature importance](feature_importance.svg)

## Setup

```bash
git clone <this-repo>
cd phishing-url-detector
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

## Run it

Train the model first (one-time, about 2 minutes), then score away:

```bash
python download_data.py   # downloads both datasets into ./data (first run only)
python train.py           # trains and saves phishing_detector.joblib

# Score one or more URLs:
python predict.py "http://paypal-secure.login-verify.tk/account/update"

# Interactive mode:
python predict.py
```

Example output:

```
$ python predict.py "http://paypal-secure.login-verify.tk/account/update?user=123" "https://github.com/moh666999"

http://paypal-secure.login-verify.tk/account/update?user=123
  -> PHISHING (phishing probability 100.00%)
  red flags: a known brand name appears in the host but the real domain is
  something else; 5 lure keyword(s) (login, verify, urgent, ...); no HTTPS;
  uncommon TLD

https://github.com/moh666999
  -> legitimate (phishing probability 3.55%)
  no lexical red flags
```

The trained model itself is not committed: it is a build artifact and
`*.joblib` is gitignored. `train.py` recreates it along with `metrics.json`
(every number quoted in this README) and both plots.

## What the model deliberately does not know

- It reads the URL string only. A clean-looking URL hosting a phishing page
  will pass, and an ugly URL on a legitimate site can get flagged. Content
  and WHOIS features would push the scores higher but make the scorer slow
  and online-only.
- URL shorteners (`bit.ly`, `t.co`, ...) score high by design: hiding the
  destination is itself a red flag, so treat those verdicts as "expand
  before you trust".
- It is a first-pass filter, the kind you would run on every link in an
  inbox before deciding what deserves a deeper look.
