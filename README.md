## Disclaimer

Disclaimer: This project is provided for educational purposes only. Use it only on systems you own or have explicit written authorization to test. The author assumes no liability for any misuse or damage arising from the use of this software.

# Phishing URL Detector

A small machine learning model that scores how likely a URL is to be a
phishing link, using only the URL string itself. No network calls, no WHOIS,
no page fetches: it can judge a link the moment it shows up in an email, a
chat message or a log line, before anyone clicks it.

## How it works in 3 lines

1. `features.py` turns a raw URL into 144 numbers: 48 hand-written lexical
   features (length and structure, raw IP hosts including IPv6 literals,
   `@` decoys, punycode, brand names outside the real domain, lure keywords
   like "verify" and "login", shorteners, odd ports, risky file extensions)
   plus 96 hashed character n-gram buckets over the hostname, which catch
   look-alike domains the hand-written rules miss.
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

| Metric | v1 (25 features) | v2 (144 features) |
| --- | --- | --- |
| Accuracy | 0.9628 | **0.9814** |
| Precision (of things it flags, how many really are phishing) | 0.9463 | **0.9769** |
| Recall (of all phishing, how much it catches) | 0.9088 | **0.9512** |
| F1 | 0.9272 | **0.9639** |
| ROC-AUC | 0.9896 | **0.9966** |
| False positives on legitimate URLs | 1,036 (1.82%) | **452 (0.79%)** |
| Missed phishing URLs | 1,833 | **982** |

Both columns come from the same split, the same seed and the same model
settings; only the feature set changed. `metrics.json` carries the v1 numbers
under `previous_release` so the comparison stays checkable.

![Confusion matrix](confusion_matrix.svg)

![Feature importance](feature_importance.svg)

## Does the gain survive a domain-grouped split?

The split above is stratified by label, so the same hostname can land in both
training and test data, and the 96 hashed hostname n-gram buckets could score
a URL by recognising its host rather than its shape. So the whole comparison
was re-run grouped by registrable domain: 214,983 distinct domains, 42,997 of
them on the test side, and no hostname on both sides. Seed 42, everything else
identical.

| Metric | v1 (25 features) | v2 (48 lexical) | v2 (48 + 96 n-grams) |
| --- | --- | --- | --- |
| Accuracy | 0.9526 | 0.9675 | **0.9678** |
| Recall | 0.8555 | 0.9053 | **0.9005** |
| False positives on legitimate URLs | 955 (1.64%) | 737 (1.26%) | **622 (1.07%)** |

The improvement survives: accuracy up 1.5 points, false positives down from
1.64% to 1.07%. It is smaller than the stratified split suggests, where the
false-positive rate falls 56%; that is what a grouped split does to a model
that has already seen the domains.

The middle column is the honest read on the n-grams. With the lexical
features alone, grouped accuracy is 96.75% against 96.78% with all 144: the
n-grams buy a slightly lower false-positive rate (1.26% to 1.07%) at a
slightly lower recall (90.5% to 90.1%). Most of the v1 to v2 gain is the
better lexical features, not the hostname hashing.

## Seed stability

Every number above uses seed 42. Re-running the stratified split on seeds 42,
1 and 2 gives v1 accuracy 96.30 / 96.18 / 96.05 (mean 96.18) and v2 98.14 /
98.11 / 98.07 (mean 98.11); mean recall 90.6% and 95.0%; mean false-positive
rate 1.86% and 0.78%. The spread inside a version is 0.25 points of accuracy
or less, well under the gap between the two versions.

## IPv6

Phishing URLs increasingly point at bare addresses instead of domain names,
and those addresses are now as likely to be IPv6 as IPv4. urllib's parser
raises `ValueError` on a malformed IPv6 bracket, which is exactly the kind of
input an attacker controls, so `features.py` parses the authority by hand and
never throws. It handles bracketed literals, literals with a port, literals
with a zone id, unterminated brackets, and bare `2001:db8::1/path` with no
scheme:

```
http://[2001:db8::1]/login          -> host 2001:db8::1, IPv6 flag set
http://[2001:db8::1]:8443/x         -> host 2001:db8::1, port 8443
http://[fe80::1%25eth0]/            -> zone id stripped before validation
http://[2001:db8::1                  -> unterminated bracket, still parsed
2001:db8::1/path                    -> bare literal, no scheme
```

`has_ipv6_host` and `host_is_ip_literal` are features in their own right: a
URL whose host is an address rather than a name is a red flag, and `predict.py`
says so in plain English. One honest caveat: the public training data has
essentially no IPv6-literal URLs, so the model has not learned that signal from
examples. It still scores those URLs sensibly (see the example below), because
the other features - lure keywords, scheme, port, path shape - keep working.
`test_features.py` pins the parsing behaviour so a future change cannot quietly
break it.

## Setup

```bash
git clone <this-repo>
cd phishing-url-detector
python -m venv .venv && source .venv/bin/activate   # optional but recommended
pip install -r requirements.txt
```

## Run it

Train the model first (one-time, about two minutes on one CPU), then score away:

```bash
python download_data.py   # downloads both datasets into ./data (first run only)
python train.py           # trains and saves phishing_detector.joblib

# Score one or more URLs:
python predict.py "http://paypal-secure.login-verify.tk/account/update"

# Interactive mode:
python predict.py
```

`train.py` caches the extracted feature matrix in `data/`, so a second run
skips the string work and goes straight to training. The cache key includes
the feature names, so editing `features.py` invalidates it automatically.

Example output:

```
$ python predict.py "http://paypal-secure.login-verify.tk/account/update?user=123" \
                    "https://github.com/moh666999" \
                    "http://[2001:db8::1]/account/verify"

http://paypal-secure.login-verify.tk/account/update?user=123
  -> PHISHING (phishing probability 99.99%)
  red flags: a known brand name appears in the host but the real domain is
  something else; 5 lure keyword(s) (login, verify, urgent, ...); no HTTPS;
  TLD with a high abuse rate

https://github.com/moh666999
  -> legitimate (phishing probability 4.33%)
  no lexical red flags

http://[2001:db8::1]/account/verify
  -> PHISHING (phishing probability 97.36%)
  red flags: host is a raw IPv6 address instead of a domain name; 2 lure
  keyword(s) (login, verify, urgent, ...); no HTTPS; uncommon TLD
```

The trained model itself is not committed: it is a build artifact and
`*.joblib` is gitignored. `train.py` recreates it along with `metrics.json`
(every number quoted in this README) and both plots.

Tests for the URL parser and the IPv6 cases:

```bash
python -m unittest test_features -v
```

## What the model deliberately does not know

- It reads the URL string only. A clean-looking URL hosting a phishing page
  will pass, and an ugly URL on a legitimate site can get flagged. Content
  and WHOIS features would push the scores higher but make the scorer slow
  and online-only.
- URL shorteners (`bit.ly`, `t.co`, ...) score high by design: hiding the
  destination is itself a red flag, so treat those verdicts as "expand
  before you trust".
- The two strongest features by permutation importance are `has_www` and
  `num_slashes`. Both are partly dataset structure (legitimate URLs in this
  data tend to be `www.` bare domains, phishing URLs tend to be deeper), so
  expect the real-world numbers to be somewhat lower than the test set.
  Treat the scores as a ranking, not a calibrated probability.
- It is a first-pass filter, the kind you would run on every link in an
  inbox before deciding what deserves a deeper look.
