"""Download the training data into ./data.

Two sources:

1. PhiUSIIL Phishing URL Dataset (UCI ML Repository #967) - the phishing
   examples, plus bare-domain legitimate URLs.
   Citation: Prasad, A. & Chandra, S. (2024). PhiUSIIL: A Diverse Security
   Profile Empowered Phishing URL Detection Framework Based on Similarity
   Index and Incremental Learning. Computers & Security, 136, 103545.

2. faizann24 malicious-URL dataset - used ONLY for its `good` URLs, most
   of which are deep links (real paths and query strings). Without these,
   the model learns a shortcut: "has a path = phishing", because every
   legitimate URL in PhiUSIIL is a bare domain.
   https://github.com/faizann24/Using-machine-learning-to-detect-malicious-URLs
"""

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

PHIUSIIL_URL = (
    "https://archive.ics.uci.edu/static/public/967/"
    "phiusiil+phishing+url+dataset.zip"
)
PHIUSIIL_CSV = "PhiUSIIL_Phishing_URL_Dataset.csv"

FAIZANN24_URL = (
    "https://raw.githubusercontent.com/faizann24/"
    "Using-machine-learning-to-detect-malicious-URLs/master/data/data.csv"
)
FAIZANN24_CSV = "faizann24_urls.csv"


def _fetch(url: str) -> bytes:
    print(f"downloading {url} ...")
    with urllib.request.urlopen(url, timeout=300) as resp:
        return resp.read()


def main():
    DATA_DIR.mkdir(exist_ok=True)

    phiusiil = DATA_DIR / PHIUSIIL_CSV
    if phiusiil.exists():
        print(f"already have {phiusiil}")
    else:
        payload = _fetch(PHIUSIIL_URL)
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            zf.extract(PHIUSIIL_CSV, DATA_DIR)
        print(f"saved {phiusiil} ({phiusiil.stat().st_size / 1e6:.1f} MB)")

    faiz = DATA_DIR / FAIZANN24_CSV
    if faiz.exists():
        print(f"already have {faiz}")
    else:
        faiz.write_bytes(_fetch(FAIZANN24_URL))
        print(f"saved {faiz} ({faiz.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    sys.exit(main())
