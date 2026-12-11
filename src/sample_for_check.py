"""Draw a fixed random sample of 100 labeled reviews for manual verification of the LLM annotation.

Fill the columns *_manual with 0/1 in data/labels/manual_check.csv, then run with --score
to get per-aspect agreement (share of matching labels and Cohen's kappa).
"""
import sys

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import ASPECTS, ROOT, load_labeled

CHECK_PATH = ROOT / "data/labels/manual_check.csv"


def make_sample():
    df, _ = load_labeled()
    sample = df.sample(n=100, random_state=7)[["review_id", "text"] + ASPECTS]
    for a in ASPECTS:
        sample[f"{a}_manual"] = ""
    sample.to_csv(CHECK_PATH, index=False)
    print(f"saved {CHECK_PATH}")


def score():
    s = pd.read_csv(CHECK_PATH)
    for a in ASPECTS:
        agree = (s[a] == s[f"{a}_manual"]).mean()
        kappa = cohen_kappa_score(s[a], s[f"{a}_manual"])
        print(f"{a:28s} agreement {agree:.2f}  kappa {kappa:.2f}")


if __name__ == "__main__":
    score() if "--score" in sys.argv else make_sample()
