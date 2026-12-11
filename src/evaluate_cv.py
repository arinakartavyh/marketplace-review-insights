"""5-fold cross-validation of three approaches on the 1000 labeled reviews.

Hyperparameters are fixed in advance (no tuning on the test folds); threshold is 0.5 for all models.
Output: reports/cv_metrics.csv, reports/cv_per_aspect.csv
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import KFold

from bert_model import BertAspectModel
from common import ASPECTS, N_FOLDS, ROOT, SEED, load_labeled
from rules_baseline import predict_rules
from tfidf_baseline import TfidfLogReg

THRESHOLD = 0.5


def scores(y_true, y_pred):
    return {
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "micro_precision": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "micro_recall": recall_score(y_true, y_pred, average="micro", zero_division=0),
        "exact_match": float((y_true == y_pred).all(1).mean()),
    }


def main(models=("rules", "tfidf", "bert")):
    df, y = load_labeled()
    texts = df["text"].to_numpy()
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    rows, per_aspect = [], []
    oof = {m: np.zeros_like(y) for m in models}
    for fold, (tr, te) in enumerate(kf.split(texts)):
        print(f"fold {fold + 1}/{N_FOLDS}: train {len(tr)}, test {len(te)}", flush=True)
        for name in models:
            t0 = time.time()
            if name == "rules":
                pred = predict_rules(texts[te])
            elif name == "tfidf":
                pred = (TfidfLogReg().fit(texts[tr], y[tr]).predict_proba(texts[te]) >= THRESHOLD).astype(int)
            else:
                model = BertAspectModel(len(ASPECTS), seed=SEED + fold).fit(texts[tr], y[tr])
                pred = (model.predict_proba(texts[te]) >= THRESHOLD).astype(int)
            oof[name][te] = pred
            rows.append({"model": name, "fold": fold, **scores(y[te], pred), "seconds": time.time() - t0})
            print(f"  {name}: micro-F1 {rows[-1]['micro_f1']:.3f}, macro-F1 {rows[-1]['macro_f1']:.3f}", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(ROOT / "reports/cv_folds.csv", index=False)
    summary = res.groupby("model").agg(["mean", "std"]).drop(columns=["fold"])
    summary.to_csv(ROOT / "reports/cv_metrics.csv")
    print(summary.round(3).to_string())
    for name in models:
        f1 = f1_score(y, oof[name], average=None, zero_division=0)
        for a, v in zip(ASPECTS, f1):
            per_aspect.append({"model": name, "aspect": a, "support": int(y[:, ASPECTS.index(a)].sum()), "f1_oof": v})
    pa = pd.DataFrame(per_aspect).pivot(index=["aspect", "support"], columns="model", values="f1_oof")
    pa.to_csv(ROOT / "reports/cv_per_aspect.csv")
    print(pa.round(3).to_string())


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or ("rules", "tfidf", "bert"))
