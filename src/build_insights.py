"""Train the final rubert-tiny2 model on all 1000 labeled reviews and apply it to every negative review.

Output:
  models/rubert_tiny2_aspects.pt                     fine-tuned weights (not committed, ~115 MB)
  reports/aspect_share.csv                           share of negative reviews mentioning each aspect
  reports/aspect_share_by_rating.csv                 the same split by 1 and 2 stars
  reports/aspect_cooccurrence.csv                    how often aspects appear together
  reports/figures/aspect_share.png
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bert_model import BertAspectModel
from common import ASPECTS, ASPECTS_RU, ROOT, SEED, load_labeled

THRESHOLD = 0.5


def main():
    df, y = load_labeled()
    model = BertAspectModel(len(ASPECTS), seed=SEED).fit(df["text"], y)
    (ROOT / "models").mkdir(exist_ok=True)
    model.save(ROOT / "models/rubert_tiny2_aspects.pt")

    neg = pd.read_parquet(ROOT / "data/processed/negative_reviews.parquet")
    labeled_ids = set(df["review_id"])
    neg = neg[~neg["review_id"].isin(labeled_ids)].reset_index(drop=True)  # score only unseen reviews
    print(f"scoring {len(neg):,} unlabeled negative reviews", flush=True)
    proba = model.predict_proba(neg["text"])
    pred = (proba >= THRESHOLD).astype(int)
    for j, a in enumerate(ASPECTS):
        neg[a] = pred[:, j]
    neg[["review_id", "nm_id", "rating"] + ASPECTS].to_parquet(ROOT / "data/processed/negative_reviews_scored.parquet", index=False)

    share = pd.DataFrame({
        "aspect": ASPECTS,
        "aspect_ru": [ASPECTS_RU[a] for a in ASPECTS],
        "share_predicted": pred.mean(0),
        "share_labeled_sample": y.mean(0),
    }).sort_values("share_predicted", ascending=False)
    share.to_csv(ROOT / "reports/aspect_share.csv", index=False)
    print(share.round(3).to_string(index=False))
    print(f"reviews with no aspect predicted: {(pred.sum(1) == 0).mean():.3f}")

    neg.groupby("rating")[ASPECTS].mean().T.to_csv(ROOT / "reports/aspect_share_by_rating.csv")
    co = pd.DataFrame(pred.T @ pred, index=ASPECTS, columns=ASPECTS)
    co.to_csv(ROOT / "reports/aspect_cooccurrence.csv")

    fig, ax = plt.subplots(figsize=(8, 4.2))
    s = share.sort_values("share_predicted")
    ax.barh(s["aspect_ru"], s["share_predicted"] * 100, color="#3b6ea5")
    for i, v in enumerate(s["share_predicted"] * 100):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("% негативных отзывов (1-2 звезды), в которых модель нашла аспект")
    ax.set_title(f"Причины жалоб в {len(neg):,} отзывах Wildberries".replace(",", " "))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "reports/figures/aspect_share.png", dpi=150)


if __name__ == "__main__":
    main()
