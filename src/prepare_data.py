"""Extract negative reviews (1-2 stars) from a Wildberries feedback shard.

Source: nyuuzyou/wb-feedbacks (Hugging Face, CC0), file feedbacks-09.json.zst.
Output:
  data/processed/negative_reviews.parquet  all cleaned negative reviews
  data/labels/to_label.csv                 random sample for annotation
"""
import io
import json
import re
from pathlib import Path

import pandas as pd
import zstandard

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/feedbacks-09.json.zst"
SEED = 42
SAMPLE_SIZE = 1000
MIN_CHARS = 30
MAX_PER_PRODUCT = 3  # limit reviews per product so one item does not dominate the sample


def read_shard(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, "rb") as f:
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8")
        for line in reader:
            d = json.loads(line)
            rows.append((d["nmId"], d["productValuation"], d.get("text") or ""))
    return pd.DataFrame(rows, columns=["nm_id", "rating", "text"])


def clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def main() -> None:
    df = read_shard(RAW)
    print(f"all reviews: {len(df):,}")
    print(df["rating"].value_counts().sort_index().to_string())

    neg = df[df["rating"] <= 2].copy()
    neg["text"] = neg["text"].map(clean)
    neg = neg[neg["text"].str.len() >= MIN_CHARS]
    neg = neg.drop_duplicates(subset="text").reset_index(drop=True)
    neg["review_id"] = neg.index
    print(f"negative reviews with text >= {MIN_CHARS} chars, deduplicated: {len(neg):,}")
    neg.to_parquet(ROOT / "data/processed/negative_reviews.parquet", index=False)

    capped = (
        neg.sample(frac=1, random_state=SEED)
        .groupby("nm_id", group_keys=False)
        .head(MAX_PER_PRODUCT)
    )
    sample = capped.sample(n=SAMPLE_SIZE, random_state=SEED)
    sample[["review_id", "nm_id", "rating", "text"]].to_csv(ROOT / "data/labels/to_label.csv", index=False)
    print(f"annotation sample: {len(sample)} reviews from {sample['nm_id'].nunique()} products")


if __name__ == "__main__":
    main()
