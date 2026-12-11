"""Predict complaint aspects for arbitrary review texts with the fine-tuned model.

Usage: python src/predict.py "Пришёл не тот размер, ещё и коробка мятая"
Requires models/rubert_tiny2_aspects.pt (created by src/build_insights.py).
"""
import sys

from bert_model import BertAspectModel
from common import ASPECTS, ASPECTS_RU, ROOT

THRESHOLD = 0.5


def main(texts):
    model = BertAspectModel(len(ASPECTS)).load(ROOT / "models/rubert_tiny2_aspects.pt")
    for text, proba in zip(texts, model.predict_proba(texts)):
        found = [f"{ASPECTS_RU[a]} ({p:.2f})" for a, p in zip(ASPECTS, proba) if p >= THRESHOLD]
        print(f"{text}\n  -> {'; '.join(found) or 'аспект не найден'}\n")


if __name__ == "__main__":
    main(sys.argv[1:] or ["Пришёл не тот размер, ещё и коробка мятая", "Ткань тонкая, после стирки катышки"])
