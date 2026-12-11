"""Shared constants and helpers."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = ROOT / "data/labels/labels.csv"
SEED = 42
N_FOLDS = 5

ASPECTS = [
    "size_fit",
    "quality",
    "defect_on_arrival",
    "not_as_described",
    "wrong_or_incomplete",
    "delivery_packaging_service",
    "price_value",
]

ASPECTS_RU = {
    "size_fit": "Размер и посадка",
    "quality": "Качество и свойства товара",
    "defect_on_arrival": "Брак или повреждение при получении",
    "not_as_described": "Не соответствует описанию или фото",
    "wrong_or_incomplete": "Не тот товар или некомплект",
    "delivery_packaging_service": "Доставка, упаковка, возврат",
    "price_value": "Цена не соответствует качеству",
}


def load_labeled() -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(LABELS_PATH)
    return df, df[ASPECTS].to_numpy(dtype=np.int64)
