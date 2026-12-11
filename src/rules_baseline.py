"""Keyword baseline: an aspect is assigned if any of its stems occurs in the lowercased text."""
import re

import numpy as np

from common import ASPECTS

KEYWORDS = {
    "size_fit": [r"размер", r"маломер", r"большемер", r"мал[аоыи]?\b", r"велик", r"узк", r"коротк", r"длинн", r"не подош", r"не подход", r"сел[аи]? "],
    "quality": [r"качеств", r"синтетик", r"запах", r"воня", r"порвал", r"сломал", r"катышк", r"не работа", r"тонк", r"дешев", r"дёшев", r"линя", r"вкус"],
    "defect_on_arrival": [r"брак", r"бракован", r"пришл[аио]? (сломан|разбит|мят|грязн|порван)", r"пятн", r"затяжк", r"разбит", r"царапин", r"просроч", r"срок годност", r"поношен"],
    "not_as_described": [r"не соответств", r"на фото", r"фото не", r"на картинке", r"описани", r"цвет (другой|не)", r"не похож", r"заявлен", r"обман"],
    "wrong_or_incomplete": [r"не тот", r"не ту\b", r"не те\b", r"вместо", r"прислали друг", r"пришл[аио]? друг", r"не хватает", r"некомплект", r"не было в комплект", r"подделк", r"не оригинал"],
    "delivery_packaging_service": [r"доставк", r"упаковк", r"упакован", r"возврат", r"пункт", r"пвз", r"долго шл", r"курьер", r"продавец не отвеча", r"задерж"],
    "price_value": [r"не стоит", r"не стоят", r"цен[аы]", r"деньги на ветер", r"дешевле", r"переплат", r"стоимост"],
}

PATTERNS = {a: re.compile("|".join(KEYWORDS[a])) for a in ASPECTS}


def predict_rules(texts) -> np.ndarray:
    out = np.zeros((len(texts), len(ASPECTS)), dtype=np.int64)
    for i, t in enumerate(texts):
        t = t.lower()
        for j, a in enumerate(ASPECTS):
            out[i, j] = int(bool(PATTERNS[a].search(t)))
    return out
