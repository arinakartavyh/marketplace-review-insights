"""TF-IDF (word + char n-grams) with one logistic regression per aspect."""
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class TfidfLogReg:
    def __init__(self, C: float = 4.0):
        self.word = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.char = TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
        self.C = C
        self.models = []

    def _features(self, texts, fit: bool):
        if fit:
            return hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()
        return hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    def fit(self, texts, y: np.ndarray):
        X = self._features(texts, fit=True)
        self.models = [
            LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000).fit(X, y[:, j])
            for j in range(y.shape[1])
        ]
        return self

    def predict_proba(self, texts) -> np.ndarray:
        X = self._features(texts, fit=False)
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.models])
