from typing import List, Optional

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


class BagOfWordsVectorizer:
    def __init__(self, **kwargs):
        self.vectorizer = CountVectorizer(**kwargs)

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        return self.vectorizer.fit_transform(texts).toarray()

    def transform(self, texts: List[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray()


