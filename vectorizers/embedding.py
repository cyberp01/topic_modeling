from typing import List

import numpy as np

from embedding_vectorizer import EmbeddingVectorizer


class EmbeddingTextVectorizer:
    def __init__(self, **kwargs):
        # EmbeddingVectorizer from project supports transform(list[str]) -> list[np.array]
        self.vectorizer = EmbeddingVectorizer(**kwargs)

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        # No fitting needed for embedding model; just transform
        vectors = self.vectorizer.transform(texts)
        return np.array(vectors)

    def transform(self, texts: List[str]) -> np.ndarray:
        vectors = self.vectorizer.transform(texts)
        return np.array(vectors)


