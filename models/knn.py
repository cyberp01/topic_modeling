from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neighbors import KNeighborsClassifier


def train_and_test_knn(
    X_train: np.ndarray,
    y_train: List[int],
    X_test: np.ndarray,
    y_test: List[int],
    target_names: List[str],
    n_neighbors: int = 5,
) -> Tuple[List[int], float, Dict[str, Dict[str, float]]]:
    knn = KNeighborsClassifier(n_neighbors=n_neighbors)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=target_names,
        output_dict=True,
    )

    return y_pred.tolist(), accuracy, report


