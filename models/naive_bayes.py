from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.naive_bayes import GaussianNB


def train_and_test_naive_bayes(
    X_train: np.ndarray,
    y_train: List[int],
    X_test: np.ndarray,
    y_test: List[int],
    target_names: List[str],
) -> Tuple[List[int], float, Dict[str, Dict[str, float]]]:
    nb = GaussianNB()

    X_train_dense = X_train.toarray() if hasattr(X_train, "toarray") else X_train
    X_test_dense = X_test.toarray() if hasattr(X_test, "toarray") else X_test

    nb.fit(X_train_dense, y_train)
    y_pred = nb.predict(X_test_dense)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=target_names,
        output_dict=True,
    )

    return y_pred.tolist(), accuracy, report


