from typing import Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier


def train_and_test_decision_tree(
    X_train: np.ndarray,
    y_train: List[int],
    X_test: np.ndarray,
    y_test: List[int],
    target_names: List[str],
) -> Tuple[List[int], float, Dict[str, Dict[str, float]]]:
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=target_names,
        output_dict=True,
    )

    return y_pred.tolist(), accuracy, report


