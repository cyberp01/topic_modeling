from typing import Dict, List, Tuple

from sklearn.metrics import accuracy_score, classification_report


def compute_accuracy_and_report(
    y_true: List[int], y_pred: List[int], target_names: List[str]
) -> Tuple[float, Dict[str, Dict[str, float]]]:
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, target_names=target_names, output_dict=True
    )
    return accuracy, report


