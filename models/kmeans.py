from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report


def train_and_test_kmeans(
    X_train: np.ndarray,
    y_train: List[int],
    X_test: np.ndarray,
    y_test: List[int],
    id_to_label: Dict[int, str],
    n_clusters: int,
) -> Tuple[List[int], float, Dict[str, Dict[str, float]]]:
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    cluster_ids = kmeans.fit_predict(X_train)

    cluster_to_label: Dict[int, int] = {}
    for cluster_id in set(cluster_ids):
        labels_in_cluster = [y_train[i] for i in range(len(y_train)) if cluster_ids[i] == cluster_id]
        most_common_label = Counter(labels_in_cluster).most_common(1)[0][0]
        cluster_to_label[cluster_id] = most_common_label

    test_cluster_ids = kmeans.predict(X_test)
    y_pred = [cluster_to_label[cid] for cid in test_cluster_ids]

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test,
        y_pred,
        target_names=[id_to_label[i] for i in range(len(id_to_label))],
        output_dict=True,
    )

    return y_pred, accuracy, report


