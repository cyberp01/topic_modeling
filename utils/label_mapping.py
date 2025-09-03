from typing import Dict, List, Tuple


def build_label_mappings(labels: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    unique_sorted = sorted(set(labels))
    label_to_id = {label: idx for idx, label in enumerate(unique_sorted)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}
    return label_to_id, id_to_label


