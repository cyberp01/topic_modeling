from typing import List, Dict, Any

from datasets import load_dataset


def load_arxiv_dataset(
    categories_to_select: List[str],
    max_samples: int = 1000,
    split: str = "train",
) -> List[Dict[str, Any]]:
    """
    Load the arXiv abstracts dataset, filter to single-label samples and
    keep only samples whose primary category is in categories_to_select.

    Returns a list of raw samples from the dataset API (dicts with keys like
    'abstract' and 'categories').
    """
    dataset = load_dataset("UniverseTBD/arxiv-abstracts-large")

    selected_samples: List[Dict[str, Any]] = []
    for sample in dataset[split]:
        categories_field = sample.get("categories", "").strip()

        # keep only samples with a single label
        if len(categories_field.split(" ")) != 1:
            continue

        # keep only if primary category is in our whitelist
        primary_category = categories_field.split(".")[0]
        if primary_category not in categories_to_select:
            continue

        selected_samples.append(sample)

        if len(selected_samples) >= max_samples:
            break

    return selected_samples

from datasets import load_dataset

def get_filtered_samples(categories_to_select, sample_size=1000):
    ds = load_dataset("UniverseTBD/arxiv-abstracts-large")
    samples = []
    for s in ds['train']:
        if len(s['categories'].split(' ')) != 1:
            continue
        cur_category = s['categories'].strip().split('.')[0]
        if cur_category in categories_to_select:
            samples.append(s)
        if len(samples) >= sample_size:
            break
    return samples