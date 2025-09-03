import re
from typing import Dict, List, Tuple


def clean_text(text: str) -> str:
    text = text.strip().replace("\n", " ")
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.lower()
    return text


def extract_primary_label(categories_field: str) -> str:
    parts = categories_field.split(" ")
    primary = parts[0].split(".")[0]
    return primary


def preprocess_samples(raw_samples: List[Dict[str, str]]) -> List[Dict[str, str]]:
    preprocessed = []
    for s in raw_samples:
        abstract = s.get("abstract", "")
        categories = s.get("categories", "")
        clean = clean_text(abstract)
        label = extract_primary_label(categories)
        preprocessed.append({"text": clean, "label": label})
    return preprocessed

import re

def clean_text(text):
    text = text.strip().replace("\n", " ")
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()

def preprocess_samples(samples):
    processed = []
    for s in samples:
        abstract = clean_text(s['abstract'])
        category = s['categories'].split(' ')[0].split('.')[0]
        processed.append({'text': abstract, 'label': category})
    return processed