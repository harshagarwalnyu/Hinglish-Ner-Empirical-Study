from typing import Any

IGN_TAG = "<IGN>"
import random

import numpy as np


def set_global_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

def build_label_list_from_dataset(dataset) -> list[str]:
    """
    Extract unique tag strings from dataset['train']['labels'] which may contain tag strings plus -100.
    Ensures 'O' appears first for readability (optional).
    """
    tags = set()
    for ex in dataset["train"]:
        for lab in ex["labels"]:
            if isinstance(lab, str):
                tags.add(lab)
    if not tags:
        # if already ints, try to infer from model config in train.py
        raise ValueError("No string labels found; expected string BIO tags in 'labels'.")
    label_list = sorted(tags)
    if "O" in label_list:
        label_list.remove("O")
        label_list = ["O"] + label_list
    return label_list

def to_id_labels(ex_labels: list[Any], label2id: dict[str, int]) -> list[int]:
    """
    Convert a sequence of tag strings to ID sequence.
    IGN_TAG ("<IGN>") -> -100.
    """
    out = []
    for lab in ex_labels:
        if lab == IGN_TAG:
            out.append(-100)
        elif isinstance(lab, str):
            out.append(label2id[lab])
        else:
            # If already an int for some reason, keep it (rare).
            out.append(int(lab))
    return out

def infer_label_mappings(dataset) -> (list[str], dict[str,int], dict[int,str]): # type: ignore
    label_list = build_label_list_from_dataset(dataset)
    label2id = {l: i for i, l in enumerate(label_list)}
    id2label = {i: l for l, i in label2id.items()}
    return label_list, label2id, id2label
