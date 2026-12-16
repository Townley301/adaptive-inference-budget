"""Shared inputs for the paper comparisons, resolved from this checkout."""
from pathlib import Path
import sys

CROSS = Path(__file__).resolve().parent.parent
REPO = CROSS.parents[1]
DATASETS = {"gsm": "gsm8k.jsonl", "math": "math500_integer_pilot.jsonl"}


def dataset_path(dataset):
    return REPO / "data" / DATASETS[dataset]


def reference_path(model, dataset):
    results = CROSS / "results"
    if model != "qwen4-max":
        results /= model
    return results / dataset / "full" / "summary.csv"


def replay_module():
    sys.path.insert(0, str(CROSS))
    import replay_qwen
    return replay_qwen
