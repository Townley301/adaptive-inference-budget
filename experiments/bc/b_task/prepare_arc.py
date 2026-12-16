#!/usr/bin/env python
"""Task B data step: download allenai/ai2_arc (ARC-Challenge), clean, split.

Source and version are recorded; nothing is silently substituted. The official
test split is never downloaded or called a test set here.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.data import answer_letter, format_options, prepare_arc, valid_letters  # noqa: E402

DATA = ROOT / "data"
RAW = DATA / "raw"
DATASET = "allenai/ai2_arc"
CONFIG = "ARC-Challenge"
BASES = ["https://huggingface.co", "https://hf-mirror.com"]


def api(path: str) -> dict | list:
    last = None
    for base in BASES:
        try:
            r = requests.get(base + path, timeout=30)
            if r.status_code == 200:
                return r.json()
            last = f"{base}{path}: HTTP {r.status_code}"
        except Exception as exc:  # network errors
            last = f"{base}{path}: {exc}"
    raise SystemExit(f"cannot reach the dataset API ({last})")


def download(split: str) -> tuple[Path, str, str]:
    tree = api(f"/api/datasets/{DATASET}/tree/main/{CONFIG}")
    entry = next((e for e in tree if e["path"].endswith(f"{split}-00000-of-00001.parquet")), None)
    if entry is None:
        raise SystemExit(f"no parquet file for split {split!r} in {CONFIG}")
    url = f"/datasets/{DATASET}/resolve/main/{entry['path']}"
    dest = RAW / f"{split}.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    last = None
    for base in BASES:
        try:
            r = requests.get(base + url, timeout=120)
            if r.status_code == 200 and len(r.content) > 1000:
                dest.write_bytes(r.content)
                sha = hashlib.sha256(r.content).hexdigest()
                return dest, sha, base + url
            last = f"{base}{url}: HTTP {r.status_code}"
        except Exception as exc:
            last = f"{base}{url}: {exc}"
    raise SystemExit(f"download failed ({last})")


def rows_from_parquet(path: Path) -> list[dict]:
    df = pd.read_parquet(path)
    out = []
    for _, r in df.iterrows():
        choices = r["choices"]
        if hasattr(choices, "tolist"):
            choices = choices.tolist()
        out.append({
            "id": str(r["id"]),
            "question": str(r["question"]),
            "choices": {"label": [str(x) for x in choices.get("label", [])],
                        "text": [str(x) for x in choices.get("text", [])]},
            "answerKey": None if pd.isna(r["answerKey"]) else str(r["answerKey"]),
        })
    return out


def main() -> None:
    meta = api(f"/api/datasets/{DATASET}")
    version = meta.get("sha")
    RAW.mkdir(parents=True, exist_ok=True)
    train_path, train_sha, train_url = download("train")
    valid_path, valid_sha, valid_url = download("validation")
    train = rows_from_parquet(train_path)
    valid = rows_from_parquet(valid_path)

    prepared = prepare_arc(train, valid, seed=4, n_dev=200, n_eval=200)
    records = prepared["dev"] + prepared["eval"]
    out = DATA / "arc_challenge.jsonl"
    with open(out, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps({
                "id": r["id"], "question": r["question"], "options": r["options"],
                "labels": r["labels"], "answer_key": r["answer_key"],
                "answer": r["answer"], "n_options": r["n_options"],
                "source_split": r["source_split"], "split": r["split"],
                "valid_letters": valid_letters({"choices": {"text": [""] * r["n_options"]}}),
            }, ensure_ascii=False) + "\n")

    examples = []
    letter_like = [r for r in records if all(str(x).isalpha() for x in r["labels"])]
    numeric_like = [r for r in records if any(not str(x).isalpha() for x in r["labels"])]
    picked = letter_like[:3] + numeric_like[:2]
    if len(picked) < 5:
        picked += [r for r in records if r not in picked][: 5 - len(picked)]
    for r in picked:
        examples.append({"id": r["id"], "labels": r["labels"], "answer_key": r["answer_key"],
                         "mapped_letter": r["answer"], "n_options": r["n_options"],
                         "question_head": r["question"][:80]})

    report = {
        "dataset": DATASET, "config": CONFIG, "version_sha": version,
        "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "train_url": train_url, "validation_url": valid_url,
        "train_sha256": train_sha, "validation_sha256": valid_sha,
        "raw_rows": {"train": len(train), "validation": len(valid)},
        "cleaning": prepared["stats"],
        "label_mapping_examples": examples,
        "split_labels": {"development": "dev", "heldout_eval": "heldout_eval"},
        "note": "official ARC test split not downloaded; held-out eval is a 200-item subset of train+validation",
    }
    with open(DATA / "arc_meta.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
