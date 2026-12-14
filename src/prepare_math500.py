#!/usr/bin/env python3
"""Build MATH development/calibration splits and preserve the MATH-500 test set."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import random
import re

from app import write_text


def normalize(problem):
    return " ".join(problem.casefold().split())


def read_source(path, training=False):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        source_id = raw["unique_id"].strip()
        question = raw["problem"].strip()
        answer = str(raw["answer"] if raw["answer"] is not None else "").strip()
        subject = raw["subject"].strip()
        level = int(raw["level"])
        if training and (not source_id.startswith("train/") or not answer):
            continue
        if not all((source_id, question, answer, subject)) or not 1 <= level <= 5:
            raise ValueError(f"{path}: invalid fields for {source_id!r}")
        rows.append({
            "id": f"math:{source_id}", "source_id": source_id, "question": question,
            "answer": answer, "subject": subject, "level": level,
        })
    return rows


def balanced_splits(pool, seed, sizes):
    groups = defaultdict(list)
    for row in pool:
        groups[row["subject"], row["level"]].append(row)
    rng = random.Random(seed)
    order = sorted(groups)
    for key in order:
        rng.shuffle(groups[key])
        groups[key] = deque(groups[key])
    rows = []
    for split, count in sizes:
        remaining = count
        rng.shuffle(order)
        while remaining:
            before = remaining
            for key in order:
                if groups[key]:
                    rows.append({**groups[key].popleft(), "split": split})
                    remaining -= 1
                    if remaining == 0:
                        break
            if before == remaining:
                raise ValueError(f"Too few source questions for {split}.")
    return rows


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", default=20261208, type=int)
    config = parser.parse_args()
    test = read_source(config.test)
    ids = {r["id"] for r in test}
    prompts = {normalize(r["question"]) for r in test}
    if len(test) != 500 or len(ids) != 500 or len(prompts) != 500 or any(
        not r["source_id"].startswith("test/") for r in test
    ):
        raise ValueError("Expected 500 unique official MATH-500 test questions.")

    pool = []
    for row in read_source(config.train, training=True):
        prompt = normalize(row["question"])
        if row["id"] in ids or prompt in prompts:
            continue
        ids.add(row["id"])
        prompts.add(prompt)
        pool.append(row)

    full = balanced_splits(pool, config.seed, (("development", 400), ("calibration", 100)))
    full.extend({**row, "split": "test"} for row in test)
    integer = []
    for row in full:
        if re.fullmatch(r"[+-]?\d+", row["answer"]):
            integer.append({**row, "answer": int(row["answer"])})

    config.output_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, rows in (("math500.jsonl", full), ("math500_integer_pilot.jsonl", integer)):
        path = config.output_dir / name
        write_text(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        files[name] = {"sha256": sha256(path), "counts": dict(Counter(row["split"] for row in rows))}
    manifest = {
        "seed": config.seed,
        "train_sha256": sha256(config.train),
        "test_sha256": sha256(config.test),
        "sources": {
            "train": "https://github.com/openai/prm800k/tree/main/prm800k/math_splits",
            "test": "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/2343f79f3640c0f795bbf4e3234396cfe9266d0f",
        },
        "files": files,
    }
    write_text(config.output_dir / "math500_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(files, ensure_ascii=False))


if __name__ == "__main__":
    main()
