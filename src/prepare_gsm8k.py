#!/usr/bin/env python3
"""Convert the official GSM8K train/test JSONL files into disjoint project splits."""
import argparse
import json
import random
import re
from pathlib import Path

import app


def load_raw(path, prefix):
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        raw = json.loads(line)
        suffix = raw["answer"].rsplit("####", 1)
        if len(suffix) != 2:
            continue
        target = suffix[1].strip().replace(",", "")
        if not re.fullmatch(r"[+-]?\d+", target):
            continue
        rows.append({"id": f"gsm8k-{prefix}-{line_no:04d}", "question": raw["question"].strip(),
                     "answer": int(target)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--development", type=int, default=400)
    parser.add_argument("--calibration", type=int, default=100)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261126)
    config = parser.parse_args()
    if min(config.development, config.calibration, config.test) < 1:
        parser.error("Each split needs at least one question.")
    pools = {name: load_raw(config.source_dir / f"{name}.jsonl", name) for name in ("train", "test")}
    rng = random.Random(config.seed)
    for pool in pools.values():
        rng.shuffle(pool)
    seen, rows = set(), []
    for split, source, size in (("development", "train", config.development),
                                ("calibration", "train", config.calibration),
                                ("test", "test", config.test)):
        added = 0
        for row in pools[source]:
            key = " ".join(row["question"].casefold().split())
            if key in seen:
                continue
            seen.add(key)
            rows.append({**row, "split": split})
            added += 1
            if added == size:
                break
        if added != size:
            parser.error(f"Found only {added} eligible rows for {split}.")
    config.output.parent.mkdir(parents=True, exist_ok=True)
    app.write_text(config.output, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    print(f"Saved {len(rows)} GSM8K questions to {config.output.resolve()}")


if __name__ == "__main__":
    main()
