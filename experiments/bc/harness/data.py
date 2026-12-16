"""Dataset loading, deterministic batching and ARC-Challenge preparation."""
from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path

# ---------------------------------------------------------------- jsonl ------
def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def split_rows(rows: list[dict], split: str) -> list[dict]:
    """Keep file order; the split label is authoritative."""
    out = [r for r in rows if r.get("split") == split]
    return out


def make_batches(rows: list[dict], seed: int = 4, size: int = 20) -> list[list[dict]]:
    """File order -> random.Random(seed).shuffle -> chunks of `size`."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    return [shuffled[i:i + size] for i in range(0, len(shuffled), size)]


def batching_fingerprint(batches: list[list[dict]]) -> dict:
    return {
        "n_questions": sum(len(b) for b in batches),
        "n_batches": len(batches),
        "batch_sizes": [len(b) for b in batches],
        "md5": _md5(json.dumps([[r["id"] for r in b] for b in batches], ensure_ascii=False)),
    }


def _md5(text: str) -> str:
    import hashlib

    return hashlib.md5(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- ARC --------
_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^0-9a-z]+")


def normalize_question(text: str) -> str:
    """Aggressive normalisation used only for duplicate detection."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip()


def _choice_labels(q: dict) -> list[str]:
    return [str(x) for x in (q.get("choices", {}) or {}).get("label", [])]


def _choice_texts(q: dict) -> list[str]:
    return [str(x) for x in (q.get("choices", {}) or {}).get("text", [])]


LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def answer_letter(q: dict) -> str | None:
    """Map answerKey -> option letter via the original choices.label list."""
    labels = _choice_labels(q)
    key = q.get("answerKey")
    if key is None or not labels:
        return None
    key_s = str(key).strip()
    for i, lab in enumerate(labels):
        if str(lab).strip().upper() == key_s.upper():
            return LABELS[i]
    # tolerate a key given as a 1-based/0-based index when labels are numeric
    if key_s.isdigit() and len(labels) > 1:
        idx = int(key_s)
        for cand in (idx, idx - 1):
            if 0 <= cand < len(labels):
                return LABELS[cand]
    return None


def valid_letters(q: dict) -> str:
    return LABELS[: len(_choice_texts(q))]


def format_options(q: dict) -> str:
    texts = _choice_texts(q)
    return "\n".join(f"{LABELS[i]}. {t}" for i, t in enumerate(texts))


def prepare_arc(raw_train: list[dict], raw_valid: list[dict], seed: int = 4,
                n_dev: int = 200, n_eval: int = 200) -> dict:
    """Dedup / validate / shuffle / split, with a full audit trail.

    Rules from the task:
      * sort by ID, normalise question text, drop duplicates inside and across
        the downloaded splits, drop samples whose answerKey does not map to an
        option;
      * independent Random(4) shuffle for dev and held-out eval, 200 each;
      * save IDs and label mappings; never call it the official test split.
    """
    merged: list[dict] = []
    seen_ids: set[str] = set()
    stats = {"train_raw": len(raw_train), "validation_raw": len(raw_valid),
             "dropped_duplicate_id": 0, "dropped_invalid_label": 0,
             "dropped_empty_question": 0, "dropped_cross_split_duplicate": 0,
             "dropped_within_split_duplicate": 0}

    records = []
    for source, rows in (("train", raw_train), ("validation", raw_valid)):
        for q in rows:
            qid = str(q.get("id"))
            question = str(q.get("question") or "")
            if not question.strip():
                stats["dropped_empty_question"] += 1
                continue
            if qid in seen_ids:
                stats["dropped_duplicate_id"] += 1
                continue
            letter = answer_letter(q)
            if letter is None or letter not in valid_letters(q):
                stats["dropped_invalid_label"] += 1
                continue
            seen_ids.add(qid)
            records.append({
                "id": qid,
                "source_split": source,
                "question": question,
                "options": format_options(q),
                "labels": _choice_labels(q),
                "answer_key": str(q.get("answerKey")),
                "answer": letter,
                "n_options": len(_choice_texts(q)),
                "norm": normalize_question(question),
            })

    records.sort(key=lambda r: r["id"])

    # duplicates, first by normalised question inside each source split, then across
    per_source: dict[str, set[str]] = {"train": set(), "validation": set()}
    kept = []
    for r in records:
        if r["norm"] in per_source[r["source_split"]]:
            stats["dropped_within_split_duplicate"] += 1
            continue
        per_source[r["source_split"]].add(r["norm"])
        kept.append(r)

    shared = per_source["train"] & per_source["validation"]
    if shared:
        kept = [r for r in kept if r["norm"] not in shared]
        stats["dropped_cross_split_duplicate"] = 2 * len(shared)

    # Independent Random(4) shuffles: dev is drawn first, the held-out eval split
    # is a fresh Random(4) shuffle of what remains, so the two are disjoint by
    # construction (no silent overlap, no re-draw after seeing answers).
    dev_pool = list(kept)
    random.Random(seed).shuffle(dev_pool)
    dev = dev_pool[:n_dev]
    dev_ids = {r["id"] for r in dev}
    eval_pool = [r for r in kept if r["id"] not in dev_ids]
    random.Random(seed).shuffle(eval_pool)
    evalset = eval_pool[:n_eval]

    for split, part in (("development", dev), ("heldout_eval", evalset)):
        for r in part:
            r["split"] = split

    stats["pool_after_cleaning"] = len(kept)
    stats["dev"] = len(dev)
    stats["heldout_eval"] = len(evalset)
    stats["cross_split_shared_questions"] = len(shared)
    stats["privileged_info"] = "labels/sources retained only for audit; never sent to the model"
    return {"records": kept, "dev": dev, "eval": evalset, "stats": stats}
