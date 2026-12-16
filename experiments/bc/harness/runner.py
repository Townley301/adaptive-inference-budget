"""Task orchestration: plan -> fetch -> cache -> replay -> report."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .client import Client, Item
from .data import load_jsonl, make_batches, split_rows
from .parse import extract_answer, extract_letter, first_answer_status
from .policies import (CLASSES, POLICIES, estimate_m1, paired_delta, replay_all,
                       verify)

SYSTEM_MATH = ("Solve the math problem. Show your working briefly. "
               "On a new line write FINAL: followed by only the integer answer.")
SYSTEM_ARC = ("Solve the science question. Explain briefly. "
              "On a new line write FINAL: followed by only the option letter.")


def is_math(dataset: str) -> bool:
    return dataset.startswith("gsm8k") or dataset.startswith("math")


def system_for(dataset: str) -> str:
    return SYSTEM_MATH if is_math(dataset) else SYSTEM_ARC


def user_for(dataset: str, q: dict) -> str:
    if is_math(dataset):
        return q["question"]
    return f"{q['question']}\n\n{q['options']}"


def gold_for(dataset: str, q: dict):
    return q["answer"]


def parse_pred(dataset: str, q: dict, content: str, finish: str | None):
    if is_math(dataset):
        ans = extract_answer(content, finish)
        return ans, ans
    letters = q.get("valid_letters") or "ABCD"
    return extract_letter(content, finish, letters), None


class Runner:
    def __init__(self, cfg: dict, run_dir: str | Path):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.client = Client(cfg, self.run_dir)
        self.datasets: dict[str, dict] = {}

    # ---------------------------------------------------------- datasets ----
    def add_dataset(self, name: str, path: str | Path, dev_split: str, eval_split: str,
                    split_name: str = "eval", batch_size: int = 20, seed: int = 4):
        rows = load_jsonl(path)
        dev = split_rows(rows, dev_split)
        ev = split_rows(rows, eval_split)
        for r in dev:
            r.setdefault("valid_letters", "ABCD")
        for r in ev:
            r.setdefault("valid_letters", "ABCD")
        self.datasets[name] = {
            "path": str(path),
            "dev": dev,
            "eval": ev,
            "eval_split_name": split_name,
            "batches": make_batches(ev, seed, batch_size),
            "seed": seed,
            "batch_size": batch_size,
        }
        return self.datasets[name]

    # ------------------------------------------------------------- plan ----
    def _key(self, dataset, split, q, stage, cap):
        system = system_for(dataset)
        user = user_for(dataset, q)
        meta = {"dataset": dataset, "split": split, "qid": str(q["id"]),
                "stage": stage, "max_tokens": cap}
        return self.client.make_key(meta, system, user)

    def items(self, dataset: str, split: str, q: dict, stage: str, cap: int) -> Item:
        system = system_for(dataset)
        user = user_for(dataset, q)
        meta = {"dataset": dataset, "split": split, "qid": str(q["id"]),
                "stage": stage, "max_tokens": cap}
        key = self.client.make_key(meta, system, user)
        return Item(key=key, system=system, user=user, max_tokens=cap, stage=stage,
                    dataset=dataset, split=split, qid=str(q["id"]),
                    meta={"gold": gold_for(dataset, q), "q": q})

    def stage_items(self, dataset: str, split: str, stage: str, cap: int) -> list[Item]:
        rows = self.datasets[dataset][split]
        return [self.items(dataset, split, q, stage, cap) for q in rows]

    # ------------------------------------------------------------ fetch ----
    def fetch(self, stage_specs: list[tuple[str, str, str, int]], budget: int | None = None):
        """stage_specs: (dataset, split, stage, cap) in priority order."""
        plan = []
        for dataset, split, stage, cap in stage_specs:
            items = self.stage_items(dataset, split, stage, cap)
            plan.append((dataset, split, stage, cap, items))

        total = sum(len(x[4]) for x in plan)
        print(f"[plan] {total} logical requests across {len(plan)} stages", flush=True)
        for dataset, split, stage, cap, items in plan:
            print(f"  {stage:12s} {dataset:18s} {split:5s} n={len(items):4d} cap={cap}",
                  flush=True)
        return plan

    def run_stage(self, dataset, split, stage, cap):
        items = self.stage_items(dataset, split, stage, cap)
        stats = self.client.ensure(items)
        print(f"[fetch] {stage:12s} {dataset:16s} {split:5s} "
              f"planned={stats['planned']} cached={stats['cached']} "
              f"new_ok={stats['requested']} failed={stats['failed']}", flush=True)
        return stats

    # ----------------------------------------------------------- records ----
    def _get(self, dataset, split, q, stage, cap):
        key = self._key(dataset, split, q, stage, cap)
        rec = self.client.cache.get(key)
        if rec is None:
            return None
        content = rec["content"] or ""
        finish = rec["finish_reason"]
        if is_math(dataset):
            parsed = extract_answer(content, finish)
            return {"content": content, "finish": finish, "answer": parsed,
                    "parseable": parsed is not None,
                    "correct": parsed is not None and parsed == q["answer"],
                    "in": rec["in_tokens"] or 0, "out": rec["out_tokens"] or 0}
        parsed = extract_letter(content, finish, q.get("valid_letters") or "ABCD")
        return {"content": content, "finish": finish, "answer": parsed,
                "parseable": parsed is not None,
                "correct": parsed is not None and parsed == q["answer"],
                "in": rec["in_tokens"] or 0, "out": rec["out_tokens"] or 0}

    def dev_pairs(self, dataset: str, R: int):
        pairs, missing = [], 0
        for q in self.datasets[dataset]["dev"]:
            first = self._get(dataset, "dev", q, "first96", 96)
            retry = self._get(dataset, "dev", q, f"retry{R}", R)
            if first is None or retry is None:
                missing += 1
                continue
            status = first_answer_status(first["finish"], first["answer"], 96, first["out"])
            pairs.append({"qid": str(q["id"]), "class": status,
                          "first_correct": first["correct"],
                          "retry_parseable": retry["parseable"],
                          "retry_correct": retry["correct"]})
        return pairs, missing

    def eval_rows(self, dataset: str, R: int, B: int | None = None, split: str = "eval"):
        rows, missing_first, missing_retry, missing_unif = [], 0, 0, 0
        split_name = self.datasets[dataset]["eval_split_name"] if split == "eval" else split
        for q in self.datasets[dataset][split]:
            first = self._get(dataset, split, q, "first96", 96)
            retry = self._get(dataset, split, q, f"retry{R}", R)
            unif = self._get(dataset, split, q, f"uniform{B}", B) if B else None
            if first is None:
                missing_first += 1
            if retry is None:
                missing_retry += 1
            if B and unif is None:
                missing_unif += 1
            rows.append({
                "qid": str(q["id"]),
                "gold": q["answer"],                "first_correct": None if first is None else first["correct"],
                "first_out": None if first is None else first["out"],
                "first_in": None if first is None else first["in"],
                "first_answer": None if first is None else first["answer"],
                "first_finish": None if first is None else first["finish"],
                "class": None if first is None else first_answer_status(
                    first["finish"], first["answer"], 96, first["out"]),
                "retry_parseable": None if retry is None else retry["parseable"],
                "retry_correct": None if retry is None else retry["correct"],
                "retry_out": None if retry is None else retry["out"],
                "retry_in": None if retry is None else retry["in"],
                "retry_answer": None if retry is None else retry["answer"],
                "unif_correct": None if (B is None or unif is None) else unif["correct"],
                "unif_out": None if (B is None or unif is None) else unif["out"],
                "unif_in": None if (B is None or unif is None) else unif["in"],
                "unif_answer": None if (B is None or unif is None) else unif["answer"],
            })
        meta = {"missing_first": missing_first, "missing_retry": missing_retry,
                "missing_uniform": missing_unif, "n": len(rows)}
        return rows, meta

    # ------------------------------------------------------------- replay ----
    def replay_grid(self, dataset: str, grid: list[tuple[int, int]], seed: int = 4):
        results, m1s = [], {}
        for B, R in grid:
            pairs, missing_dev = self.dev_pairs(dataset, R)
            m1 = estimate_m1(pairs)
            m1["missing_dev"] = missing_dev
            m1s[R] = m1
            rows, meta = self.eval_rows(dataset, R, B)
            batches = []
            for b in self.datasets[dataset]["batches"]:
                ids = {str(q["id"]) for q in b}
                batches.append([r for r in rows if r["qid"] in ids])
            for policy in POLICIES:
                res = replay_all(batches, policy, B, R, seed, m1)
                res.update({"dataset": dataset, "missing_eval": meta})
                results.append(res)
        return results, m1s

    def retrospective(self, dataset: str, R_list: list[int], seed: int = 4):
        """Replay at B=256 with per-batch cap = uniform(B=256) actual generation."""
        cap_rows, _ = self.eval_rows(dataset, R_list[0], 256)
        cap_batches = []
        for b in self.datasets[dataset]["batches"]:
            ids = {str(q["id"]) for q in b}
            cap_batches.append([r for r in cap_rows if r["qid"] in ids])
        caps, excluded = [], []
        for i, b in enumerate(cap_batches, start=1):
            uniform_rows = [r for r in b if r["unif_out"] is not None]
            cap = sum(int(r["unif_out"]) for r in uniform_rows)
            caps.append(cap)
            first_spend = sum(int(r["first_out"]) for r in b if r["first_out"] is not None)
            if first_spend > cap:
                excluded.append(i)
        out = {}
        for R in R_list:
            pairs, _ = self.dev_pairs(dataset, R)
            m1 = estimate_m1(pairs)
            rows, _ = self.eval_rows(dataset, R, 256)
            batches = []
            for b in self.datasets[dataset]["batches"]:
                ids = {str(q["id"]) for q in b}
                batches.append([r for r in rows if r["qid"] in ids])
            res = {}
            for policy in POLICIES:
                res[policy] = replay_all(batches, policy, 256, R, seed, m1, caps=caps)
            out[R] = res
        return {"caps": caps, "excluded_batches": excluded, "by_R": out,
                "coverage": 1 - len(excluded) / len(cap_batches) if cap_batches else 0.0}
