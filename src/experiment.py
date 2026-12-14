#!/usr/bin/env python3
"""Run paired, fixed-budget M0/M1 experiments on a JSONL question bank."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import random
import re
import sqlite3
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import app as demo

POLICIES = ("uniform", "random", "truncated", "m1_rescue", "m1_net")
COMPARISONS = {
    "budget_only": (
        ("truncated", "uniform"), ("truncated", "random"),
        ("m1_rescue", "uniform"), ("m1_net", "uniform"),
        ("m1_net", "truncated"), ("m1_net", "m1_rescue"),
    ),
    "matched_retries": (("m1_net", "m1_rescue"),),
}
MAX_CAP = 393216


def read_questions(path):
    splits = {name: [] for name in ("development", "calibration", "test")}
    ids, prompts = set(), set()
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: 每行须是 JSON 对象。")
        qid, prompt, gold, split = (row.get(key) for key in ("id", "question", "answer", "split"))
        if not all(isinstance(x, str) and x.strip() for x in (qid, prompt, split)):
            raise ValueError(f"{path}:{line_no}: 缺少 id、question 或 split。")
        if isinstance(gold, str) and re.fullmatch(r"[+-]?\d+", gold.strip()):
            gold = int(gold)
        if type(gold) is not int or split not in splits:
            raise ValueError(f"{path}:{line_no}: answer 须为整数，split 须为 development、calibration 或 test。")
        qid = qid.strip()
        normalized = " ".join(prompt.casefold().split())
        if qid in ids or normalized in prompts:
            raise ValueError(f"{path}:{line_no}: 题号或规范化后的题干重复。")
        ids.add(qid)
        prompts.add(normalized)
        splits[split].append((qid, "", "", prompt.strip(), gold))
    return splits


def write_json(path, data):
    demo.write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def write_csv(path, rows):
    if rows:
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        demo.write_text(path, output.getvalue())


class Attempts:
    """Persist completed API calls so interrupted runs can resume."""
    def __init__(self, database, config, executor, generate=None):
        self.connection = sqlite3.connect(database)
        self.connection.execute("CREATE TABLE IF NOT EXISTS attempts (key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        self.config = config
        self.executor = executor
        self.generate = generate or demo.answer_question
        self.protocol = hashlib.sha256(Path(demo.__file__).read_bytes()).hexdigest()
        self.fetched = 0
        self.cached = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def close(self):
        self.connection.close()

    def key(self, question, cap, stage):
        return json.dumps([self.protocol, self.config.model, self.config.sample_id, stage, cap,
                           question[0], question[3]], ensure_ascii=False)

    def collect(self, questions, cap, stage):
        results, pending = {}, {}
        for question in questions:
            key = self.key(question, cap, stage)
            row = self.connection.execute("SELECT payload FROM attempts WHERE key = ?", (key,)).fetchone()
            if row:
                results[question[0]] = json.loads(row[0])
                self.cached += 1
            else:
                future = self.executor.submit(self.generate, question, cap, self.config)
                pending[future] = (question[0], key)
        error = None
        for future in as_completed(pending):
            qid, key = pending[future]
            try:
                attempt = future.result()
            except Exception as exc:
                error = error or exc
                continue
            with self.connection:
                self.connection.execute("INSERT INTO attempts VALUES (?, ?)", (key, json.dumps(attempt)))
            results[qid] = attempt
            self.fetched += 1
            self.input_tokens += attempt["inputTokens"]
            self.output_tokens += attempt["tokens"]
        if error:
            raise error
        return results


def allocate(order, first_used, total_budget, retry_cap, obtain_retry, max_retries=None):
    """Pick by precomputed rank. Pay realized cost only after reserving the cap."""
    remaining = total_budget - first_used
    selected = {}
    for qid in order:
        if remaining < retry_cap or (max_retries is not None and len(selected) >= max_retries):
            break
        attempt = obtain_retry(qid)
        selected[qid] = attempt
        remaining -= attempt["tokens"]
    return selected


def ranks_for(first, rates, seed, batch_index):
    ids = sorted(first)
    rng = random.Random(f"{seed}:{batch_index}")
    rng.shuffle(ids)
    groups = {qid: demo.first_state(first[qid]) for qid in ids}
    return {
        "random": ids,
        "truncated": sorted(ids, key=lambda qid: groups[qid] != "truncated"),
        "m1_rescue": sorted(ids, key=lambda qid: -rates[groups[qid]]["rescueRate"]),
        "m1_net": sorted(ids, key=lambda qid: -rates[groups[qid]]["netRate"]),
    }


def score_batch(questions, first, retries, uniform=None):
    rows = []
    for qid, _, _, _, gold in questions:
        short = first[qid]
        if uniform is not None:
            final = uniform[qid]
            change = "—"
            input_tokens, tokens = final["inputTokens"], final["tokens"]
            answer, correct = final["answer"], final["answer"] == gold
        else:
            outcome = demo.outcome(short, retries.get(qid), gold)
            change, input_tokens, tokens = outcome["change"], outcome["inputTokens"], outcome["tokens"]
            answer, correct = outcome["answer"], outcome["correct"]
        rows.append({
            "id": qid, "gold": gold, "first_answer": short["answer"],
            "first_state": demo.first_state(short), "first_tokens": short["tokens"],
            "retried": qid in retries, "retry_answer": retries[qid]["answer"] if qid in retries else None,
            "answer": answer, "correct": correct, "change": change,
            "generated_tokens": tokens, "input_tokens": input_tokens,
        })
    totals = {
        "questions": len(rows), "correct": sum(row["correct"] for row in rows),
        "generated_tokens": sum(row["generated_tokens"] for row in rows),
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "retried": len(retries), "rescued": sum(row["change"] == "救回" for row in rows),
        "spoiled": sum(row["change"] == "改错" for row in rows),
    }
    return totals, rows


def run(config, development, batches, attempts):
    dev_first = attempts.collect(development, config.first_cap, "first")
    dev_retry = attempts.collect(development, config.retry_cap, "retry")
    rates, dev_rows = demo.fit_rates(dev_first, dev_retry, development)
    development_cost = {
        field: sum(x[field] for stage in (dev_first, dev_retry) for x in stage.values())
        for field in ("tokens", "inputTokens")
    }
    batch_results, traces = [], []
    for index, questions in enumerate(batches, 1):
        print(f"Batch {index}/{len(batches)} ({len(questions)} questions)", flush=True)
        first = attempts.collect(questions, config.first_cap, "first")
        initial = sum(item["tokens"] for item in first.values())
        order = ranks_for(first, rates, config.seed, index)
        by_id = {q[0]: q for q in questions}
        # Precompute candidates for paired replay. The allocator still sees
        # only the selected response, after reserving its generation cap.
        retry_cache = (attempts.collect(questions, config.retry_cap, "retry")
                       if config.precompute_retries else {})

        def obtain(qid):
            if qid not in retry_cache:
                retry_cache[qid] = attempts.collect([by_id[qid]], config.retry_cap, "retry")[qid]
            return retry_cache[qid]

        def record(mode, policy, selected, uniform=None):
            stats, rows = score_batch(questions, first, selected, uniform)
            if stats["generated_tokens"] > total_budget:
                raise RuntimeError("预算核对失败。")
            labels = {
                "batch": index, "budget_per_question": per_question, "total_budget": total_budget,
                "mode": mode, "policy": policy,
            }
            batch_results.append({**labels, **stats,
                                  "selection_order": list(selected),
                                  "matched_k": feasible_k if mode == "matched_retries" else None})
            traces.extend({**labels, **row} for row in rows)

        for per_question in config.budget_per_question:
            total_budget = per_question * len(questions)
            feasible_k = min(config.matched_retries, len(questions), (total_budget - initial) // config.retry_cap)
            equal = attempts.collect(questions, per_question, "uniform")
            record("budget_only", "uniform", {}, equal)
            for policy in POLICIES[1:]:
                record("budget_only", policy, allocate(order[policy], initial, total_budget, config.retry_cap, obtain))
            if feasible_k > 0:
                for policy in ("m1_rescue", "m1_net"):
                    selected = allocate(order[policy], initial, total_budget, config.retry_cap, obtain, feasible_k)
                    record("matched_retries", policy, selected)
    return rates, dev_rows, development_cost, batch_results, traces


def summarize(rows, config, pairs_by_mode=COMPARISONS):
    groups = {}
    for row in rows:
        groups.setdefault((row["budget_per_question"], row["mode"], row["policy"]), {})[row["batch"]] = row
    summary = []
    for (budget, mode, policy), batches in groups.items():
        fields = ("questions", "correct", "total_budget", "generated_tokens", "input_tokens", "retried", "rescued", "spoiled")
        totals = {key: sum(row[key] for row in batches.values()) for key in fields}
        summary.append({
            "budget_per_question": budget, "mode": mode, "policy": policy, "batches": len(batches),
            **totals, "accuracy": totals["correct"] / totals["questions"],
        })

    comparisons = []
    for budget in config.budget_per_question:
        for mode, pairs in pairs_by_mode.items():
            for left, right in pairs:
                a = groups.get((budget, mode, left), {})
                b = groups.get((budget, mode, right), {})
                common = sorted(a.keys() & b.keys())
                if not common:
                    continue
                pairs_by_batch = [(a[i]["correct"] - b[i]["correct"], a[i]["questions"]) for i in common]
                delta_pp = 100 * sum(d for d, _ in pairs_by_batch) / sum(n for _, n in pairs_by_batch)
                low = high = None
                if len(common) >= 2 and config.bootstrap > 0:
                    rng = random.Random(config.seed)
                    samples = []
                    for _ in range(config.bootstrap):
                        draw = rng.choices(pairs_by_batch, k=len(common))
                        samples.append(100 * sum(d for d, _ in draw) / sum(n for _, n in draw))
                    samples.sort()
                    low = samples[int(0.025 * (len(samples) - 1))]
                    high = samples[int(0.975 * (len(samples) - 1))]
                comparisons.append({
                    "budget_per_question": budget, "mode": mode, "left": left, "right": right,
                    "batches": len(common), "questions": sum(n for _, n in pairs_by_batch),
                    "accuracy_delta_pp": delta_pp, "ci_low_pp": low, "ci_high_pp": high,
                    "generated_token_delta": sum(a[i]["generated_tokens"] - b[i]["generated_tokens"] for i in common),
                })
    return summary, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="Reuse completed calls across output folders.")
    parser.add_argument("--eval-split", choices=("calibration", "test"), default="calibration")
    parser.add_argument("--model", choices=("deepseek-flash", "deepseek-v4-pro"), default="deepseek-flash")
    parser.add_argument("--budget-per-question", type=int, nargs="+", default=[160, 256, 384])
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--first-cap", type=int, default=96)
    parser.add_argument("--retry-cap", type=int, default=480)
    parser.add_argument("--matched-retries", type=int, default=2)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--sample-id", default="run-1", help="Change to request fresh model outputs.")
    parser.add_argument("--dev-limit", type=int)
    parser.add_argument("--eval-limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--precompute-retries", action="store_true",
                        help="Generate all test retry candidates in parallel for paired replay.")
    parser.add_argument("--plan", action="store_true", help="Print the schedule and cost ceilings without contacting the API.")
    config = parser.parse_args()
    config.budget_per_question = sorted(set(config.budget_per_question))
    if (not 0 < config.first_cap < config.retry_cap <= MAX_CAP
            or any(not config.first_cap <= b <= MAX_CAP for b in config.budget_per_question)
            or min(config.batch_size, config.workers, config.dev_limit or 1, config.eval_limit or 1) < 1
            or config.dev_limit == 0 or config.eval_limit == 0
            or min(config.matched_retries, config.bootstrap) < 0):
        parser.error("需要合法的 token 上限、批大小、样本数和线程数；每题平均预算至少等于首答上限。")

    try:
        splits = read_questions(config.dataset)
        development = splits["development"][:config.dev_limit]
        evaluation = splits[config.eval_split][:]
        random.Random(config.seed).shuffle(evaluation)
        evaluation = evaluation[:config.eval_limit]
        if not development or not evaluation:
            raise ValueError("开发集和指定的评估集都至少需要一道题。")
        batches = [evaluation[i:i + config.batch_size] for i in range(0, len(evaluation), config.batch_size)]
        plan = {
            "development": len(development), "evaluation": len(evaluation), "batches": len(batches),
            "split": config.eval_split,
            "max_uncached_requests": len(development) * 2 + len(evaluation) * (2 + len(config.budget_per_question)),
            "max_uncached_generated_tokens": (len(development) * (config.first_cap + config.retry_cap)
                + len(evaluation) * (config.first_cap + config.retry_cap + sum(config.budget_per_question))),
        }
        print(json.dumps(plan, ensure_ascii=False), flush=True)
        if config.plan:
            return
        config.key = demo.api_key()
        config.output.mkdir(parents=True, exist_ok=True)
        cache = (config.cache or config.output / "attempts.sqlite3").resolve()
        cache.parent.mkdir(parents=True, exist_ok=True)
        locks = {(config.output / ".lock").resolve(), cache.with_name(cache.name + ".lock")}
        with ExitStack() as stack, ThreadPoolExecutor(config.workers) as executor:
            for path in sorted(locks):
                lock = stack.enter_context(path.open("a"))
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError(f"另一个实验正在使用 {path.name} 对应的输出目录或缓存。") from None
            attempts = Attempts(cache, config, executor)
            try:
                rates, dev_rows, dev_cost, batch_rows, traces = run(config, development, batches, attempts)
                summary, comparisons = summarize(batch_rows, config)
                manifest = {key: str(val) if isinstance(val, Path) else val
                            for key, val in vars(config).items() if key != "key"}
                manifest.update({
                    "dataset_sha256": hashlib.sha256(config.dataset.read_bytes()).hexdigest(),
                    "request_protocol_sha256": attempts.protocol, "development_ids": [q[0] for q in development],
                    "batches": [[q[0] for q in batch] for batch in batches],
                })
                write_json(config.output / "results.json", {
                    "config": manifest, "plan": plan, "development_rates": rates,
                    "development_cost": dev_cost, "development_rows": dev_rows, "batches": batch_rows,
                    "summary": summary, "comparisons": comparisons,
                    "invocation": {"fetched": attempts.fetched, "cache_hits": attempts.cached,
                                   "generated_tokens": attempts.output_tokens, "input_tokens": attempts.input_tokens},
                })
                write_csv(config.output / "summary.csv", summary)
                write_csv(config.output / "comparisons.csv", comparisons)
                write_csv(config.output / "questions.csv", traces)
            finally:
                attempts.close()
        print(f"Results saved in {config.output.resolve()}")
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n已成功完成的请求仍保存在对应输出目录的缓存中。\n")


if __name__ == "__main__":
    main()
