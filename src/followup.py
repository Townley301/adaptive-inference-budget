#!/usr/bin/env python3
"""Evaluate retry policies at uniform's realized cost and add a voting baseline."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path

import app as demo
import experiment as exp


def load(source, dataset):
    run = json.loads((source / "results.json").read_text())
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != run["config"]["dataset_sha256"]:
        raise ValueError("The provided dataset does not match the saved run.")
    config = argparse.Namespace(**run["config"])
    splits = exp.read_questions(dataset)
    by_id = {q[0]: q for q in splits[config.eval_split]}
    batches = [[by_id[qid] for qid in batch] for batch in config.batches]
    return run, config, batches


def no_call(*_):
    raise RuntimeError("The saved run does not contain a needed answer. Offline replay stopped.")


def match_cost(run, config, batches, cache, executor):
    by_key = {(r["batch"], r["budget_per_question"]): r for r in run["batches"]
              if r["policy"] == "uniform" and r["mode"] == "budget_only"}
    policies = exp.POLICIES[1:]
    attempts = exp.Attempts(cache, config, executor, no_call)
    rows, details, skipped = [], [], []
    try:
        for i, batch in enumerate(batches, 1):
            first = attempts.collect(batch, config.first_cap, "first")
            first_used = sum(x["tokens"] for x in first.values())
            orders = exp.ranks_for(first, run["development_rates"], config.seed, i)
            by_id = {q[0]: q for q in batch}
            retry_cache = {}

            def obtain(qid):
                if qid not in retry_cache:
                    retry_cache[qid] = attempts.collect([by_id[qid]], config.retry_cap, "retry")[qid]
                return retry_cache[qid]

            for budget in config.budget_per_question:
                baseline = by_key[i, budget]
                cap = baseline["generated_tokens"]
                if cap < first_used:
                    skipped.append({"batch": i, "budget_per_question": budget,
                                    "questions": len(batch), "uniform_tokens": cap, "first_tokens": first_used})
                    continue
                labels = {"batch": i, "budget_per_question": budget, "mode": "cost_matched"}
                rows.append({**baseline, **labels, "policy": "uniform", "total_budget": cap})
                for policy in policies:
                    selected = exp.allocate(orders[policy], first_used, cap, config.retry_cap, obtain)
                    stats, questions = exp.score_batch(batch, first, selected)
                    if stats["generated_tokens"] > cap:
                        raise RuntimeError("Realized-cost replay exceeded its cap.")
                    rows.append({**labels, **stats, "policy": policy, "total_budget": cap})
                    details.extend({**labels, "policy": policy, **q} for q in questions)
    finally:
        attempts.close()
    pairs = {"cost_matched": tuple((p, "uniform") for p in policies)}
    summary, comparisons = exp.summarize(rows, config, pairs)
    return {"summary": summary, "comparisons": comparisons, "batches": rows, "skipped_batches": skipped}, details


def vote_answer(outputs):
    valid = [x for x in outputs if x is not None]
    if not valid:
        return None
    counts = Counter(valid)
    return max(valid, key=counts.get)


def run_vote(run, config, batches, budget, output, executor):
    source = [r for r in run["batches"] if r["mode"] == "budget_only" and r["budget_per_question"] == budget]
    if not source or budget < 3:
        raise ValueError("Voting needs an existing budget of at least 3 tokens per question.")
    cap = budget // 3
    config.key = demo.api_key()
    attempts = exp.Attempts(output / "votes.sqlite3", config, executor)
    rows, details = list(source), []
    try:
        for i, batch in enumerate(batches, 1):
            print(f"Voting batch {i}/{len(batches)}", flush=True)
            draws = [attempts.collect(batch, cap, f"vote-{j}") for j in range(1, 4)]
            labels = {"batch": i, "budget_per_question": budget, "mode": "budget_only", "policy": "vote3"}
            batch_details = []
            for qid, _, _, _, gold in batch:
                values = [draw[qid] for draw in draws]
                answers = [v["answer"] for v in values]
                voted = vote_answer(answers)
                row = {
                    **labels, "id": qid, "gold": gold,
                    **{f"draw_{j}_answer": v["answer"] for j, v in enumerate(values, 1)},
                    "valid_samples": sum(a is not None for a in answers),
                    "distinct_valid_answers": len(set(answers) - {None}),
                    "answer": voted, "correct": voted == gold,
                    "generated_tokens": sum(v["tokens"] for v in values),
                    "input_tokens": sum(v["inputTokens"] for v in values),
                }
                batch_details.append(row)
            stats = {k: sum(q[k] for q in batch_details) for k in ("correct", "generated_tokens", "input_tokens")}
            total_budget = len(batch) * budget
            if stats["generated_tokens"] > total_budget:
                raise RuntimeError("Voting exceeded its cap.")
            rows.append({**labels, **stats, "questions": len(batch), "total_budget": total_budget,
                         "retried": 0, "rescued": 0, "spoiled": 0})
            details.extend(batch_details)
        config.budget_per_question = [budget]
        pairs = {"budget_only": tuple(("vote3", p) for p in ("uniform", "truncated", "m1_net"))}
        summary, comparisons = exp.summarize(rows, config, pairs)
        return {"summary": summary, "comparisons": comparisons, "vote_cap": cap,
                "no_valid_answer": sum(q["valid_samples"] == 0 for q in details),
                "multiple_distinct_answers": sum(q["distinct_valid_answers"] > 1 for q in details),
                "api_calls_this_invocation": attempts.fetched}, details
    finally:
        attempts.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cost", "vote"))
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--vote-budget", type=int, default=256)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    if args.mode == "cost" and (args.cache is None or not args.cache.is_file()):
        parser.error("Cost replay needs an existing --cache.")
    if args.workers < 1:
        parser.error("--workers must be positive.")
    run, config, batches = load(args.source, args.dataset)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f".{args.mode}.lock").open("a") as lock, ThreadPoolExecutor(args.workers) as executor:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == "cost":
            result, details = match_cost(run, config, batches, args.cache, executor)
        else:
            result, details = run_vote(run, config, batches, args.vote_budget, args.output, executor)
        result.update(source=str(args.source.resolve()), model=config.model,
                      dataset_sha256=run["config"]["dataset_sha256"])
        exp.write_json(args.output / f"{args.mode}_results.json", result)
        exp.write_csv(args.output / f"{args.mode}_summary.csv", result["summary"])
        exp.write_csv(args.output / f"{args.mode}_comparisons.csv", result["comparisons"])
        exp.write_csv(args.output / f"{args.mode}_questions.csv", details)
    print(f"Saved {args.mode} results in {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
