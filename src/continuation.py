#!/usr/bin/env python3
"""Compare fresh retries with retries that receive the truncated first answer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path

import app as demo
import experiment as exp
from followup import load, no_call


def continued_question(question, first):
    qid, title, translated, prompt, gold = question
    context = (
        f"Original problem:\n{prompt}\n\n"
        f"Your previous partial work, cut off by the generation limit:\n{first['text']}\n\n"
        "Continue from the useful work above. Correct mistakes if needed. "
        "Do not repeat completed steps. End with FINAL: followed by the integer answer."
    )
    return qid, title, translated, context, gold


def run_pair(run, config, batches, existing, continuation, budget):
    rows, details = [], []
    for index, questions in enumerate(batches, 1):
        first = existing.collect(questions, config.first_cap, "first")
        order = exp.ranks_for(first, run["development_rates"], config.seed, index)["truncated"]
        by_id = {q[0]: q for q in questions}
        total_budget = len(questions) * budget
        first_spend = sum(x["tokens"] for x in first.values())
        # Fix the selected set before seeing either retry; both sides can
        # afford the worst-case generation cost for every selected question.
        slots = max(0, (total_budget - first_spend) // config.retry_cap)
        ids = [qid for qid in order if first[qid]["finish"] == "length"][:slots]
        targets = [by_id[qid] for qid in ids]
        restart = existing.collect(targets, config.retry_cap, "retry")
        prompts = [continued_question(q, first[q[0]]) for q in targets]
        resumed = continuation.collect(prompts, config.retry_cap, "continuation")
        print(f"Batch {index}/{len(batches)}: {len(ids)} paired retries", flush=True)
        for name, responses in (("restart", restart), ("continue", resumed)):
            stats, scored = exp.score_batch(questions, first, responses)
            if stats["generated_tokens"] > total_budget:
                raise RuntimeError("The continuation comparison exceeded its batch budget.")
            labels = {"batch": index, "budget_per_question": budget, "total_budget": total_budget,
                      "mode": "paired_strategy", "policy": name}
            rows.append({**labels, **stats})
            for row in scored:
                if row["id"] in responses:
                    attempt = responses[row["id"]]
                    details.append({**labels, **row, "retry_generated_tokens": attempt["tokens"],
                                    "retry_input_tokens": attempt["inputTokens"]})
    return rows, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--budget-per-question", type=int, default=256)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if not args.cache.is_file() or args.workers < 1:
        parser.error("An existing source cache and positive worker count are required.")
    run, config, batches = load(args.source, args.dataset)
    budget = args.budget_per_question
    if budget not in config.budget_per_question:
        parser.error("Use a budget from the original experiment.")
    config.key = demo.api_key()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock, ThreadPoolExecutor(args.workers) as executor:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        existing = exp.Attempts(args.cache, config, executor, no_call)
        continuation = exp.Attempts(args.output / "attempts.sqlite3", config, executor)
        try:
            batches_result, details = run_pair(run, config, batches, existing, continuation, budget)
            config.budget_per_question = [budget]
            summary, comparisons = exp.summarize(batches_result, config, {"paired_strategy": (("continue", "restart"),)})
            selected = {}
            for name in ("restart", "continue"):
                entries = [q for q in details if q["policy"] == name]
                selected[name] = {
                    "questions": len(entries), "correct": sum(q["correct"] for q in entries),
                    "generated_tokens": sum(q["retry_generated_tokens"] for q in entries),
                    "input_tokens": sum(q["retry_input_tokens"] for q in entries),
                }
            exp.write_json(args.output / "results.json", {
                "source": str(args.source.resolve()), "split": config.eval_split, "model": config.model,
                "budget_per_question": budget, "retry_cap": config.retry_cap, "selected": selected,
                "batches": batches_result, "summary": summary, "comparisons": comparisons,
                "invocation": {"new_calls": continuation.fetched, "cache_hits": continuation.cached},
            })
            exp.write_csv(args.output / "summary.csv", summary)
            exp.write_csv(args.output / "comparisons.csv", comparisons)
            exp.write_csv(args.output / "paired_questions.csv", details)
        finally:
            existing.close()
            continuation.close()
    print(f"Saved paired continuation results in {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
