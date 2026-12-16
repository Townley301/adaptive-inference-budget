"""M1 estimation and budget-replay engine (identical for tasks B and C).

Rules implemented literally from the packages:
  * dev-set M1 per retry cap R: rescue = wrong->right / class total,
    spoil = right->wrong / class total, net = rescue - spoil;
  * empty class -> pooled dev rate, disclosed;
  * test replay: per batch budget n*B, deduct actual first-answer generation,
    order by policy, retry one question at a time while remaining >= R, at most
    one retry per question, deduct actual retry generation;
  * selection never sees retry outcomes, only dev-estimated class scores.
"""
from __future__ import annotations

import random
from collections import defaultdict

CLASSES = ("truncated", "parsed", "unparsed")
POLICIES = ("uniform", "random", "truncated", "m1_rescue", "m1_net")


# ------------------------------------------------------------------ M1 -------
def estimate_m1(dev_pairs: list[dict]) -> dict:
    """dev_pairs: {qid, class, first_correct, retry_parseable, retry_correct}."""
    per = {}
    for c in CLASSES:
        rows = [r for r in dev_pairs if r["class"] == c]
        n = len(rows)
        resc = sum(1 for r in rows if not r["first_correct"] and r["retry_parseable"] and r["retry_correct"])
        spoil = sum(1 for r in rows if r["first_correct"] and r["retry_parseable"] and not r["retry_correct"])
        per[c] = {"n": n, "rescues": resc, "spoils": spoil,
                  "rescue": resc / n if n else None,
                  "spoil": spoil / n if n else None}

    n_all = len(dev_pairs)
    pooled_rescue = sum(1 for r in dev_pairs if not r["first_correct"] and r["retry_parseable"] and r["retry_correct"]) / n_all if n_all else 0.0
    pooled_spoil = sum(1 for r in dev_pairs if r["first_correct"] and r["retry_parseable"] and not r["retry_correct"]) / n_all if n_all else 0.0

    empty = [c for c in CLASSES if per[c]["n"] == 0]
    for c in CLASSES:
        if per[c]["rescue"] is None:
            per[c]["rescue"] = pooled_rescue
        if per[c]["spoil"] is None:
            per[c]["spoil"] = pooled_spoil
        per[c]["net"] = per[c]["rescue"] - per[c]["spoil"]
        per[c]["fallback_used"] = c in empty
    return {"classes": per, "pooled": {"rescue": pooled_rescue, "spoil": pooled_spoil},
            "empty_classes": empty, "n_dev": n_all}


# --------------------------------------------------------------- ordering ----
def order_questions(policy: str, rows: list[dict], batch_index: int, seed: int,
                    m1: dict) -> list[str]:
    """Deterministic order of question ids for one batch."""
    ids = sorted(r["qid"] for r in rows)
    if policy == "uniform":
        return ids
    random.Random(f"{seed}:{batch_index}").shuffle(ids)
    cls = {r["qid"]: r["class"] for r in rows}
    if policy == "random":
        return ids
    if policy == "truncated":
        return sorted(ids, key=lambda i: cls[i] != "truncated")
    if policy in ("m1_rescue", "m1_net"):
        field = "rescue" if policy == "m1_rescue" else "net"
        return sorted(ids, key=lambda i: -m1["classes"][cls[i]][field])
    raise ValueError(policy)


def replay_batch(rows: list[dict], policy: str, B: int, R: int, batch_index: int,
                 seed: int, m1: dict, batch_cap: int | None = None) -> dict:
    """Replay one batch for one policy.

    rows: {qid, first_correct, first_out, first_in, class, retry_parseable,
           retry_correct, retry_out, retry_in, unif_correct?, unif_out?, unif_in?}
    """
    n = len(rows)
    cap = int(batch_cap) if batch_cap is not None else n * B
    decisions = {}

    if policy == "uniform":
        spent = 0
        in_tok = 0
        correct = 0
        missing = 0
        for r in rows:
            if r.get("unif_correct") is None:
                missing += 1
                decisions[r["qid"]] = {"retried": False, "missing": True}
                continue
            spent += int(r.get("unif_out") or 0)
            in_tok += int(r.get("unif_in") or 0)
            correct += int(bool(r["unif_correct"]))
            decisions[r["qid"]] = {"retried": False, "missing": False,
                                   "final_correct": bool(r["unif_correct"]),
                                   "final_answer": r.get("unif_answer"),
                                   "gold": r.get("gold"),
                                   "first_out": 0, "retry_out": int(r.get("unif_out") or 0),
                                   "in_tokens": int(r.get("unif_in") or 0)}
        return {"policy": policy, "B": B, "R": R, "batch_index": batch_index,
                "n": n - missing, "missing": missing, "cap": cap, "first_spend": 0,
                "retry_spend": spent, "spent": spent, "input_tokens": in_tok,
                "n_retries": 0, "correct": correct, "rescued": 0, "spoiled": 0,
                "decisions": decisions, "excluded": False}

    eligible = [r for r in rows if r.get("first_correct") is not None]
    first_spend = sum(int(r.get("first_out") or 0) for r in eligible)
    first_in = sum(int(r.get("first_in") or 0) for r in eligible)
    remaining = cap - first_spend
    over_at_start = remaining < 0

    order = order_questions(policy, eligible, batch_index, seed, m1)
    by_id = {r["qid"]: r for r in rows}
    retried: set[str] = set()

    if over_at_start:
        return {"policy": policy, "B": B, "R": R, "batch_index": batch_index,
                "n": 0, "missing": 0, "cap": cap, "first_spend": first_spend,
                "retry_spend": 0, "spent": first_spend, "input_tokens": first_in,
                "n_retries": 0, "correct": 0, "rescued": 0, "spoiled": 0,
                "decisions": {}, "excluded": True,
                "excluded_reason": "first answers already exceed cap"}

    for qid in order:
        if remaining < R or remaining <= 0:
            break
        r = by_id[qid]
        if qid in retried:
            continue
        if r.get("retry_parseable") is None and r.get("retry_correct") is None:
            # failed retry request: not an answer, do not spend budget on it
            continue
        cost = int(r.get("retry_out") or 0)
        if cost > remaining:
            # a retry could not have fitted; the spec stops at remaining < R and
            # retry cap R, so this only guards against corrupted usage
            continue
        retried.add(qid)
        remaining -= cost

    correct = rescued = spoiled = missing = 0
    retry_spend = 0
    retry_in = 0
    for r in rows:
        qid = r["qid"]
        if r.get("first_correct") is None:
            missing += 1
            decisions[qid] = {"retried": False, "missing": True}
            continue
        first_ok = bool(r["first_correct"])
        was_retried = qid in retried
        if was_retried:
            retry_spend += int(r.get("retry_out") or 0)
            retry_in += int(r.get("retry_in") or 0)
        if was_retried and r.get("retry_parseable"):
            final_ok = bool(r.get("retry_correct"))
            final_ans = r.get("retry_answer")
        else:
            final_ok = first_ok
            final_ans = r.get("first_answer")
        correct += int(final_ok)
        rescued += int(not first_ok and final_ok)
        spoiled += int(first_ok and not final_ok)
        decisions[qid] = {"retried": was_retried, "missing": False,
                          "first_correct": first_ok, "final_correct": final_ok,
                          "first_answer": r.get("first_answer"),
                          "first_status": r.get("class"),
                          "gold": r.get("gold"),
                          "final_answer": final_ans,
                          "first_out": int(r.get("first_out") or 0),
                          "retry_out": int(r.get("retry_out") or 0) if was_retried else 0,
                          "in_tokens": int(r.get("first_in") or 0)
                          + (int(r.get("retry_in") or 0) if was_retried else 0)}

    return {"policy": policy, "B": B, "R": R, "batch_index": batch_index,
            "n": n - missing, "missing": missing, "cap": cap,
            "first_spend": first_spend, "retry_spend": retry_spend,
            "spent": first_spend + retry_spend, "input_tokens": first_in + retry_in,
            "n_retries": len(retried), "correct": correct, "rescued": rescued,
            "spoiled": spoiled, "decisions": decisions, "excluded": False}


def replay_all(batches: list[list[dict]], policy: str, B: int, R: int, seed: int,
               m1: dict, caps: list[int] | None = None) -> dict:
    """Replay every batch and aggregate. caps overrides per-batch budgets."""
    per_batch = []
    for i, rows in enumerate(batches, start=1):
        cap = caps[i - 1] if caps is not None else None
        per_batch.append(replay_batch(rows, policy, B, R, i, seed, m1, batch_cap=cap))

    included = [b for b in per_batch if not b["excluded"]]
    n = sum(b["n"] for b in included)
    correct = sum(b["correct"] for b in included)
    firsts = [d for b in included for d in b["decisions"].values()
              if not d.get("missing") and d.get("first_status")]
    trunc = (sum(1 for d in firsts if d["first_status"] == "truncated") / len(firsts)
             if firsts else None)
    first_acc = (sum(1 for d in firsts if d.get("first_correct")) / len(firsts)
                 if firsts else None)
    return {
        "policy": policy, "B": B, "R": R,
        "n": n, "correct": correct,
        "accuracy": correct / n if n else None,
        "first_answer_accuracy": first_acc,
        "first_truncation_rate": trunc,
        "input_tokens": sum(b.get("input_tokens") or 0 for b in included),
        "generated_tokens": sum(b["spent"] for b in included),
        "first_spend": sum(b["first_spend"] for b in included),
        "retry_spend": sum(b["retry_spend"] for b in included),
        "n_retries": sum(b["n_retries"] for b in included),
        "retry_rate": (sum(b["n_retries"] for b in included) / n) if n else None,
        "rescued": sum(b["rescued"] for b in included),
        "spoiled": sum(b["spoiled"] for b in included),
        "unused_budget": sum(b["cap"] - b["spent"] for b in included),
        "missing": sum(b["missing"] for b in included),
        "batches": per_batch,
        "excluded_batches": [b["batch_index"] for b in per_batch if b["excluded"]],
        "coverage_batches": len(included) / len(per_batch) if per_batch else None,
        "over_budget": any(b["spent"] > b["cap"] for b in included),
    }


# ------------------------------------------------------------- comparison ----
def paired_delta(base: dict, other: dict, seed: int = 4, n_boot: int = 2000) -> dict:
    """Paired accuracy difference over questions present in both replays."""
    d_base = {qid: d for b in base["batches"] for qid, d in b["decisions"].items()
              if not d.get("missing")}
    d_other = {qid: d for b in other["batches"] for qid, d in b["decisions"].items()
               if not d.get("missing")}
    common = sorted(set(d_base) & set(d_other))
    if not common:
        return {"n_paired": 0, "delta_pp": None, "ci95_pp": None}
    diffs = [int(d_other[q].get("final_correct", False)) - int(d_base[q].get("final_correct", False))
             for q in common]
    mean = sum(diffs) / len(diffs) * 100
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(len(diffs))] for _ in range(len(diffs)))
        boots.append(s / len(diffs) * 100)
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots)) - 1]
    return {"n_paired": len(common), "delta_pp": mean, "ci95_pp": [lo, hi],
            "n_policy_right": sum(1 for q in common if d_other[q].get("final_correct")),
            "n_base_right": sum(1 for q in common if d_base[q].get("final_correct"))}


def verify(all_results: list[dict], batches: list[list[dict]]) -> dict:
    """Structural checks: same question set, no double retry, no overspend."""
    expected = {r["qid"] for b in batches for r in b}
    problems = []
    for res in all_results:
        seen = set()
        for b in res["batches"]:
            if b["n_retries"] > b["n"]:
                problems.append(f"{res['policy']} B={res['B']} R={res['R']} batch {b['batch_index']}: retries > n")
            if b["spent"] > b["cap"]:
                problems.append(f"{res['policy']} B={res['B']} R={res['R']} batch {b['batch_index']}: overspend {b['spent']}>{b['cap']}")
            for qid, d in b["decisions"].items():
                seen.add(qid)
        if seen != expected:
            problems.append(f"{res['policy']} B={res['B']} R={res['R']}: question set mismatch "
                            f"({len(seen)} vs {len(expected)})")
    return {"ok": not problems, "problems": problems}
