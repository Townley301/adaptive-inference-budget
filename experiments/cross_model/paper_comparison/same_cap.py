"""Offline two-draw allocation benchmark. Usage: python3 -B same_cap.py PAPER_ROOT

Draws are separate generations at the SAME cap, always new then old. Results
condition on the two cached answers and one fixed random tie-break per batch.
Each question receives a first attempt. At most floor(n/2) questions per batch
get one more. A separate ada_free variant allows skipping questions. No budget recycling from early stops. This restricted experiment
tests allocation, not the papers' full sampling regimes or verifier models.

Ada-BoK: query-only logistic probe trained on the mean of the two dev outcomes.
Its predicted second-draw increment is lambda*(1-lambda) under an oracle verifier.
ELIM: one arm per question, threshold 0.97, one random round on the remaining active questions.
M2: same-cap adaptation of the project's unmodified ranking model. Its fitted
benefit assumes parseable replacement. At evaluation all methods instead share
the same dev-only correctness estimator. A second answer replaces the first
only for a strictly higher score. Gold labels at test time serve only to measure
accuracy and any-correct coverage, never to choose a question or an answer.
"""
import argparse
import csv
import json
import math
import random
import re
import statistics
from repo_inputs import dataset_path, replay_module
from functools import lru_cache
from pathlib import Path

MODELS = ("qwen4-max", "qwen4-35b-a3b")
CAPS = (96, 480)
POLICIES = ("first", "random", "ada_bok", "ada_free", "elim", "m2")
THRESHOLD = 0.97
K = 30


class TextCounts:
    """Only statistics read by replay_qwen.fit are present in the data."""
    def __init__(self, row):
        self.chars = int(row["chars"])
        self.counts = {"\n": int(row["newlines"]), "=": int(row["equals"])}

    def __len__(self):
        return self.chars

    def count(self, char):
        return self.counts[char]


def load_data(folder, dataset, model):
    with dataset_path(dataset).open(encoding="utf-8") as f:
        bank = [json.loads(line) for line in f if line.strip()]
    data = {r["id"]: r for r in bank if r["split"] in ("development", "test")}
    dev = [i for i, r in data.items() if r["split"] == "development"]
    test = [i for i, r in data.items() if r["split"] == "test"]
    random.Random(4).shuffle(test)
    draws = {(c, d): {} for c in CAPS for d in ("new", "old")}
    with (folder / f"{model}_{dataset}.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            i, c, d = row["id"], int(row["cap"]), row["draw"]
            if i not in data or c not in CAPS:
                continue
            if (c, d) not in draws or i in draws[c, d]:
                raise ValueError(f"Unexpected or duplicate draw: {model} {i} {c} {d}")
            a = dict(cap=c, answer=int(row["answer"]) if row["answer"] else None,
                     finish=row["finish"], tokens=int(row["tokens"]),
                     inputTokens=int(row["inputTokens"]))
            if not (a["finish"] in ("stop", "length") and
                    0 < a["tokens"] <= c and a["inputTokens"] > 0):
                raise ValueError(f"Invalid draw: {model} {i} {c} {d}")
            if d == "new":
                a["text"] = TextCounts(row)
            draws[c, d][i] = a
    for key, answers in draws.items():
        if answers.keys() != data.keys():
            raise ValueError(f"Missing draws for {model} {dataset} {key}")
    return data, dev, test, draws


def query_features(q):
    return tuple(math.log1p(v) for v in
                 (len(q), len(re.findall(r"\d+", q)), len(re.findall(r"[+*/=\-]", q))))


def solve(a, b):
    """Small dense system for logistic Newton steps."""
    rows = [row + [v] for row, v in zip(a, b)]
    for j in range(len(rows)):
        k = max(range(j, len(rows)), key=lambda i: abs(rows[i][j]))
        rows[j], rows[k] = rows[k], rows[j]
        pivot = rows[j][j]
        rows[j] = [v / pivot for v in rows[j]]
        for i, row in enumerate(rows):
            if i != j:
                rows[i] = [v - row[j]*p for v, p in zip(row, rows[j])]
    return [row[-1] for row in rows]


def logistic(qx, labels):
    """Summed soft-label cross entropy + 0.5 * ||slopes||^2. No penalty on intercept."""
    columns = list(zip(*(qx[i] for i in labels)))
    mu = [statistics.mean(c) for c in columns]
    sd = [statistics.pstdev(c) or 1 for c in columns]
    x = {i: (1.,) + tuple((v - m)/s for v, m, s in zip(row, mu, sd))
         for i, row in qx.items()}
    mean = statistics.mean(labels.values())
    if mean in (0, 1):
        return dict.fromkeys(qx, mean)
    w = [math.log(mean/(1-mean))] + [0.] * len(mu)
    def probability(row):
        z = max(-35., min(35., sum(a*b for a, b in zip(row, w))))
        return 1/(1 + math.exp(-z))
    for _ in range(60):
        grad = [0.] + w[1:]
        hess = [[float(j == k and j != 0) for k in range(len(w))] for j in range(len(w))]
        for i, y in labels.items():
            p = probability(x[i])
            for j, v in enumerate(x[i]):
                grad[j] += (p - y)*v
                for k, u in enumerate(x[i]):
                    hess[j][k] += p*(1-p)*v*u
        step = solve(hess, grad)
        # Damping bounds very large initial steps for nearly separable outcomes.
        size = max(map(abs, step))
        w = [v - d/max(1., size/2.) for v, d in zip(w, step)]
        if size < 1e-9:
            break
    else:
        raise ArithmeticError("Logistic probe failed to converge")
    return {i: probability(row) for i, row in x.items()}


def make_reward(data, dev, first, second=None):
    """Fit one model/dataset/cap at a time. Returns score(question_id, draw).

    Match parsed dev draws by finish, falling back to all parsed dev draws if
    no matching draw exists. Use only features shared by the old and new logs.
    Choose the closest matching draw of each dev question (average tied labels)
    and average up to 30 nearest distinct questions. Unparsed outputs score 0.
    """
    def features(i, tokens, answer):
        return query_features(data[i]["question"]) + (
            math.log1p(tokens), math.log1p(len(str(abs(answer)))), float(answer < 0))

    examples = []
    for i in dev:
        if data[i].get("split", "development") != "development":
            raise ValueError("Reward training must only use development IDs")
        for source in (first, second):
            if source is None:
                continue
            a = source[i]
            if a["answer"] is not None:
                x = features(i, a["tokens"], a["answer"])
                examples.append((i, a["finish"], x, int(a["answer"] == data[i]["answer"])))
    scale = [statistics.pstdev(c) or 1. for c in zip(*(x for _, _, x, _ in examples))]
    def normalize(x):
        return tuple(v / s for v, s in zip(x, scale))

    pools = {key: {} for key in ("length", "stop", "all")}
    for i, finish, x, y in examples:
        for key in (finish, "all"):
            pools[key].setdefault(i, []).append((normalize(x), y))

    @lru_cache(maxsize=8192)
    def estimate(i, finish, tokens, answer):
        if answer is None or not examples:
            return 0.
        q = normalize(features(i, tokens, answer))
        neighbors = []
        for draws in (pools[finish] or pools["all"]).values():
            # Stable dev-order tie-break across different questions.
            d0 = math.dist(q, draws[0][0])
            y = draws[0][1]
            if len(draws) == 2:
                d1 = math.dist(q, draws[1][0])
                if d1 == d0:
                    y = (y + draws[1][1]) / 2
                elif d1 < d0:
                    d0, y = d1, draws[1][1]
            neighbors.append((d0, y))
        neighbors.sort(key=lambda z: z[0])
        near = neighbors[:K]
        return sum(y for _, y in near)/len(near)

    def score(i, item):
        if item is None or item.get("answer") is None:
            return 0.
        return estimate(i, item["finish"], item["tokens"], item["answer"])

    return score


def fit_rankings(replay, data, dev, test, first, dev_second):
    """Hide test labels and all second test draws from both ranking models."""
    qx = {i: query_features(r["question"]) for i, r in data.items()}
    labels = {i: (int(first[i]["answer"] == data[i]["answer"]) +
                  int(dev_second[i]["answer"] == data[i]["answer"]))/2 for i in dev}
    probs = logistic(qx, labels)
    m2 = replay.fit(data, dev, test, first, dev_second)[0]["m2"]
    return {"ada_bok": {i: probs[i]*(1-probs[i]) for i in test}, "m2": m2, "probability": probs}


def allocation(batch, index, scores, rewards):
    """Restrictions here ensure no exposure of unallocated second attempts."""
    order = sorted(batch)
    random.Random(f"4:{index}").shuffle(order)
    count = len(batch)//2
    active = [i for i in order if rewards[i] < THRESHOLD]
    picks = {"first": set(), "random": set(order[:count]), "elim": set(active[:count])}
    for policy in ("ada_bok", "m2"):
        picks[policy] = set(sorted(order, key=scores[policy].get, reverse=True)[:count])
    # The unconstrained math variant permits zero attempts. Rank both increments
    # across the whole batch. Stable sorting puts a tied first attempt first.
    increments = [(scores[field][i], step, i)
                  for step, field in enumerate(("probability", "ada_bok")) for i in order]
    increments.sort(key=lambda x: -x[0])
    chosen = increments[:len(batch)+count]
    allocated = [{i for _, t, i in chosen if t == step} for step in (0,1)]
    assert allocated[1] <= allocated[0]
    picks["ada_free"] = allocated[1]
    return picks, set(batch)-allocated[0]


def evaluate_case(replay, data, dev, test, first, second, model, dataset, cap, tables):
    visible = {i: (r if r["split"] == "development" else {"question": r["question"]})
               for i, r in data.items()}
    dev_second = {i: second[i] for i in dev}
    scores = fit_rankings(replay, visible, dev, test, first, dev_second)
    reward = make_reward(visible, dev, first, dev_second)
    meta = dict(model=model, dataset=dataset, cap=cap)
    batches = {p: [] for p in POLICIES}
    for idx, start in enumerate(range(0, len(test), 20), 1):
        group = test[start:start+20]
        n = len(group)
        first_scores = {i: reward(i, first[i]) for i in group}
        choices, skipped = allocation(group, idx, scores, first_scores)
        for p in POLICIES:
            picks = choices[p]
            rows = []
            for i in group:
                if p == "ada_free" and i in skipped:
                    rows.append(dict(**meta, policy=p, batch=idx, id=i, first_score=None, second_score=None,
                        retried=0, switched=0, answer=None, correct=0, covered=0, fix=0, loss=0, inputs=0, generated=0))
                    continue
                a = first[i]
                b = second[i] if i in picks else None
                r1 = first_scores[i]
                r2 = reward(i, b) if b is not None else None
                switch = b is not None and r2 > r1
                final = b if switch else a
                # Test labels become visible for measurement only.
                gold = data[i]["answer"]
                orig, right = a["answer"] == gold, final["answer"] == gold
                rows.append(dict(**meta, policy=p, batch=idx, id=i,
                    first_score=r1, second_score=r2, retried=int(b is not None),
                    switched=int(switch), answer=final["answer"], correct=int(right),
                    covered=int(orig or (b is not None and b["answer"] == gold)),
                    fix=int(right and not orig), loss=int(orig and not right),
                    inputs=a["inputTokens"] + (b["inputTokens"] if b else 0),
                    generated=a["tokens"] + (b["tokens"] if b else 0)))
            totals = {k: sum(r[k] for r in rows) for k in
                      ("correct", "covered", "retried", "switched", "fix", "loss",
                       "inputs", "generated")}
            entry = dict(**meta, policy=p, batch=idx, n=n, **totals,
                         calls=n+len(picks)-(len(skipped) if p=="ada_free" else 0), call_limit=n+n//2, skipped=len(skipped) if p=="ada_free" else 0)
            if not (entry["correct"] <= entry["covered"] <= n and
                    entry["calls"] <= entry["call_limit"] and
                    entry["generated"] <= entry["calls"]*cap):
                raise AssertionError(entry)
            batches[p].append(entry)
            tables["batches"].append(entry)
            tables["predictions"].extend(rows)

    for p, records in batches.items():
        totals = {k: sum(r[k] for r in records) for k in
                  ("n", "correct", "covered", "retried", "switched", "fix", "loss",
                   "calls", "inputs", "generated", "call_limit", "skipped")}
        tables["summary"].append(dict(**meta, policy=p, **totals,
            accuracy=totals["correct"]/totals["n"], coverage=totals["covered"]/totals["n"]))
        if p != "m2":
            tables["paired"].append(contrast(meta, batches["m2"], records, p))


@lru_cache(maxsize=None)
def resamples(sizes):
    rng = random.Random(42)
    draws = []
    for _ in range(2000):
        indices = rng.choices(range(len(sizes)), k=len(sizes))
        draws.append((indices, sum(sizes[j] for j in indices)))
    return draws


def contrast(meta, ours, reference, name):
    sizes = tuple(r["n"] for r in ours)
    assert sizes == tuple(r["n"] for r in reference)
    stats = dict(**meta, policy="m2", reference=name, n=sum(sizes))
    for metric, prefix in [("correct", ""), ("covered", "coverage_")]:
        delta = [u[metric]-v[metric] for u, v in zip(ours, reference)]
        samples = sorted(100*sum(delta[j] for j in draw)/n for draw, n in resamples(sizes))
        stats[prefix+"delta_pp"] = 100*sum(delta)/sum(sizes)
        stats[prefix+"lo_pp"] = samples[50]
        stats[prefix+"hi_pp"] = samples[1950]
    return stats


def run(root):
    root = Path(root).resolve()
    replay_qwen = replay_module()
    tables = {k: [] for k in ("summary", "batches", "paired", "predictions")}
    for model in MODELS:
        for dataset in ("gsm", "math"):
            data, dev, test, draws = load_data(root / "data", dataset, model)
            for cap in CAPS:
                evaluate_case(replay_qwen, data, dev, test,
                              draws[cap, "new"], draws[cap, "old"],
                              model, dataset, cap, tables)
    dest = root / "results" / "same_cap"
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        with (dest / (name+".csv")).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}: {len(rows)} rows")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
