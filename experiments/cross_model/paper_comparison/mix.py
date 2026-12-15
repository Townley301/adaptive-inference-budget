"""Offline supplementary model routing, separate from shared token budgets.

One 480-cap answer per query. Each batch uses floor(n * max_pct / 100)
Max calls. The baseline integrates over all uniform subsets of that size.
Only development labels enter fitting. No API, model weights or third-party tools.
"""
import csv
import json
import math
import random
import re
import statistics as st
import sys
from pathlib import Path
from repo_inputs import dataset_path

BIG, SMALL = "qwen4-max", "qwen4-35b-a3b"
RANDOM, RIDGE, KNN = "random_expected", "damani_ridge", "project_knn"
METRICS = ("correct", "inputs", "generated")


def read_draws(data, ds, model):
    rows = {}
    with (data / f"{model}_{ds}.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["cap"]) != 480:
                continue
            key = r["id"], r["draw"]
            assert key not in rows and 0 < int(r["tokens"]) <= 480
            rows[key] = (int(r["answer"]) if r["answer"] else None,
                         int(r["inputTokens"]), int(r["tokens"]))
    return rows


def features(q):
    return [math.log1p(v) for v in
            (len(q), len(re.findall(r'\d+', q)), len(re.findall(r'[+*/=\-]', q)))]


def fit(questions, dev, test, gains):
    # One equally weighted target per development question, averaging both draws.
    x = {i: features(questions[i]) for i in dev + test}
    cols = list(zip(*(x[i] for i in dev)))
    mu, sd = [st.mean(c) for c in cols], [st.pstdev(c) or 1 for c in cols]
    z = {i: [(v - m) / s for v, m, s in zip(x[i], mu, sd)] for i in x}
    y = {i: st.mean(1 / (1 + math.exp(-v)) for v in gains[i]) for i in dev}
    base = st.mean(y.values())
    # Centered design and targets give the unpenalized intercept. Solve 3x3 ridge.
    a = [[sum(z[i][j] * z[i][k] for i in dev) + 10 * (j == k) for k in range(3)]
         + [sum(z[i][j] * (y[i] - base) for i in dev)] for j in range(3)]
    for j in range(3):
        a[j] = [v / a[j][j] for v in a[j]]
        for k in range(3):
            if k != j:
                a[k] = [v - a[k][j] * w for v, w in zip(a[k], a[j])]
    ridge = {i: base + sum(v * r[-1] for v, r in zip(z[i], a)) for i in test}
    knn = {}
    for i in test:
        def distance(j):
            return sum(((v - w) / s)**2 for v, w, s in zip(x[i], x[j], sd))
        near = sorted(dev, key=distance)[:30]
        knn[i] = st.mean(v for j in near for v in gains[j])
    return {RIDGE: ridge, KNN: knn}


def contrast(sizes, diff):
    # Match the project bootstrap. Random-router contrasts use conditional means.
    rng = random.Random(42)
    samples = []
    for _ in range(2000):
        ids = rng.choices(range(len(sizes)), k=len(sizes))
        samples.append(100 * sum(diff[j] for j in ids) / sum(sizes[j] for j in ids))
    samples.sort()
    return dict(delta_pp=100 * sum(diff) / sum(sizes), lo_pp=samples[50], hi_pp=samples[1950])


def evaluate(data, ds, out):
    rows = [json.loads(line) for line in dataset_path(ds).read_text().splitlines()]
    dev, test = [[r["id"] for r in rows if r["split"] == s] for s in ("development", "test")]
    assert len(set(dev + test)) == len(dev) + len(test)
    questions = {r["id"]: r["question"] for r in rows}
    gold_dev = {r["id"]: r["answer"] for r in rows if r["split"] == "development"}
    large, small = [read_draws(data, ds, m) for m in (BIG, SMALL)]
    gains = {i: [int(large[i, d][0] == gold_dev[i]) - int(small[i, d][0] == gold_dev[i])
                 for d in ("new", "old")] for i in dev}
    scores = fit(questions, dev, test, gains)
    random.Random(4).shuffle(test)
    groups = [test[j:j + 20] for j in range(0, len(test), 20)]
    plans = []
    for idx, g in enumerate(groups, 1):
        order = sorted(g)
        random.Random(f"4:{idx}").shuffle(order)
        rank = {p: sorted(order, key=s.get, reverse=True) for p, s in scores.items()}
        plans.append(rank)
        for i in g:
            out["ranks"].append(dict(dataset=ds, batch=idx, id=i, **{
                p + "_rank": rank[p].index(i) + 1 for p in scores}))

    # Test outcomes enter only after both model rankings are frozen.
    gold = {r["id"]: r["answer"] for r in rows if r["split"] == "test"}
    def observe(model, i):
        answer, inp, gen = model[i, "new"]
        return int(answer == gold[i]), inp, gen

    sizes = list(map(len, groups))
    for pct in (25, 50, 75):
        case = dict(dataset=ds, max_pct=pct)
        hits = {}
        for p in (RANDOM, RIDGE, KNN):
            batches = []
            for idx, (g, rank) in enumerate(zip(groups, plans), 1):
                n = len(g)
                k = n * pct // 100
                if p == RANDOM:
                    # An item belongs to a uniformly random k-subset with probability k/n.
                    values = [(k * sum(a) + (n - k) * sum(b)) / n for a, b in
                              zip(zip(*(observe(large, i) for i in g)), zip(*(observe(small, i) for i in g)))]
                else:
                    chosen = set(rank[p][:k])
                    assert len(chosen) == k
                    values = list(map(sum, zip(*(observe(large if i in chosen else small, i) for i in g))))
                batches.append(dict(**case, policy=p, batch=idx, n=n, max_calls=k, small_calls=n-k,
                                    **dict(zip(METRICS, values))))
            out["batches"].extend(batches)
            hits[p] = [r["correct"] for r in batches]
            totals = {k: sum(b[k] for b in batches) for k in ("n", "max_calls", "small_calls", *METRICS)}
            assert totals["max_calls"] + totals["small_calls"] == len(test)
            out["summary"].append(dict(**case, policy=p, **totals,
                                       accuracy=totals["correct"] / totals["n"]))
        for p, ref in ((RIDGE, RANDOM), (KNN, RANDOM), (KNN, RIDGE)):
            diff = [a - b for a, b in zip(hits[p], hits[ref])]
            out["comparisons"].append(dict(**case, policy=p, reference=ref, **contrast(sizes, diff)))


def main(root):
    out = {name: [] for name in ("summary", "batches", "comparisons", "ranks")}
    for ds in ("gsm", "math"):
        evaluate(root / "data", ds, out)
    dest = root / "results" / "mix"
    dest.mkdir(exist_ok=True, parents=True)
    for name, rows in out.items():
        with (dest / f"{name}.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
