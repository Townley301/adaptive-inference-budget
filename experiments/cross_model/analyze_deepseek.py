"""Validate the DeepSeek-Flash full run and print cross-model comparison tables.

Reads local results only; no API calls. Run from this directory:
    python3 -B analyze_deepseek.py
"""
import csv, hashlib, json, math, os, random, sqlite3, statistics as st, sys
from collections import defaultdict
from contextlib import closing
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

DS = "deepseek-flash"
DS_REF = "deepseek-flash-reference"
QWEN_MAX = "qwen4-max"
QWEN_35B = "qwen4-35b-a3b"
MODELS = (DS, QWEN_MAX, QWEN_35B, DS_REF)
POLICIES = ("uniform", "random", "truncated", "m1_rescue", "m1_net", "m2", "ridge_q",
            "ridge_first", "ridge_q_fixed", "ridge_first_fixed", "length", "route", "m2_plus")
DATASETS = {"gsm": (200, "gsm8k.jsonl"), "math": (311, "math500_integer_pilot.jsonl")}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def dataset(name):
    data = {}
    for line in (ROOT / "data" / DATASETS[name][1]).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["split"] != "calibration":
            data[row["id"]] = row
    return data


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def full_dir(model, name):
    if model == QWEN_MAX:
        return HERE / "results" / name / "full"
    return HERE / "results" / model / name / "full"


def ensure(value, msg):
    if not value:
        raise AssertionError(msg)


def validate_deepseek():
    for name, (n_expected, _) in DATASETS.items():
        path = full_dir(DS, name)
        groups = defaultdict(list)
        used = defaultdict(int)
        for r in read(path / "predictions.csv"):
            key = r["budget"], r["policy"]
            groups[key].append(r)
            used[key, r["batch"]] += int(r["generated"])
        summary = read(path / "summary.csv")
        ensure(len(groups) == len(summary) == 39, f"{name}: expected 39 summary rows")
        for s in summary:
            rows = groups[s["budget"], s["policy"]]
            ensure(len(rows) == len({r["id"] for r in rows}) == int(s["n"]) == n_expected,
                   f"{name}/{s['budget']}/{s['policy']}: wrong n")
            for field in ("correct", "retried", "inputs", "generated", "ms"):
                ensure(sum(int(r[field]) for r in rows) == int(s[field]),
                       f"{name}/{s['budget']}/{s['policy']}: {field} mismatch")
            ensure(int(s["correct"]) / n_expected == float(s["accuracy"]),
                   f"{name}/{s['budget']}/{s['policy']}: accuracy mismatch")
        for b in read(path / "batches.csv"):
            value = used.pop(((b["budget"], b["policy"]), b["batch"]))
            ensure(value == int(b["used"]) <= int(b["limit"]) == int(b["n"]) * int(b["budget"]),
                   f"{name}: batch budget mismatch")
        ensure(not used, f"{name}: unused budget records")
    print("Validated 78 DeepSeek summary rows and all batch budgets.")


def all_summaries():
    out = []
    for name in DATASETS:
        for s in read(full_dir(DS, name) / "summary.csv"):
            out.append(dict(model=DS, **s))
        for model in (QWEN_MAX, QWEN_35B):
            for s in read(full_dir(model, name) / "summary.csv"):
                out.append(dict(model=model, **s))
    for r in read(HERE / "deepseek_reference.csv"):
        out.append(dict(model=DS_REF, **r))
    ensure(len(out) == 312, "expected 312 summary rows")
    return out


def write_combined(rows):
    rows = sorted(rows, key=lambda r: (MODELS.index(r["model"]), tuple(DATASETS).index(r["dataset"]),
                                       int(r["budget"]), POLICIES.index(r["policy"])))
    fields = ["model", "dataset", "budget", "policy", "n", "accuracy", "correct", "retried",
              "fix", "loss", "inputs", "generated", "ms", "calls", "retry_rate", "per_1k"]
    out = [{k: r[k] for k in fields} for r in rows]
    path = HERE / "results" / "comparison" / "combined_deepseek.csv"
    write_csv(path, out)
    print("Wrote", path.relative_to(ROOT), f"({len(out)} rows)")


def run_context():
    config = json.loads((full_dir(DS, "gsm") / "config.json").read_text(encoding="utf-8"))
    url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/") + "/chat/completions"
    run = digest([url, config["params"], config["system"], config["run_id"], "max_tokens-v1"])
    return config, run


def run_stats():
    config, run = run_context()
    ensure(config["run_id"] == "comp7608-deepseek-20261215", "unexpected run id")
    db_path = HERE / "runs" / "deepseek.sqlite3"
    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
        status = dict(db.execute("SELECT status,count(*) FROM calls WHERE run=? GROUP BY status", (run,)))
        rows = db.execute("SELECT job,payload FROM calls WHERE run=? AND status='ok' ORDER BY rowid", (run,)).fetchall()
    unique = {}
    for job, payload in rows:
        unique.setdefault(job, json.loads(payload))
    ensure(len(unique) == 3865, f"expected 3865 successful job records, got {len(unique)}")
    inputs = sum(x["inputTokens"] for x in unique.values())
    outputs = sum(x["tokens"] for x in unique.values())
    cached = 0
    for x in unique.values():
        usage = x.get("usage", {})
        cached += usage.get("prompt_cache_hit_tokens",
                            (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    ms = sorted(x["ms"] for x in unique.values())
    p95 = ms[math.ceil(0.95 * len(ms)) - 1]
    ensure(status.get("pending", 0) == 0, "run still has pending calls")
    print("\nRUN STATS", config["run_id"], status)
    print(f"success={len(unique)} inputs={inputs} outputs={outputs} cached={cached} "
          f"median_ms={st.median(ms):.0f} p95_ms={p95} total_ms={sum(ms)}")
    return unique, run


def compute_by_cap(unique):
    rows = []
    for name, (_, _) in DATASETS.items():
        data = dataset(name)
        for split in ("development", "test"):
            ids = [i for i, r in data.items() if r["split"] == split]
            caps = (96, 480) if split == "development" else (96, 160, 256, 384, 480)
            for cap in caps:
                items = []
                for i in ids:
                    job = digest([i, data[i]["question"], cap])
                    ensure(job in unique, f"missing {name} {split} cap {cap} for {i}")
                    items.append(unique[job])
                inputs = sum(x["inputTokens"] for x in items)
                generated = sum(x["tokens"] for x in items)
                truncated = sum(x["finish"] == "length" for x in items)
                parsed = sum(x["answer"] is not None for x in items)
                correct = sum(x["answer"] == data[i]["answer"] for i, x in zip(ids, items))
                lat = sorted(x["ms"] for x in items)
                p95 = lat[math.ceil(0.95 * len(lat)) - 1]
                n = len(ids)
                rows.append(dict(model=DS, dataset=name, split=split, cap=cap, n=n, correct=correct,
                                 truncated=truncated, parsed=parsed, unparsed=n - parsed,
                                 truncation_rate=truncated / n, inputs=inputs, generated=generated,
                                 sum_ms=sum(lat), median_ms=st.median(lat), p95_ms=p95))
    path = HERE / "results" / "comparison" / "deepseek_by_cap.csv"
    write_csv(path, rows)
    print("Wrote", path.relative_to(ROOT), f"({len(rows)} rows)")
    return rows


def paired_delta(pred_rows, budget, policy, reference, n):
    def by_id(p):
        rows = [r for r in pred_rows if r["budget"] == budget and r["policy"] == p]
        ensure(len(rows) == n, f"{p}: wrong row count")
        return {r["id"]: r for r in rows}
    a, b = by_id(policy), by_id(reference)
    ensure(set(a) == set(b), "policy question sets differ")
    batch = defaultdict(int)
    for i in a:
        batch[a[i]["batch"]] += int(a[i]["correct"]) - int(b[i]["correct"])
    sizes = {a[i]["batch"]: 0 for i in a}
    for i in a:
        sizes[a[i]["batch"]] += 1
    pairs = [(batch[k], sizes[k]) for k in sorted(sizes, key=int)]
    rng = random.Random(42)
    samples = []
    for _ in range(2000):
        draw = rng.choices(pairs, k=len(pairs))
        samples.append(100 * sum(x for x, _ in draw) / sum(k for _, k in draw))
    samples.sort()
    delta = 100 * sum(batch.values()) / n
    return delta, samples[50], samples[1950]


def m2_plus_rows(model_preds):
    rows = []
    for name, (n, _) in DATASETS.items():
        pred = model_preds[name]
        for budget in (160, 256, 384):
            delta, lo, hi = paired_delta(pred, str(budget), "m2_plus", "m2", n)
            def pick(policy):
                return [r for r in pred if r["budget"] == str(budget) and r["policy"] == policy]
            m2, plus = pick("m2"), pick("m2_plus")
            def total(rows, field):
                return sum(int(r[field]) for r in rows)
            retries = [sum(r["retry_cap"] == str(cap) for r in plus) for cap in (160, 256, 384)]
            rows.append(dict(model=DS, dataset=name, budget=budget, n=n,
                             m2_correct=total(m2, "correct"), m2_plus_correct=total(plus, "correct"),
                             delta_pp=delta, lo_pp=lo, hi_pp=hi,
                             delta_inputs=total(plus, "inputs") - total(m2, "inputs"),
                             delta_generated=total(plus, "generated") - total(m2, "generated"),
                             delta_calls=(len(plus) + sum(r["retried"] == "1" for r in plus)) -
                                          (len(m2) + sum(r["retried"] == "1" for r in m2)),
                             short_retries=sum(retries), retries_160=retries[0],
                             retries_256=retries[1], retries_384=retries[2]))
    path = HERE / "results" / "comparison" / "deepseek_m2_plus_vs_m2.csv"
    write_csv(path, rows)
    print("Wrote", path.relative_to(ROOT), f"({len(rows)} rows)")
    return rows


def find_comp(rows, dataset_name, budget, policy, reference):
    for r in rows:
        if (r["dataset"], r["budget"], r["policy"], r["reference"]) == (
                dataset_name, str(budget), policy, reference):
            return r
    raise KeyError((dataset_name, budget, policy, reference))


def main():
    validate_deepseek()
    rows = all_summaries()
    write_combined(rows)
    unique, run = run_stats()
    by_cap = compute_by_cap(unique)
    preds = {name: read(full_dir(DS, name) / "predictions.csv") for name in DATASETS}
    m2p = m2_plus_rows(preds)

    by_key = {(r["model"], r["dataset"], str(r["budget"]), r["policy"]): r for r in rows}
    print("\n=== 256 accuracy (selected policies) ===")
    selected = ("uniform", "random", "truncated", "m1_net", "m2", "m2_plus", "length", "route")
    for name in DATASETS:
        for model in MODELS:
            vals = [100 * float(by_key[model, name, "256", p]["accuracy"]) for p in selected]
            print(name, model, *[f"{v:.2f}" for v in vals])

    print("\n=== gains vs uniform (160 / 256 / 384) ===")
    for name in DATASETS:
        for model in MODELS:
            parts = []
            for p in ("m1_net", "m2", "route"):
                vals = []
                for b in ("160", "256", "384"):
                    uni = 100 * float(by_key[model, name, b, "uniform"]["accuracy"])
                    acc = 100 * float(by_key[model, name, b, p]["accuracy"])
                    vals.append(f"{acc - uni:+.2f}")
                parts.append("/".join(vals))
            print(name, model, " | ".join(parts))

    print("\n=== DeepSeek paired comparisons at 256 ===")
    comp = {name: read(full_dir(DS, name) / "comparisons.csv") for name in DATASETS}
    checks = (("m2", "uniform"), ("route", "uniform"), ("route", "length"),
              ("ridge_first", "ridge_q"), ("ridge_first", "uniform"), ("truncated", "uniform"))
    for name in DATASETS:
        for p, ref in checks:
            r = find_comp(comp[name], name, 256, p, ref)
            print(name, p, "-", ref, f"{float(r['delta_pp']):+.2f}",
                  f"[{float(r['lo_pp']):.2f}, {float(r['hi_pp']):.2f}]")
    for r in m2p:
        if r["budget"] == 256:
            print(r["dataset"], "m2_plus - m2", f"{r['delta_pp']:+.2f}",
                  f"[{r['lo_pp']:.2f}, {r['hi_pp']:.2f}]",
                  "d_inputs", r["delta_inputs"], "d_gen", r["delta_generated"], "d_calls", r["delta_calls"])

    print("\n=== DeepSeek 256 efficiency ===")
    for name in DATASETS:
        for p in ("uniform", "length", "route", "m2", "m2_plus"):
            r = by_key[DS, name, "256", p]
            print(name, p, r["correct"], r["inputs"], r["generated"], r["calls"])

    print("\n=== truncation, test set ===")
    for r in by_cap:
        if r["split"] == "test":
            print(r["dataset"], r["cap"], f"{r['truncated']}/{r['n']}",
                  f"{100 * r['truncation_rate']:.1f}%")

    print("\n=== new DeepSeek vs historical reference at 256 ===")
    for name in DATASETS:
        for p in selected:
            a = 100 * float(by_key[DS, name, "256", p]["accuracy"])
            b = 100 * float(by_key[DS_REF, name, "256", p]["accuracy"])
            print(name, p, f"new={a:.2f} ref={b:.2f} diff={a - b:+.2f}")


if __name__ == "__main__":
    main()
