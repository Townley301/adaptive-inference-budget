#!/usr/bin/env python
"""Task C -- budget (B) and retry-cap (R) sensitivity, deepseek-flash.

Usage
-----
  python c_budget/run.py preflight
  python c_budget/run.py authorize --cap 9407
  python c_budget/run.py smoke
  python c_budget/run.py fetch
  python c_budget/run.py analyze
  python c_budget/run.py package
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness import config as C  # noqa: E402
from harness import report  # noqa: E402
from harness.policies import POLICIES, paired_delta  # noqa: E402
from harness.runner import Runner  # noqa: E402

DATA = ROOT / "data"
RUN = ROOT / "runs" / "c_budget"
DATASETS = {
    "gsm8k": ROOT.parents[1] / "data" / "gsm8k.jsonl",
    "math500_integer": ROOT.parents[1] / "data" / "math500_integer_pilot.jsonl",
}


def make_cfg() -> dict:
    cfg = C.base("C", RUN, DATA)
    cfg["model"].update({"id": "deepseek-flash",
                         "base_url": "https://api.deepseek.com/v1",
                         "api_key_env": "DEEPSEEK_API_KEY"})
    cfg["grid"] = {"budgets": [128, 160, 192, 256, 320, 384, 512],
                   "retry_caps": [120, 240, 360, 480],
                   "primary": {"B": 256, "R": [240, 480]}}
    cfg["notes"] = {
        "source": "C_budget package: B/R sensitivity on GSM8K + MATH-500 integer subset",
        "calibration_excluded": True,
        "baseline": "package baseline/*.csv (budget_only rows) is reference only, not reused as data",
        "retrospective_cap": "per-batch uniform(B=256) actual generation; not available online",
    }
    return cfg


def stage_plan(cfg: dict) -> list[tuple[str, str, str, int]]:
    budgets = cfg["grid"]["budgets"]
    retry_caps = cfg["grid"]["retry_caps"]
    order_r = [480, 240, 360, 120]
    plan = []
    for ds in DATASETS:
        for split in ("dev", "eval"):
            plan.append((ds, split, "first96", 96))
        for R in order_r:
            if R not in retry_caps:
                continue
            for split in ("dev", "eval"):
                plan.append((ds, split, f"retry{R}", R))
            if R == 240:  # primary point B=256/R=240 right after R=480
                plan.append((ds, "eval", "uniform256", 256))
        unif = [b for b in budgets if b != 256]
        for B in unif:
            plan.append((ds, "eval", f"uniform{B}", B))
    return plan


def build(cfg: dict) -> Runner:
    r = Runner(cfg, RUN)
    for ds, path in DATASETS.items():
        r.add_dataset(ds, path, "development", "test")
    return r


# --------------------------------------------------------------- preflight ---
def preflight(cfg: dict) -> dict:
    if C.cfg_path(RUN).exists():
        existing = C.load(RUN)
        # keep an authorized cap if one was already set
        cfg["limits"]["hard_request_cap"] = existing["limits"].get("hard_request_cap", 0)
        cfg["mode"] = existing.get("mode", cfg["mode"])
    runner = Runner(cfg, RUN)
    for ds, path in DATASETS.items():
        runner.add_dataset(ds, path, "development", "test")

    rows, by_ds = [], {}
    total_req = total_max_out = 0
    est_in = est_out = 0.0
    for dataset, split, stage, cap in stage_plan(cfg):
        items = runner.stage_items(dataset, split, stage, cap)
        n = len(items)
        chars = sum(len(it.system) + len(it.user) for it in items)
        est_in_tok = chars / 3.5
        est_out_tok = n * cap * 0.55
        total_req += n
        total_max_out += n * cap
        est_in += est_in_tok
        est_out += est_out_tok
        rows.append({"dataset": dataset, "split": split, "stage": stage,
                     "max_tokens": cap, "n": n, "max_out_tokens": n * cap,
                     "est_in_tokens": round(est_in_tok), "est_out_tokens": round(est_out_tok)})
        d = by_ds.setdefault(dataset, {"dev": len(runner.datasets[dataset]["dev"]),
                                       "test": len(runner.datasets[dataset]["eval"]),
                                       "batches": len(runner.datasets[dataset]["batches"]),
                                       "requests": 0, "max_out_tokens": 0})
        d["requests"] += n
        d["max_out_tokens"] += n * cap

    pricing = cfg.get("pricing")
    cost = None
    if pricing:
        cost = est_in / 1e6 * pricing["input_per_mtok"] + est_out / 1e6 * pricing["output_per_mtok"]

    report_obj = {
        "task": "C",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": cfg["model"],
        "sampling": cfg["sampling"],
        "authorized_cap": cfg["limits"]["hard_request_cap"],
        "datasets": by_ds,
        "total_logical_requests": total_req,
        "max_generated_tokens": total_max_out,
        "est_input_tokens": round(est_in),
        "est_output_tokens": round(est_out),
        "pricing": pricing,
        "est_cost": cost,
        "stages": rows,
        "key_env_present": C.env_info(),
    }
    with open(RUN / "preflight.json", "w", encoding="utf-8") as fh:
        json.dump(report_obj, fh, ensure_ascii=False, indent=2)
    C.save(cfg, RUN)

    print("=== Task C preflight (offline; no requests sent) ===")
    print(f"model          : {cfg['model']['id']}  @ {cfg['model']['base_url']}")
    print(f"key env var    : {cfg['model']['api_key_env']}  "
          f"(present in this shell: {bool(C.env_info()['secret_env_vars_present'])})")
    print(f"sampling       : temperature={cfg['sampling']['temperature']} "
          f"top_p={cfg['sampling']['top_p']} extra_body={cfg['sampling']['extra_body']}")
    print(f"datasets       : " + ", ".join(f"{k} dev={v['dev']} test={v['test']} "
                                           f"batches={v['batches']}" for k, v in by_ds.items()))
    print(f"logical requests: {total_req}")
    print(f"max generated   : {total_max_out:,} tokens")
    print(f"est. generated  : {round(est_out):,} tokens (planning figure 0.55*cap)")
    print(f"est. input      : {round(est_in):,} tokens (chars/3.5)")
    print(f"price           : {pricing if pricing else 'unknown -> mark as unknown'}")
    if cost is not None:
        print(f"est. cost       : {cost:.2f} {pricing.get('currency', 'USD')}")
    else:
        print("est. cost       : unknown tariff; at hypothetical prices:")
        for line in C.cost_line(round(est_in), round(est_out)):
            print(line)
    print(f"hard cap now    : {cfg['limits']['hard_request_cap'] or 'NOT SET'}")
    print("\nstage table")
    print(f"{'stage':12s} {'dataset':16s} {'split':5s} {'n':>4s} {'cap':>4s} {'max_out':>9s}")
    for r in rows:
        print(f"{r['stage']:12s} {r['dataset']:16s} {r['split']:5s} {r['n']:4d} "
              f"{r['max_tokens']:4d} {r['max_out_tokens']:9d}")
    print("\nNext: python c_budget/run.py authorize --cap <requests> (operator must approve)")
    return report_obj


# ---------------------------------------------------------------- smoke -----
def smoke(cfg: dict) -> None:
    runner = build(cfg)
    if not cfg["limits"]["hard_request_cap"]:
        raise SystemExit("refusing to send requests without an authorized cap; run authorize first")
    for ds in DATASETS:
        print(f"\n=== smoke: {ds} (first 5 development questions, counted in the cap) ===")
        stats = runner.client.ensure(runner.stage_items(ds, "dev", "first96", 96)[:5])
        print(f"stats: {stats}")
        for q in runner.datasets[ds]["dev"][:5]:
            rec = runner._get(ds, "dev", q, "first96", 96)
            if rec is None:
                print(f"  {q['id']}: NO RECORD")
                continue
            print(f"  {q['id']}: finish={rec['finish']} in={rec['in']} out={rec['out']} "
                  f"parsed={rec['answer']} gold={q['answer']} ok={rec['correct']}")
            print("   content:", (rec["content"] or "").replace("\n", "\\n")[:220])


# ---------------------------------------------------------------- fetch -----
def status(cfg: dict) -> None:
    runner = build(cfg)
    total = done = 0
    print(f"mode={cfg['mode']} model={cfg['model']['id']} cap={cfg['limits']['hard_request_cap']}")
    for dataset, split, stage, cap in stage_plan(cfg):
        items = runner.stage_items(dataset, split, stage, cap)
        hit = sum(1 for it in items if runner.client.cache.get(it.key) is not None)
        total += len(items)
        done += hit
        print(f"{stage:12s} {dataset:16s} {split:5s} {hit:4d}/{len(items):4d}")
    req = report.request_summary(RUN, cfg["mode"])
    print(f"cached {done}/{total} responses; attempts {req['attempts']} "
          f"(cap {cfg['limits']['hard_request_cap'] or 'none'}); by status {req['by_status']}")


def fetch(cfg: dict) -> None:
    if not cfg["limits"]["hard_request_cap"]:
        raise SystemExit("no authorized cap; run: python c_budget/run.py authorize --cap N")
    runner = build(cfg)
    for dataset, split, stage, cap in stage_plan(cfg):
        if runner.client.budget.used >= cfg["limits"]["hard_request_cap"]:
            print(f"[stop] hard cap reached before {stage}/{dataset}/{split}; "
                  "progress is saved, rerun after raising the cap")
            raise SystemExit(3)
        stats = runner.run_stage(dataset, split, stage, cap)
        if stats["failed"]:
            print(f"[warn] {stats['failed']} failed attempts in {stage}/{dataset}/{split} "
                  "(not counted as wrong; rerun to resume)")


# -------------------------------------------------------------- analyze -----
def analyze(cfg: dict) -> None:
    runner = build(cfg)
    grid = [(256, R) for R in cfg["grid"]["retry_caps"]]
    grid += [(B, 480) for B in cfg["grid"]["budgets"] if B != 256]
    grid = sorted(set(grid))

    all_results, m1_by_ds, retro_by_ds = [], {}, {}
    verification_lines = []
    for ds in DATASETS:
        results, m1s = runner.replay_grid(ds, grid)
        all_results += results
        m1_by_ds[ds] = m1s
        retro_by_ds[ds] = runner.retrospective(ds, cfg["grid"]["retry_caps"])

        expected = {str(q["id"]) for q in runner.datasets[ds]["eval"]}
        problems = []
        for res in results:
            seen = set()
            for b in res["batches"]:
                seen |= set(b["decisions"])
                if b["n_retries"] > b["n"]:
                    problems.append(f"{res['policy']} B={res['B']} R={res['R']} "
                                    f"batch {b['batch_index']}: retries > n")
                if b["spent"] > b["cap"] and not b.get("excluded"):
                    problems.append(f"{res['policy']} B={res['B']} R={res['R']} "
                                    f"batch {b['batch_index']}: overspend")
            if seen != expected:
                problems.append(f"{res['policy']} B={res['B']} R={res['R']}: qid set mismatch")
        verification_lines.append(
            f"## {ds}\n\n- question set consistent across policies: "
            f"{'YES' if not problems else 'NO'}\n- problems: {problems or 'none'}\n")

    # outputs
    (RUN / "figures").mkdir(exist_ok=True)
    report.write_csv(RUN / "predictions.csv", report.predictions_rows(all_results), list(
        report.predictions_rows(all_results[:1])[0].keys()))
    summary = report.summary_rows(all_results)
    report.write_csv(RUN / "summary.csv", summary, list(summary[0].keys()))
    budget = report.budget_rows(all_results)
    report.write_csv(RUN / "budget_check.csv", budget, list(budget[0].keys()))
    m1rows = []
    for ds, m1s in m1_by_ds.items():
        for r in report.m1_rows(m1s):
            r["dataset"] = ds
            m1rows.append(r)
    report.write_csv(RUN / "m1_dev.csv", m1rows, list(m1rows[0].keys()))
    paired = report.paired_rows(all_results)
    report.write_csv(RUN / "paired.csv", paired, list(paired[0].keys()))

    # R sensitivity: does shortening R change accuracy at fixed B=256?
    rs_rows = []
    for dataset in DATASETS:
        for pol in POLICIES:
            base = next((r for r in all_results if r["dataset"] == dataset
                         and r["B"] == 256 and r["R"] == 480 and r["policy"] == pol), None)
            if base is None:
                continue
            for R in (120, 240, 360):
                other = next((r for r in all_results if r["dataset"] == dataset
                              and r["B"] == 256 and r["R"] == R and r["policy"] == pol), None)
                if other is None:
                    continue
                d = paired_delta(base, other)
                rs_rows.append({
                    "dataset": dataset, "policy": pol, "R_base": 480, "R_compare": R,
                    "accuracy_base": "" if base["accuracy"] is None else f"{base['accuracy']:.6f}",
                    "accuracy_compare": "" if other["accuracy"] is None else f"{other['accuracy']:.6f}",
                    "delta_pp": "" if d["delta_pp"] is None else f"{d['delta_pp']:.2f}",
                    "ci_low_pp": "" if d["ci95_pp"] is None else f"{d['ci95_pp'][0]:.2f}",
                    "ci_high_pp": "" if d["ci95_pp"] is None else f"{d['ci95_pp'][1]:.2f}",
                    "retries_base": base["n_retries"], "retries_compare": other["n_retries"],
                    "spent_base": base["generated_tokens"],
                    "spent_compare": other["generated_tokens"],
                })
    if rs_rows:
        report.write_csv(RUN / "r_sensitivity.csv", rs_rows, list(rs_rows[0].keys()))

    retro_rows = []
    for ds, retro in retro_by_ds.items():
        for R, pols in retro["by_R"].items():
            uni = pols["uniform"]
            for pol, res in pols.items():
                d = paired_delta(uni, res) if pol != "uniform" else {"delta_pp": None}
                retro_rows.append({
                    "dataset": ds, "R": R, "policy": pol, "n": res["n"],
                    "accuracy": "" if res["accuracy"] is None else f"{res['accuracy']:.6f}",
                    "retries": res["n_retries"], "retry_rate": ""
                    if res["retry_rate"] is None else f"{res['retry_rate']:.4f}",
                    "spent": res["generated_tokens"],
                    "unused_budget": sum(retro["caps"]) - res["generated_tokens"],
                    "excluded_batches": len(retro["excluded_batches"]),
                    "coverage": f"{retro['coverage']:.4f}",
                    "delta_vs_uniform_pp": "" if d["delta_pp"] is None else f"{d['delta_pp']:.2f}",
                })
    report.write_csv(RUN / "retrospective.csv", retro_rows, list(retro_rows[0].keys()))

    # figures
    report.fig_c_b_curve(all_results, RUN / "figures" / "C_accuracy_vs_B.png", list(DATASETS))
    report.fig_c_r_curve(all_results, RUN / "figures" / "C_accuracy_vs_R.png", list(DATASETS))
    report.fig_c_spend(all_results, RUN / "figures" / "C_actual_spend_vs_B.png", list(DATASETS))
    for ds, retro in retro_by_ds.items():
        report.fig_c_retro(retro, RUN / "figures" / f"C_retro_cap_{ds}.png", ds)

    # batches + requests + manifest
    batches_meta = {ds: {"n_batches": len(runner.datasets[ds]["batches"]),
                         "sizes": [len(b) for b in runner.datasets[ds]["batches"]],
                         "ids": [[str(q["id"]) for q in b] for b in runner.datasets[ds]["batches"]]}
                    for ds in DATASETS}
    with open(RUN / "batches.json", "w", encoding="utf-8") as fh:
        json.dump(batches_meta, fh, ensure_ascii=False, indent=1)

    req = report.request_summary(RUN, cfg["mode"])
    manifest = {
        "task": "C", "model": cfg["model"], "sampling": cfg["sampling"],
        "mode": cfg["mode"],
        "resolved_models": runner.client.cache.models(),
        "authorized_cap": cfg["limits"]["hard_request_cap"], "requests": req,
        "sha256_config": None, "grid": cfg["grid"],
        "verification": "see verification.md",
        "notes": cfg["notes"],
    }
    with open(RUN / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    with open(RUN / "verification.md", "w", encoding="utf-8") as fh:
        fh.write("# Verification\n\n")
        fh.write("\n".join(verification_lines))
        fh.write("\n## Design invariants\n\n")
        fh.write("- selection order uses dev-estimated class scores only; test retry "
                 "outcomes never enter ordering\n")
        fh.write("- each question is retried at most once per replay\n")
        fh.write("- per-batch spend is actual generation; cap is n*B (or the "
                 "retrospective uniform cap where flagged)\n")
        fh.write("- calibration rows are excluded from every run\n")
        fh.write("\n## Request ledger\n\n")
        fh.write(f"- attempts: {req['attempts']}\n- by status: {req['by_status']}\n")
        fh.write(f"- tokens in/out: {req['tokens_in']}/{req['tokens_out']}\n")
        total_missing = sum(r["missing"] for r in all_results if r["policy"] == "uniform")
        fh.write(f"- missing eval records (sum over grid points): {total_missing}\n")

    write_texts(cfg, all_results, retro_by_ds)
    package(cfg)


def write_texts(cfg: dict, results: list[dict], retro: dict) -> None:
    mode = "" if cfg["mode"] == "live" else "[MOCK RUN - NOT A RESULT]\n\n"

    def get(ds, B, R, pol):
        return next((r for r in results if r["dataset"] == ds and r["B"] == B
                     and r["R"] == R and r["policy"] == pol), None)

    lines = ["# Task C - conclusions (Chinese, 3 points)\n"]

    parts = []
    for ds in DATASETS:
        uni, tr = get(ds, 256, 480, "uniform"), get(ds, 256, 480, "truncated")
        if uni and tr:
            d = paired_delta(uni, tr)
            parts.append(
                f"{ds} 截断优先 {tr['accuracy']:.1%} 对 Uniform {uni['accuracy']:.1%}"
                f"（配对差 {d['delta_pp']:+.1f} pp，95% CI "
                f"{d['ci95_pp'][0]:+.1f}~{d['ci95_pp'][1]:+.1f}，n={tr['n']}）")
    if parts:
        lines.append("1. 主对照点 B=256、R=480：" + "；".join(parts) + "。")

    parts = []
    for ds in DATASETS:
        tr = get(ds, 256, 480, "truncated")
        r240 = get(ds, 256, 240, "truncated")
        if tr and r240:
            d = paired_delta(tr, r240)  # r240 - tr, so the sign matches the sentence
            parts.append(
                f"{ds} R 480→240 时准确率 {tr['accuracy']:.1%}→{r240['accuracy']:.1%}"
                f"（{d['delta_pp']:+.1f} pp，95% CI "
                f"{d['ci95_pp'][0]:+.1f}~{d['ci95_pp'][1]:+.1f}），"
                f"重试 {tr['n_retries']}→{r240['n_retries']} 题")
    if parts:
        lines.append("2. 固定 B=256 缩短 R：" + "；".join(parts) + "。")

    parts = []
    for ds in DATASETS:
        rg = retro.get(ds, {}).get("by_R", {})
        if not rg:
            continue
        cov = retro[ds]["coverage"]
        a480 = rg.get(480, {}).get("truncated", {}).get("accuracy")
        a240 = rg.get(240, {}).get("truncated", {}).get("accuracy")
        if a480 is not None and a240 is not None:
            parts.append(
                f"{ds} 覆盖率 {cov:.1%}，截断优先 R=480 与 R=240 分别为 {a480:.1%}、{a240:.1%}")
    if parts:
        lines.append("3. 以每批 Uniform 实际生成量为回溯上限：" + "；".join(parts)
                     + "。该上限在线上不可知，只报告观察到的差异，不据此推荐参数。")

    with open(RUN / "conclusions_zh.md", "w", encoding="utf-8") as fh:
        fh.write(mode + "\n".join(lines) + "\n")

    en = [mode + "# Results (English, ~120 words)\n"]
    sentences = []
    for ds in DATASETS:
        uni, tr = get(ds, 256, 480, "uniform"), get(ds, 256, 480, "truncated")
        if not (uni and tr):
            continue
        d = paired_delta(uni, tr)
        sentences.append(
            f"On {ds} at B=256 and R=480, truncation-first reached {tr['accuracy']:.1%} versus "
            f"{uni['accuracy']:.1%} for uniform ({d['delta_pp']:+.1f} pp paired, 95% CI "
            f"{d['ci95_pp'][0]:+.1f} to {d['ci95_pp'][1]:+.1f}; n={tr['n']}), "
            f"retrying {tr['n_retries']} questions for {tr['generated_tokens']:,} generated tokens")
    en.append("; ".join(sentences) + ". ")
    diffs = []
    for ds in DATASETS:
        a, b = get(ds, 256, 480, "truncated"), get(ds, 256, 240, "truncated")
        if a and b:
            diffs.append(f"{paired_delta(a, b)['delta_pp']:+.1f} pp on {ds}")
    en.append("Shortening R from 480 to 240 changed truncation-first accuracy by "
              + ", ".join(diffs)
              + ". Reported budgets are actual generated tokens, not nominal caps; the "
              "retrospective uniform-spend replay is an offline counterfactual.")
    with open(RUN / "results_en.md", "w", encoding="utf-8") as fh:
        fh.write("".join(en) + "\n")


def package(cfg: dict) -> None:
    out = ROOT / "results_C.zip"
    include = ["config.json", "preflight.json", "predictions.csv", "summary.csv",
               "budget_check.csv", "m1_dev.csv", "paired.csv", "r_sensitivity.csv",
               "retrospective.csv", "baseline_check.csv", "batches.json", "manifest.json",
               "verification.md", "conclusions_zh.md", "results_en.md"]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in include:
            p = RUN / name
            if p.exists():
                z.write(p, f"C_budget/{name}")
        for fig in sorted((RUN / "figures").glob("*.png")):
            z.write(fig, f"C_budget/figures/{fig.name}")
        for code in [ROOT / "harness", ROOT / "c_budget"]:
            for p in code.rglob("*.py"):
                z.write(p, f"C_budget/code/{p.relative_to(ROOT).as_posix()}")
        readme = ROOT / "README.md"
        if readme.exists():
            z.write(readme, "C_budget/README.md")
        req = ROOT / "requirements.txt"
        if req.exists():
            z.write(req, "C_budget/requirements.txt")
        base = DATA / "baseline"
        for p in base.glob("*.csv"):
            z.write(p, f"C_budget/baseline/{p.name}")
    print(f"[package] wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["preflight", "authorize", "smoke", "status", "fetch", "analyze", "package"])
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--mode", choices=["live", "mock"], default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--key-env", default=None)
    ap.add_argument("--key-file", default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--extra-body", default=None, help="JSON object passed as extra_body")
    ap.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    args = ap.parse_args()

    cfg = make_cfg()
    if C.cfg_path(RUN).exists():
        saved = C.load(RUN)
        cfg["limits"] = saved["limits"]
        cfg["model"] = saved["model"]
        cfg["sampling"] = saved["sampling"]
        cfg["pricing"] = saved.get("pricing")
        cfg["mode"] = saved.get("mode", "live")
    if args.mode:
        cfg["mode"] = args.mode
    if args.model:
        cfg["model"]["id"] = args.model
    if args.base_url:
        cfg["model"]["base_url"] = args.base_url
    if args.key_env:
        cfg["model"]["api_key_env"] = args.key_env
    if args.key_file:
        cfg["model"]["api_key_file"] = args.key_file
    if args.temperature is not None:
        cfg["sampling"]["temperature"] = args.temperature
    if args.top_p is not None:
        cfg["sampling"]["top_p"] = args.top_p
    if args.extra_body:
        cfg["sampling"]["extra_body"] = json.loads(args.extra_body)
    if args.price_in is not None and args.price_out is not None:
        cfg["pricing"] = {"input_per_mtok": args.price_in,
                          "output_per_mtok": args.price_out, "currency": "USD"}

    if args.command == "preflight":
        preflight(cfg)
    elif args.command == "authorize":
        if args.cap <= 0:
            raise SystemExit("--cap must be a positive number of requests")
        cfg["limits"]["hard_request_cap"] = args.cap
        C.save(cfg, RUN)
        print(f"authorized cap = {args.cap} requests; model={cfg['model']['id']} "
              f"@ {cfg['model']['base_url']}; written to {C.cfg_path(RUN)}")
    elif args.command == "smoke":
        smoke(cfg)
    elif args.command == "status":
        status(cfg)
    elif args.command == "fetch":
        fetch(cfg)
    elif args.command == "analyze":
        analyze(cfg)
    elif args.command == "package":
        package(cfg)


if __name__ == "__main__":
    main()
