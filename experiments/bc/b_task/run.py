#!/usr/bin/env python
"""Task B -- cross-task generalisation on ARC-Challenge, deepseek-flash.

Usage
-----
  python b_task/prepare_arc.py
  python b_task/run.py preflight
  python b_task/run.py authorize --cap 1400
  python b_task/run.py smoke
  python b_task/run.py fetch
  python b_task/run.py analyze
  python b_task/run.py package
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
from harness.policies import paired_delta  # noqa: E402
from harness.runner import Runner  # noqa: E402

DATA = ROOT / "data"
RUN = ROOT / "runs" / "b_task"
DATASET = "arc_challenge"
PATH = DATA / "arc_challenge.jsonl"


def make_cfg() -> dict:
    cfg = C.base("B", RUN, DATA)
    cfg["model"].update({"id": "deepseek-flash",
                         "base_url": "https://api.deepseek.com/v1",
                         "api_key_env": "DEEPSEEK_API_KEY"})
    cfg["grid"] = {"budgets": [160, 256, 384], "retry_caps": [480], "primary": {"B": 256}}
    cfg["notes"] = {
        "source": "B_task package: ARC-Challenge train+validation, 200 dev / 200 held-out",
        "official_test_used": False,
        "accuracy_is_not_comparable_across_tasks": "different item difficulty; policy effect only",
    }
    return cfg


def stage_plan(cfg: dict) -> list[tuple[str, str, str, int]]:
    plan = [(DATASET, "dev", "first96", 96), (DATASET, "eval", "first96", 96),
            (DATASET, "dev", "retry480", 480), (DATASET, "eval", "retry480", 480)]
    Bs = [b for b in cfg["grid"]["budgets"] if b == 256] + \
         [b for b in cfg["grid"]["budgets"] if b != 256]
    for B in Bs:
        plan.append((DATASET, "eval", f"uniform{B}", B))
    return plan


def build(cfg: dict) -> Runner:
    r = Runner(cfg, RUN)
    r.add_dataset(DATASET, PATH, "development", "heldout_eval", split_name="heldout_eval")
    return r


def preflight(cfg: dict) -> dict:
    if C.cfg_path(RUN).exists():
        saved = C.load(RUN)
        cfg["limits"]["hard_request_cap"] = saved["limits"].get("hard_request_cap", 0)
        cfg["mode"] = saved.get("mode", cfg["mode"])
    runner = build(cfg)
    rows = []
    total = max_out = 0
    est_in = est_out = 0.0
    for dataset, split, stage, cap in stage_plan(cfg):
        items = runner.stage_items(dataset, split, stage, cap)
        n = len(items)
        total += n
        max_out += n * cap
        ei = sum(len(i.system) + len(i.user) for i in items) / 3.5
        eo = n * cap * 0.55
        est_in += ei
        est_out += eo
        rows.append({"stage": stage, "split": split, "max_tokens": cap, "n": n,
                     "max_out_tokens": n * cap, "est_in_tokens": round(ei)})
    pricing = cfg.get("pricing")
    cost = (est_in / 1e6 * pricing["input_per_mtok"] + est_out / 1e6 * pricing["output_per_mtok"]
            if pricing else None)
    d = runner.datasets[DATASET]
    obj = {
        "task": "B", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": cfg["model"], "sampling": cfg["sampling"],
        "authorized_cap": cfg["limits"]["hard_request_cap"],
        "dataset": {"name": DATASET, "dev": len(d["dev"]), "heldout_eval": len(d["eval"]),
                    "batches": len(d["batches"])},
        "total_logical_requests": total, "max_generated_tokens": max_out,
        "est_input_tokens": round(est_in), "est_output_tokens": round(est_out),
        "pricing": pricing, "est_cost": cost, "stages": rows,
        "key_env_present": C.env_info(),
    }
    with open(RUN / "preflight.json", "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
    C.save(cfg, RUN)

    print("=== Task B preflight (offline; no requests sent) ===")
    print(f"model          : {cfg['model']['id']}  @ {cfg['model']['base_url']}")
    print(f"key env var    : {cfg['model']['api_key_env']}")
    print(f"dataset        : {DATASET} dev={len(d['dev'])} heldout_eval={len(d['eval'])} "
          f"batches={len(d['batches'])}")
    print(f"logical requests: {total}")
    print(f"max generated   : {max_out:,} tokens")
    print(f"est. generated  : {round(est_out):,} tokens")
    print(f"est. input      : {round(est_in):,} tokens")
    print(f"price           : {pricing if pricing else 'unknown -> mark as unknown'}")
    if cost is not None:
        print(f"est. cost       : {cost:.2f} {pricing.get('currency', 'USD')}")
    else:
        print("est. cost       : unknown tariff; at hypothetical prices:")
        for line in C.cost_line(round(est_in), round(est_out)):
            print(line)
    print(f"hard cap now    : {cfg['limits']['hard_request_cap'] or 'NOT SET'}")
    print(f"\n{'stage':12s} {'split':12s} {'n':>4s} {'cap':>4s} {'max_out':>8s}")
    for r in rows:
        print(f"{r['stage']:12s} {r['split']:12s} {r['n']:4d} {r['max_tokens']:4d} "
              f"{r['max_out_tokens']:8d}")
    print("\nNext: python b_task/run.py authorize --cap <requests>")
    return obj


def smoke(cfg: dict) -> None:
    runner = build(cfg)
    if not cfg["limits"]["hard_request_cap"]:
        raise SystemExit("refusing to send requests without an authorized cap")
    items = runner.stage_items(DATASET, "dev", "first96", 96)[:5]
    print("=== smoke: first 5 development questions (counted in the cap) ===")
    print(runner.client.ensure(items))
    for q in runner.datasets[DATASET]["dev"][:5]:
        rec = runner._get(DATASET, "dev", q, "first96", 96)
        if rec is None:
            print(f"  {q['id']}: NO RECORD")
            continue
        print(f"  {q['id']}: finish={rec['finish']} in={rec['in']} out={rec['out']} "
              f"parsed={rec['answer']} gold={q['answer']} ok={rec['correct']}")
        print("   content:", (rec["content"] or "").replace("\n", "\\n")[:220])


def status(cfg: dict) -> None:
    runner = build(cfg)
    total = done = 0
    print(f"mode={cfg['mode']} model={cfg['model']['id']} cap={cfg['limits']['hard_request_cap']}")
    for dataset, split, stage, cap in stage_plan(cfg):
        items = runner.stage_items(dataset, split, stage, cap)
        hit = sum(1 for it in items if runner.client.cache.get(it.key) is not None)
        total += len(items)
        done += hit
        print(f"{stage:12s} {split:12s} {hit:4d}/{len(items):4d}")
    req = report.request_summary(RUN, cfg["mode"])
    print(f"cached {done}/{total} responses; attempts {req['attempts']} "
          f"(cap {cfg['limits']['hard_request_cap'] or 'none'}); by status {req['by_status']}")


def fetch(cfg: dict) -> None:
    if not cfg["limits"]["hard_request_cap"]:
        raise SystemExit("no authorized cap; run: python b_task/run.py authorize --cap N")
    runner = build(cfg)
    for dataset, split, stage, cap in stage_plan(cfg):
        if runner.client.budget.used >= cfg["limits"]["hard_request_cap"]:
            print(f"[stop] hard cap reached before {stage}/{split}; progress saved")
            raise SystemExit(3)
        stats = runner.run_stage(dataset, split, stage, cap)
        if stats["failed"]:
            print(f"[warn] {stats['failed']} failed attempts in {stage}/{split}; rerun to resume")


def analyze(cfg: dict) -> None:
    runner = build(cfg)
    grid = sorted({(B, R) for B in cfg["grid"]["budgets"] for R in cfg["grid"]["retry_caps"]})
    results, m1s = runner.replay_grid(DATASET, grid)

    expected = {str(q["id"]) for q in runner.datasets[DATASET]["eval"]}
    problems = []
    for res in results:
        seen = set()
        for b in res["batches"]:
            seen |= set(b["decisions"])
            if b["n_retries"] > b["n"]:
                problems.append(f"{res['policy']} B={res['B']}: retries > n")
            if b["spent"] > b["cap"]:
                problems.append(f"{res['policy']} B={res['B']} batch {b['batch_index']}: overspend")
        if seen != expected:
            problems.append(f"{res['policy']} B={res['B']}: qid set mismatch")

    (RUN / "figures").mkdir(exist_ok=True)
    preds = report.predictions_rows(results, split_name="heldout_eval")
    report.write_csv(RUN / "predictions.csv", preds, list(preds[0].keys()))
    summary = report.summary_rows(results)
    report.write_csv(RUN / "summary.csv", summary, list(summary[0].keys()))
    budget = report.budget_rows(results)
    report.write_csv(RUN / "budget_check.csv", budget, list(budget[0].keys()))
    m1r = report.m1_rows(m1s)
    for r in m1r:
        r["dataset"] = DATASET
    report.write_csv(RUN / "m1_dev.csv", m1r, list(m1r[0].keys()))
    paired = report.paired_rows(results)
    report.write_csv(RUN / "paired.csv", paired, list(paired[0].keys()))

    report.fig_b(results, RUN / "figures" / "B_accuracy_retry_truncation.png", DATASET, 256)
    report.fig_b_bcurve(results, RUN / "figures" / "B_accuracy_vs_B.png", DATASET)

    meta = json.loads((DATA / "arc_meta.json").read_text(encoding="utf-8"))
    batches = [[str(q["id"]) for q in b] for b in runner.datasets[DATASET]["batches"]]
    with open(RUN / "batches.json", "w", encoding="utf-8") as fh:
        json.dump({"n_batches": len(batches), "sizes": [len(b) for b in batches],
                   "ids": batches}, fh, ensure_ascii=False, indent=1)
    req = report.request_summary(RUN, cfg["mode"])
    manifest = {"task": "B", "model": cfg["model"], "sampling": cfg["sampling"],
                "mode": cfg["mode"],
                "resolved_models": runner.client.cache.models(),
                "authorized_cap": cfg["limits"]["hard_request_cap"], "requests": req,
                "grid": cfg["grid"], "arc": meta, "notes": cfg["notes"]}
    with open(RUN / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    with open(RUN / "verification.md", "w", encoding="utf-8") as fh:
        fh.write("# Verification\n\n")
        fh.write(f"- question set consistent across policies: {'YES' if not problems else 'NO'}\n")
        fh.write(f"- problems: {problems or 'none'}\n")
        fh.write("- selection order uses dev-estimated class scores only; test retry "
                 "outcomes never enter ordering\n")
        fh.write("- each question is retried at most once per replay\n")
        fh.write(f"- label-mapping examples: {meta['label_mapping_examples'][:5]}\n")
        fh.write(f"- ARC version: {meta['version_sha']}\n")
        fh.write(f"- cleaning: {meta['cleaning']}\n")
        fh.write(f"- attempts: {req['attempts']}, by status {req['by_status']}\n")
        fh.write(f"- tokens in/out: {req['tokens_in']}/{req['tokens_out']}\n")
        missing = sum(r["missing"] for r in results if r["policy"] == "uniform")
        fh.write(f"- missing eval records: {missing}\n")

    write_texts(cfg, results)
    package(cfg)


def write_texts(cfg: dict, results: list[dict]) -> None:
    mode = "" if cfg["mode"] == "live" else "[MOCK RUN - NOT A RESULT]\n\n"

    def get(B, pol):
        return next((r for r in results if r["B"] == B and r["policy"] == pol), None)

    uni = get(256, "uniform")
    tr = get(256, "truncated")
    m1r = get(256, "m1_rescue")
    m1n = get(256, "m1_net")
    d = paired_delta(uni, tr) if uni and tr else None
    zh = [mode + "# Task B - conclusions (Chinese, 3 points)\n"]
    if d:
        zh.append(f"1. ARC-Challenge B=256：截断优先 {tr['accuracy']:.1%} vs Uniform "
                  f"{uni['accuracy']:.1%}，配对差 {d['delta_pp']:+.1f} pp"
                  f"（95% CI {d['ci95_pp'][0]:+.1f}~{d['ci95_pp'][1]:+.1f}，n={tr['n']}）。")
    if tr and m1r and m1n:
        zh.append(f"2. 同为 B=256：M1 Rescue {m1r['accuracy']:.1%}、M1 Net "
                  f"{m1n['accuracy']:.1%}，与截断优先差 "
                  f"{(m1r['accuracy'] - tr['accuracy']) * 100:+.1f}、"
                  f"{(m1n['accuracy'] - tr['accuracy']) * 100:+.1f} pp。")
    if tr:
        zh.append(f"3. 首答（上限 96 token）准确率 {tr['first_answer_accuracy']:.1%}、"
                  f"截断率 {tr['first_truncation_rate']:.1%}；重试后 {tr['accuracy']:.1%}，"
                  f"救回 {tr['rescued']}、改错 {tr['spoiled']}。短答是否够用应按数据看，"
                  "跨任务准确率不可直接归因于策略。")
    with open(RUN / "conclusions_zh.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(zh) + "\n")

    en = [mode + "# Results (English, ~120 words)\n"]
    if d:
        en.append(
            f"On ARC-Challenge (200 held-out items, B=256, R=480), truncation-first scored "
            f"{tr['accuracy']:.1%} against {uni['accuracy']:.1%} for uniform "
            f"({d['delta_pp']:+.1f} pp paired, 95% CI {d['ci95_pp'][0]:+.1f} to "
            f"{d['ci95_pp'][1]:+.1f}). M1 Rescue and M1 Net were "
            f"{m1r['accuracy']:.1%} and {m1n['accuracy']:.1%}. Short 96-token first answers "
            f"were truncated on {tr['first_truncation_rate']:.1%} of items and correct on "
            f"{tr['first_answer_accuracy']:.1%}; retries rescued {tr['rescued']} and spoiled "
            f"{tr['spoiled']}. Because item difficulty differs across tasks, the ARC accuracy "
            "level should not be compared with GSM8K or read as a policy effect; only the "
            "within-task policy contrast is interpreted.")
    with open(RUN / "results_en.md", "w", encoding="utf-8") as fh:
        fh.write("".join(en) + "\n")


def package(cfg: dict) -> None:
    out = ROOT / "results_B.zip"
    include = ["config.json", "preflight.json", "predictions.csv", "summary.csv",
               "budget_check.csv", "m1_dev.csv", "paired.csv", "batches.json",
               "manifest.json", "verification.md", "conclusions_zh.md", "results_en.md"]
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in include:
            p = RUN / name
            if p.exists():
                z.write(p, f"B_task/{name}")
        for fig in sorted((RUN / "figures").glob("*.png")):
            z.write(fig, f"B_task/figures/{fig.name}")
        for code in [ROOT / "harness", ROOT / "b_task"]:
            for p in code.rglob("*.py"):
                z.write(p, f"B_task/code/{p.relative_to(ROOT).as_posix()}")
        for name in ["README.md", "requirements.txt"]:
            p = ROOT / name
            if p.exists():
                z.write(p, f"B_task/{name}")
        if (DATA / "arc_meta.json").exists():
            z.write(DATA / "arc_meta.json", "B_task/arc_meta.json")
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

    if not PATH.exists():
        raise SystemExit("data/arc_challenge.jsonl missing; run b_task/prepare_arc.py first")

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
              f"@ {cfg['model']['base_url']}")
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
