"""Deliverables: predictions.csv, summary.csv, budget checks, verification, figures."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

POLICY_ORDER = ["uniform", "random", "truncated", "m1_rescue", "m1_net"]
POLICY_LABEL = {"uniform": "Uniform (one answer, cap B)", "random": "Random",
                "truncated": "Truncation First", "m1_rescue": "M1 Rescue",
                "m1_net": "M1 Net"}
COLORS = {"uniform": "#4C4C4C", "random": "#8A8A8A", "truncated": "#1f77b4",
          "m1_rescue": "#d62728", "m1_net": "#2ca02c"}


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def predictions_rows(results: list[dict], split_name: str = "eval") -> list[dict]:
    out = []
    for res in results:
        for b in res["batches"]:
            for qid, d in b["decisions"].items():
                out.append({
                    "dataset": res["dataset"], "split": split_name,
                    "batch": b["batch_index"], "policy": res["policy"],
                    "B": res["B"], "R": res["R"], "qid": qid,
                    "gold": d.get("gold", ""),
                    "first_status": d.get("first_status", ""),
                    "retried": int(bool(d.get("retried"))),
                    "first_correct": "" if d.get("first_correct") is None else int(bool(d["first_correct"])),
                    "final_correct": "" if d.get("final_correct") is None else int(bool(d["final_correct"])),
                    "first_answer": d.get("first_answer", ""),
                    "final_answer": d.get("final_answer", ""),
                    "in_tokens": d.get("in_tokens", 0),
                    "first_out": d.get("first_out", 0),
                    "retry_out": d.get("retry_out", 0),
                })
    return out


def summary_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        acc = r["accuracy"]
        trunc = r.get("first_truncation_rate")
        first_acc = r.get("first_answer_accuracy")
        rows.append({
            "dataset": r["dataset"], "B": r["B"], "R": r["R"], "policy": r["policy"],
            "n": r["n"], "missing": r["missing"], "accuracy": "" if acc is None else f"{acc:.6f}",
            "first_answer_accuracy": "" if first_acc is None else f"{first_acc:.6f}",
            "first_truncation_rate": "" if trunc is None else f"{trunc:.4f}",
            "input_tokens": r["input_tokens"], "generated_tokens": r["generated_tokens"],
            "unused_budget": r.get("unused_budget", 0),
            "retry_rate": "" if r["retry_rate"] is None else f"{r['retry_rate']:.4f}",
            "retries": r["n_retries"], "rescued": r["rescued"], "spoiled": r["spoiled"],
            "correct_per_1k_gen_tokens": (f"{r['correct'] / r['generated_tokens'] * 1000:.3f}"
                                          if r["generated_tokens"] else ""),
            "over_budget": int(bool(r["over_budget"])),
        })
    return rows


def budget_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        for b in r["batches"]:
            rows.append({
                "dataset": r["dataset"], "B": r["B"], "R": r["R"], "policy": r["policy"],
                "batch": b["batch_index"], "n": b["n"], "cap": b["cap"],
                "first_spend": b["first_spend"], "retry_spend": b["retry_spend"],
                "spent": b["spent"], "remaining": b["cap"] - b["spent"],
                "retries": b["n_retries"], "over_budget": int(b["spent"] > b["cap"]),
                "excluded": int(bool(b.get("excluded"))),
            })
    return rows


def m1_rows(m1s: dict) -> list[dict]:
    rows = []
    for R, m1 in m1s.items():
        for c, v in m1["classes"].items():
            rows.append({"R": R, "class": c, "n": v["n"], "rescues": v["rescues"],
                         "spoils": v["spoils"], "rescue": f"{v['rescue']:.4f}",
                         "spoil": f"{v['spoil']:.4f}", "net": f"{v['net']:.4f}",
                         "fallback_used": int(v["fallback_used"])})
    return rows


def paired_rows(results: list[dict]) -> list[dict]:
    from .policies import paired_delta

    by = {(r["dataset"], r["B"], r["R"], r["policy"]): r for r in results}
    rows = []
    for r in results:
        uni = by.get((r["dataset"], r["B"], r["R"], "uniform"))
        trunc = by.get((r["dataset"], r["B"], r["R"], "truncated"))
        if uni is None:
            continue
        d_uni = paired_delta(uni, r)
        d_tr = paired_delta(trunc, r) if trunc is not None else {"delta_pp": None, "ci95_pp": None}
        rows.append({
            "dataset": r["dataset"], "B": r["B"], "R": r["R"], "policy": r["policy"],
            "n_paired": d_uni["n_paired"],
            "delta_vs_uniform_pp": "" if d_uni["delta_pp"] is None else f"{d_uni['delta_pp']:.2f}",
            "ci_low_pp": "" if d_uni["ci95_pp"] is None else f"{d_uni['ci95_pp'][0]:.2f}",
            "ci_high_pp": "" if d_uni["ci95_pp"] is None else f"{d_uni['ci95_pp'][1]:.2f}",
            "delta_vs_truncated_pp": "" if d_tr["delta_pp"] is None else f"{d_tr['delta_pp']:.2f}",
        })
    return rows


def request_summary(run_dir: Path, mode: str | None = None) -> dict:
    counts = Counter()
    tokens_in = tokens_out = 0
    if mode:
        paths = [Path(run_dir) / f"requests_{mode}.jsonl"]
        paths = [p for p in paths if p.exists()]
    else:
        paths = sorted(Path(run_dir).glob("requests_*.jsonl"))
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                counts[rec.get("status", "unknown")] += 1
                if rec.get("status") == "ok":
                    tokens_in += int(rec.get("in_tokens") or 0)
                    tokens_out += int(rec.get("out_tokens") or 0)
    return {"attempts": sum(counts.values()), "by_status": dict(counts),
            "tokens_in": tokens_in, "tokens_out": tokens_out,
            "logs": [p.name for p in paths]}


# ---------------------------------------------------------------- figures ----
def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _overlap_note(ax, results, dataset, fixed="B"):
    """State when three policies coincide, so hidden lines are not read as missing."""
    def series(pol):
        if fixed == "B":
            pts = [(r["B"], r["accuracy"]) for r in results
                   if r["dataset"] == dataset and r["R"] == 480 and r["policy"] == pol]
        else:
            pts = [(r["R"], r["accuracy"]) for r in results
                   if r["dataset"] == dataset and r["B"] == 256 and r["policy"] == pol]
        return sorted(pts)
    if series("truncated") == series("m1_rescue") == series("m1_net") and series("truncated"):
        ax.set_title(ax.get_title(), pad=18)
        ax.text(0.5, 1.012,
                "Truncation First, M1 Rescue and M1 Net coincide (identical ordering)",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=8, color="#333333")


def fig_c_b_curve(results, path: Path, datasets):
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.4 * len(datasets), 4.4), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        for pol in POLICY_ORDER:
            pts = sorted([(r["B"], r["accuracy"]) for r in results
                          if r["dataset"] == ds and r["R"] == 480 and r["policy"] == pol
                          and r["accuracy"] is not None])
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] * 100 for p in pts], marker="o",
                    color=COLORS[pol], label=POLICY_LABEL[pol], linewidth=1.8)
        ax.set_title(f"{ds}: accuracy vs per-question budget B (R=480)")
        ax.set_xlabel("B (generated-token budget per question)")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
        _overlap_note(ax, results, ds)
    _save(fig, path)


def fig_c_r_curve(results, path: Path, datasets):
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.4 * len(datasets), 4.4), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        for pol in POLICY_ORDER:
            pts = sorted([(r["R"], r["accuracy"]) for r in results
                          if r["dataset"] == ds and r["B"] == 256 and r["policy"] == pol
                          and r["accuracy"] is not None])
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] * 100 for p in pts], marker="o",
                    color=COLORS[pol], label=POLICY_LABEL[pol], linewidth=1.8)
        ax.set_title(f"{ds}: accuracy vs retry cap R (B=256)")
        ax.set_xlabel("R (per-question retry cap, tokens)")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
        _overlap_note(ax, results, ds, fixed="R")
    _save(fig, path)


def fig_c_spend(results, path: Path, datasets):
    fig, axes = plt.subplots(1, len(datasets), figsize=(6.4 * len(datasets), 4.4), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        for pol in POLICY_ORDER:
            pts = sorted([(r["B"], r["generated_tokens"]) for r in results
                          if r["dataset"] == ds and r["R"] == 480 and r["policy"] == pol])
            if not pts:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o",
                    color=COLORS[pol], label=POLICY_LABEL[pol], linewidth=1.8)
        ax.set_title(f"{ds}: actual generated tokens vs B (R=480)")
        ax.set_xlabel("B (per-question budget)")
        ax.set_ylabel("Actual generated tokens")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7)
    _save(fig, path)


def fig_c_retro(retro: dict, path: Path, dataset: str):
    Rs = sorted(retro["by_R"])
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for pol in POLICY_ORDER:
        acc = [retro["by_R"][R][pol]["accuracy"] for R in Rs]
        rose = [retro["by_R"][R][pol]["retry_rate"] for R in Rs]
        axes[0].plot(Rs, [None if a is None else a * 100 for a in acc], marker="o",
                     color=COLORS[pol], label=POLICY_LABEL[pol])
        axes[1].plot(Rs, [None if a is None else a * 100 for a in rose], marker="o",
                     color=COLORS[pol], label=POLICY_LABEL[pol])
    axes[0].set_title(f"{dataset}: accuracy under uniform-spend cap")
    axes[0].set_xlabel("R (retry cap)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].set_title(f"{dataset}: retry rate under uniform-spend cap")
    axes[1].set_xlabel("R (retry cap)")
    axes[1].set_ylabel("Share of questions retried (%)")
    for ax in axes:
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    _save(fig, path)


def _trunc_rate(result: dict) -> float:
    return result.get("first_truncation_rate") or 0.0


def fig_b(results, path: Path, dataset: str, B: int = 256):
    pols = [p for p in POLICY_ORDER if any(r["policy"] == p and r["B"] == B for r in results)]
    acc = [next(r["accuracy"] for r in results if r["policy"] == p and r["B"] == B) * 100 for p in pols]
    retry = [next(r["retry_rate"] for r in results if r["policy"] == p and r["B"] == B) * 100
             for p in pols]
    trunc = [next(_trunc_rate(r) for r in results
                  if r["policy"] == p and r["B"] == B) * 100 for p in pols]
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.4))
    for ax, vals, title, ylabel in (
        (axes[0], acc, f"{dataset}: accuracy by policy (B={B})", "Accuracy (%)"),
        (axes[1], retry, f"{dataset}: retry rate (B={B})", "Questions retried (%)"),
        (axes[2], trunc, f"{dataset}: first-answer truncation (B={B})", "Truncated (%)"),
    ):
        ax.bar(range(len(pols)), vals, color=[COLORS[p] for p in pols])
        ax.set_xticks(range(len(pols)))
        ax.set_xticklabels([POLICY_LABEL[p] for p in pols], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25, axis="y")
    # Uniform has no 96-token first answer: truncation is undefined, not zero.
    if "uniform" in pols:
        i = pols.index("uniform")
        axes[2].text(i, 0.2, "n/a", ha="center", va="bottom", fontsize=9, color="#333333")
    _save(fig, path)


def fig_b_bcurve(results, path, dataset):
    pts = {}
    for pol in POLICY_ORDER:
        for B in (160, 256, 384):
            r = next((x for x in results if x["policy"] == pol and x["B"] == B), None)
            if r and r["accuracy"] is not None:
                pts.setdefault(pol, []).append((B, r["accuracy"] * 100))
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for pol, p in pts.items():
        p.sort()
        ax.plot([x[0] for x in p], [x[1] for x in p], marker="o", color=COLORS[pol],
                label=POLICY_LABEL[pol])
    ax.set_title(f"{dataset}: accuracy vs B (R=480)")
    ax.set_xlabel("B")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    _save(fig, path)
