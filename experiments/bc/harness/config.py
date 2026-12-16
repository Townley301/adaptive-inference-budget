"""Resolved run configuration (written to config.json for reproducibility)."""
from __future__ import annotations

import json
import os
import time
from copy import deepcopy
from pathlib import Path

DEFAULTS = {
    "task": None,
    "mode": "live",
    "model": {
        "id": "deepseek-flash",
        "base_url": "https://api.deepseek.com/v1",
        "api_key_env": "DEEPSEEK_API_KEY",
    },
    "sampling": {"temperature": 0.7, "top_p": 1.0, "extra_body": {"thinking":{"type":"disabled"}}},
    "limits": {
        "first_max_tokens": 96,
        "max_concurrency": 3,
        "max_retries": 2,
        "request_timeout_s": 120,
        "hard_request_cap": 0,
    },
    "batching": {"seed": 4, "batch_size": 20},
    "pricing": None,
    "grid": {"budgets": [], "retry_caps": []},
    "notes": {},
}

SYSTEMS = {
    "math": ("Solve the math problem. Show your working briefly. On a new line write "
             "FINAL: followed by only the integer answer."),
    "arc": ("Solve the science question. Explain briefly. On a new line write FINAL: "
            "followed by only the option letter."),
}


def cfg_path(run_dir: str | Path) -> Path:
    return Path(run_dir) / "config.json"


def load(run_dir: str | Path) -> dict:
    path = cfg_path(run_dir)
    if not path.exists():
        raise SystemExit(f"no config.json in {run_dir}; run preflight first")
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save(cfg: dict, run_dir: str | Path) -> Path:
    path = cfg_path(run_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, ensure_ascii=False, indent=2, sort_keys=True)
    return path


def base(task: str, run_dir: Path, data_dir: Path) -> dict:
    cfg = deepcopy(DEFAULTS)
    cfg["task"] = task
    cfg["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    cfg["paths"] = {"data": str(data_dir), "run_dir": str(run_dir)}
    cfg["systems"] = SYSTEMS
    return cfg


def env_info() -> dict:
    """What is visible in the environment, without ever echoing a secret."""
    names = [k for k in os.environ if k.upper().endswith(("_API_KEY", "_KEY", "_TOKEN"))]
    return {"secret_env_vars_present": sorted(names)}


COST_TIERS = [(0.10, 0.40), (0.28, 0.42), (0.50, 1.20)]


def cost_line(input_tokens: int, output_tokens: int) -> list[str]:
    """Cost at a few price points, so the operator can map their own tariff."""
    out = []
    for p_in, p_out in COST_TIERS:
        usd = input_tokens / 1e6 * p_in + output_tokens / 1e6 * p_out
        out.append(f"  ${p_in:.2f}/M in, ${p_out:.2f}/M out -> ~${usd:.2f}")
    return out
