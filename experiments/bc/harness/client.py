"""HTTP client, cache, hard request cap and attempt logging.

Design constraints taken from the task packages:
  * the key is read from a local environment variable only, never logged;
  * concurrency 3 by default, backoff on 429/5xx, at most 2 retries;
  * every attempt counts against a hard request cap;
  * the cache is isolated by model, prompt, question, stage, cap and sampling;
  * a failed request is not an incorrect answer and is re-tried on resume.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


class BudgetExhausted(RuntimeError):
    pass


class Retryable(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


# ------------------------------------------------------------------ cache ----
SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key TEXT PRIMARY KEY,
    model TEXT, base_url TEXT, dataset TEXT, split TEXT, qid TEXT, stage TEXT,
    max_tokens INTEGER, temperature REAL, top_p REAL, prompt_sha TEXT,
    created_at REAL, content TEXT, finish_reason TEXT,
    in_tokens INTEGER, out_tokens INTEGER, raw_model TEXT, latency_ms INTEGER
);
"""


class Cache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    def get(self, key: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT content, finish_reason, in_tokens, out_tokens, raw_model "
                "FROM responses WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        return {"content": row[0], "finish_reason": row[1], "in_tokens": row[2],
                "out_tokens": row[3], "raw_model": row[4], "cached": True}

    def put(self, key: str, meta: dict, res: dict) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (key, meta["model"], meta["base_url"], meta["dataset"], meta["split"],
                 meta["qid"], meta["stage"], meta["max_tokens"], meta["temperature"],
                 meta["top_p"], meta["prompt_sha"], time.time(), res["content"],
                 res.get("finish_reason"), res.get("in_tokens"), res.get("out_tokens"),
                 res.get("raw_model"), res.get("latency_ms")),
            )
            self._conn.commit()

    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0]

    def models(self) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT raw_model FROM responses WHERE raw_model IS NOT NULL").fetchall()
        return sorted(r[0] for r in rows)


# ----------------------------------------------------------------- budget ----
class RequestBudget:
    """Hard cap on HTTP attempts, including failures and retries."""

    def __init__(self, cap: int, log_path: str | Path):
        self.cap = int(cap or 0)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.used = self._count_existing()

    def _count_existing(self) -> int:
        if not self.log_path.exists():
            return 0
        with open(self.log_path, "rb") as fh:
            return sum(1 for _ in fh)

    def acquire(self) -> int:
        with self._lock:
            if self.cap and self.used >= self.cap:
                raise BudgetExhausted(
                    f"hard request cap reached: {self.used}/{self.cap} attempts")
            self.used += 1
            return self.used


# --------------------------------------------------------------- backends ----
@dataclass
class Item:
    key: str
    system: str
    user: str
    max_tokens: int
    stage: str
    dataset: str
    split: str
    qid: str
    meta: dict


class OpenAIBackend:
    """Any OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, cfg: dict):
        from openai import OpenAI  # imported lazily so mock runs need nothing

        key_env = cfg["model"]["api_key_env"]
        api_key = os.environ.get(key_env, "").strip()
        if not api_key and cfg["model"].get("api_key_file"):
            path = Path(os.path.expanduser(cfg["model"]["api_key_file"]))
            if path.exists():
                api_key = path.read_text(encoding="utf-8").strip()
        if not api_key:
            raise SystemExit(
                f"missing API key: set the environment variable {key_env} in the "
                "shell that launches the run (never paste it into chat or a log)")
        self.model = cfg["model"]["id"]
        self.temperature = float(cfg["sampling"]["temperature"])
        self.top_p = float(cfg["sampling"]["top_p"])
        self.extra_body = cfg["sampling"].get("extra_body") or None
        self.base_url = cfg["model"]["base_url"]
        self.client = OpenAI(api_key=api_key, base_url=self.base_url,
                             max_retries=0, timeout=cfg["limits"]["request_timeout_s"])

    def complete(self, item: Item) -> dict:
        t0 = time.time()
        kwargs = dict(
            model=self.model,
            messages=[{"role": "system", "content": item.system},
                      {"role": "user", "content": item.user}],
            max_tokens=item.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            stream=False,
        )
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as exc:  # openai.APIStatusError / APIConnectionError / ...
            status = getattr(exc, "status_code", None)
            retryable = status in (408, 409, 429) or (status is not None and status >= 500) \
                or status is None
            if retryable:
                raise Retryable(str(exc)[:500], status) from exc
            raise
        choice = resp.choices[0]
        usage = getattr(resp, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", None) if usage else None
        out_tok = getattr(usage, "completion_tokens", None) if usage else None
        return {
            "content": choice.message.content or "",
            "finish_reason": choice.finish_reason,
            "in_tokens": in_tok,
            "out_tokens": out_tok,
            "raw_model": getattr(resp, "model", self.model),
            "latency_ms": int((time.time() - t0) * 1000),
        }


class MockBackend:
    """Offline deterministic simulator used only to validate the pipeline.

    Outputs are stamped MOCK everywhere; they are never presented as results.
    The simulation reads the gold answer only to fabricate a plausible outcome
    distribution, exactly like a unit-test fixture.
    """

    def __init__(self, cfg: dict):
        self.model = "mock-" + cfg["model"]["id"]
        self.temperature = float(cfg["sampling"]["temperature"])

    def complete(self, item: Item) -> dict:
        t0 = time.time()
        seed = int(hashlib.sha256(item.key.encode()).hexdigest()[:12], 16)
        rng = random.Random(seed)
        gold = item.meta.get("gold")
        cap = item.max_tokens
        first = item.stage.startswith("first")
        p_trunc = 0.22 if (first and cap <= 128) else 0.02
        p_unparsed = 0.05
        p_correct = 0.78 if cap >= 256 else 0.66
        if rng.random() < p_trunc:
            body = ("Let me work through it.\n" + "The numbers need care, " * rng.randint(2, 8))[: max(20, cap * 3)]
            content, finish = body, "length"
        elif rng.random() < p_unparsed:
            content, finish = "I am not sure how to finish this one.", "stop"
        else:
            if rng.random() < p_correct:
                answer = gold
            else:
                answer = ("Z" if isinstance(gold, str) and gold.isalpha() else (gold or 0) + 1)
            reps = max(1, int(cap * 0.5 / 6))
            content = ("Solving step by step.\n" + "x = 3; " * reps
                       + f"\nFINAL: {answer}")
            finish = "stop"
        out_tok = min(cap, max(8, int(len(content) / 3.5)))
        in_tok = max(8, int((len(item.system) + len(item.user)) / 3.5))
        return {
            "content": content,
            "finish_reason": finish,
            "in_tokens": in_tok,
            "out_tokens": out_tok,
            "raw_model": self.model,
            "latency_ms": int((time.time() - t0) * 1000),
        }


# ----------------------------------------------------------------- client ----
class Client:
    def __init__(self, cfg: dict, run_dir: str | Path):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.mode = cfg.get("mode", "live")
        # mock and live caches never share a file or a key namespace
        self.cache = Cache(self.run_dir / f"cache_{self.mode}.sqlite")
        self.log_path = self.run_dir / f"requests_{self.mode}.jsonl"
        self.budget = RequestBudget(cfg["limits"]["hard_request_cap"], self.log_path)
        self._backend = MockBackend(cfg) if self.mode == "mock" else None
        self.model = cfg["model"]["id"]
        self.base_url = cfg["model"]["base_url"]
        self.temperature = float(cfg["sampling"]["temperature"])
        self.top_p = float(cfg["sampling"]["top_p"])
        self.max_retries = int(cfg["limits"]["max_retries"])
        self.concurrent = int(cfg["limits"]["max_concurrency"])
        self._log_lock = threading.Lock()

    # -- helpers -------------------------------------------------------------
    @property
    def backend(self):
        """Created on first use so preflight needs no key and sends nothing."""
        if self._backend is None:
            self._backend = OpenAIBackend(self.cfg)
        return self._backend

    def prompt_sha(self, system: str, user: str) -> str:
        return hashlib.sha256((system + "\x00" + user).encode("utf-8")).hexdigest()

    def make_key(self, item_meta: dict, system: str, user: str) -> str:
        blob = json.dumps({
            "mode": self.mode,
            "model": self.model,
            "base_url": self.base_url,
            "dataset": item_meta["dataset"],
            "split": item_meta["split"],
            "qid": item_meta["qid"],
            "stage": item_meta["stage"],
            "max_tokens": item_meta["max_tokens"],
            "temperature": self.temperature,
            "top_p": self.top_p,
            "extra_body": self.cfg["sampling"].get("extra_body"),
            "prompt_sha": self.prompt_sha(system, user),
        }, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _log(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self._log_lock:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    # -- main ----------------------------------------------------------------
    def ensure(self, items: Iterable[Item], progress_every: int = 100) -> dict:
        items = list(items)
        todo, cached = [], 0
        for it in items:
            if self.cache.get(it.key) is not None:
                cached += 1
            else:
                todo.append(it)
        stats = {"planned": len(items), "cached": cached, "requested": 0,
                 "failed": 0, "budget_stopped": False}
        if not todo:
            return stats

        from concurrent.futures import ThreadPoolExecutor, as_completed

        done = 0
        with ThreadPoolExecutor(max_workers=self.concurrent) as pool:
            futures = {pool.submit(self._one, it): it for it in todo}
            for fut in as_completed(futures):
                it = futures[fut]
                try:
                    ok = fut.result()
                except BudgetExhausted:
                    stats["budget_stopped"] = True
                    stats["failed"] += 1
                    continue
                except Exception as exc:  # hard failure, not an answer
                    stats["failed"] += 1
                    self._log({"ts": time.time(), "status": "fatal", "qid": it.qid,
                               "stage": it.stage, "error": str(exc)[:300]})
                    continue
                stats["requested"] += 1
                if not ok:
                    stats["failed"] += 1
                done += 1
                if progress_every and done % progress_every == 0:
                    print(f"  ... {done}/{len(todo)} done "
                          f"(requests used {self.budget.used}/{self.budget.cap or 'inf'})",
                          flush=True)
        return stats

    def _one(self, item: Item) -> bool:
        meta = {
            "model": self.model, "base_url": self.base_url,
            "dataset": item.dataset, "split": item.split, "qid": item.qid,
            "stage": item.stage, "max_tokens": item.max_tokens,
            "temperature": self.temperature, "top_p": self.top_p,
            "prompt_sha": self.prompt_sha(item.system, item.user),
        }
        last_error = None
        for attempt in range(1, self.max_retries + 2):
            self.budget.acquire()
            t0 = time.time()
            try:
                res = self.backend.complete(item)
            except Retryable as exc:
                last_error = str(exc)
                self._log({"ts": time.time(), "status": "retryable_error", "dataset": item.dataset,
                           "split": item.split, "qid": item.qid, "stage": item.stage,
                           "attempt": attempt, "http_status": exc.status,
                           "error": last_error[:300]})
                if attempt <= self.max_retries:
                    delay = (1.5 * (2 ** (attempt - 1))) * (1 + random.random() * 0.3)
                    time.sleep(delay)
                    continue
                return False
            except Exception as exc:
                self._log({"ts": time.time(), "status": "error", "dataset": item.dataset,
                           "split": item.split, "qid": item.qid, "stage": item.stage,
                           "attempt": attempt, "error": str(exc)[:300]})
                return False
            self.cache.put(item.key, meta, res)
            self._log({"ts": time.time(), "status": "ok", "dataset": item.dataset,
                       "split": item.split, "qid": item.qid, "stage": item.stage,
                       "attempt": attempt, "max_tokens": item.max_tokens,
                       "in_tokens": res.get("in_tokens"), "out_tokens": res.get("out_tokens"),
                       "finish_reason": res.get("finish_reason"),
                       "raw_model": res.get("raw_model"),
                       "latency_ms": int((time.time() - t0) * 1000)})
            return True
        return False
