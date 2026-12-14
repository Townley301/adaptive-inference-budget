#!/usr/bin/env python3
"""Run a small fixed-budget inference experiment and serve its local demo."""
import argparse
import json
import os
import random
import re
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

HERE = Path(__file__).resolve().parent
DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
KEY_FILE = HERE / ".deepseek-key"
REPLAY_FILE = HERE / "our_work_replay.html"
REPORT_FILE = HERE / "deepseek_run.json"
QUESTIONS = [
    ("Q1", "混合运算", "计算 17 × 6 − 8。", "Calculate 17 × 6 − 8.", 94),
    ("Q2", "带乘方的运算", "计算 48 ÷ 3 + (7 − 2)³。", "Calculate 48 ÷ 3 + (7 − 2)³.", 141),
    ("Q3", "花园步道", "一个 18 米长、12 米宽的花园，四边内侧各有一条 2 米宽的步道。步道总面积是多少平方米？", "An 18 m by 12 m garden has a 2 m wide path just inside all four edges. What is the area of the path in square meters?", 104),
    ("Q4", "平均速度", "火车以 60 公里/小时行驶 45 分钟，再以 80 公里/小时行驶 30 分钟。全程平均速度是多少公里/小时？", "A train travels at 60 km/h for 45 minutes and at 80 km/h for 30 minutes. What is its average speed in km/h?", 68),
    ("Q5", "整除计数", "从 1 到 200 的整数中，有多少个恰好能被 3 和 5 中的一个整除？", "How many integers from 1 to 200 inclusive are divisible by exactly one of 3 and 5?", 80),
    ("Q6", "方程应用题", "3 本笔记本和 2 支笔共 32 美元，2 本笔记本和 3 支笔共 28 美元。5 本笔记本和 4 支笔共多少美元？", "Three notebooks and two pens cost 32 dollars. Two notebooks and three pens cost 28 dollars. What do five notebooks and four pens cost?", 56),
]
DEVELOPMENT = [
    ("D1", "混合运算", "计算 23 × 4 − 7。", "Calculate 23 × 4 − 7.", 85),
    ("D2", "乘方", "计算 63 ÷ 7 + (9 − 6)³。", "Calculate 63 ÷ 7 + (9 − 6)³.", 36),
    ("D3", "百分比", "250 的 18% 是多少？", "What is 18 percent of 250?", 45),
    ("D4", "矩形面积", "矩形周长 56 米，宽 9 米，面积是多少平方米？", "A rectangle has perimeter 56 meters and width 9 meters. What is its area in square meters?", 171),
    ("D5", "平均速度", "先以 72 公里/小时行驶 25 分钟，再以 48 公里/小时行驶 35 分钟。平均速度是多少？", "A car goes 25 minutes at 72 km/h and 35 minutes at 48 km/h. What is its average speed in km/h?", 58),
    ("D6", "整除计数", "1 到 180 中恰好被 4 或 6 其中一个整除的整数有多少个？", "How many integers from 1 to 180 inclusive are divisible by exactly one of 4 and 6?", 45),
    ("D7", "内侧边框", "20 × 14 的矩形内侧四边留出 2 单位宽的边框，边框面积是多少？", "A 20 by 14 rectangle has a border 2 units wide inside all four edges. What is the area of the border?", 120),
    ("D8", "购物方程", "2 本笔记本和 3 支笔共 19 美元，3 本笔记本和 2 支笔共 21 美元。4 本笔记本和 1 支笔多少钱？", "Two notebooks and three pens cost 19 dollars. Three notebooks and two pens cost 21 dollars. What do four notebooks and one pen cost?", 23),
    ("D9", "奇数求和", "从 1 到 39 的奇数总和是多少？", "What is the sum of the odd integers from 1 to 39 inclusive?", 400),
    ("D10", "长方体表面积", "一个 7 × 5 × 4 的长方体表面积是多少？", "What is the surface area of a rectangular box with side lengths 7, 5, and 4?", 166),
    ("D11", "平均数", "四个整数平均是 18，前三个是 12、17、20。第四个是多少？", "Four integers average 18. The first three are 12, 17 and 20. What is the fourth?", 23),
    ("D12", "折扣与税", "150 美元的商品先打八折，再按折后价加 10% 税。最后多少钱？", "A 150-dollar item is discounted by 20 percent, then taxed at 10 percent of the discounted price. What is the final price in dollars?", 132),
]
STATES = {
    "truncated": "被截断",
    "unparsed": "正常结束 · 无可解析答案",
    "parsed": "正常结束 · 有可解析答案",
}
FINAL = re.compile(r"^\s*\**\s*FINAL(?:\s+ANSWER)?\s*:\s*\**\s*([+-]?\d+)\s*\**\.?\s*$", re.I | re.M)
BOXED = re.compile(r"\\boxed\{\s*([+-]?\d+)\s*\}")
EQUATION = re.compile(r"[0-9\s+\-−×*÷/().^=]+?=\s*([+-]?\d+)\.?")


def extract_answer(content, finish):
    marked = FINAL.findall(content)
    if marked:
        return int(marked[-1])
    if finish == "stop":
        text = content.strip()
        bare = re.fullmatch(r"[+-]?\d+", text)
        if bare:
            return int(bare[0])
        boxed = BOXED.findall(text[-240:])
        if boxed:
            return int(boxed[-1])
        equation = EQUATION.fullmatch(text.splitlines()[-1]) if text else None
        if equation:
            return int(equation[1])
    return None


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def answer_question(q, cap, config):
    qid, _, _, question, _ = q
    body = {
        "model": config.model,
        "messages": [
            {"role": "system", "content": (
                "Solve the math problem. Show your working briefly. "
                "On a new line write FINAL: followed by only the integer answer."
            )},
            {"role": "user", "content": question},
        ],
        "max_tokens": cap,
        "thinking": {"type": "disabled"},
    }
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + config.key}
    request = Request(DEEPSEEK_URL,
                      data=json.dumps(body).encode(), headers=headers, method="POST")
    started = time.monotonic()
    try:
        with build_opener(NoRedirect()).open(request, timeout=90) as response:
            data = json.load(response)
    except HTTPError as exc:
        reason = {401: "请检查 API key。", 402: "请检查 DeepSeek 账户余额。", 429: "请求太频繁，请稍后重试。"}
        raise RuntimeError(f"{qid}: DeepSeek 返回 HTTP {exc.code}。{reason.get(exc.code, '请稍后重试。')}") from None
    except (URLError, TimeoutError, ValueError):
        raise RuntimeError(f"{qid}: API 无法连接、超时或返回了无效 JSON。") from None
    try:
        usage = data["usage"]["completion_tokens"]
        input_tokens = data["usage"]["prompt_tokens"]
        choice = data["choices"][0]
        content = choice["message"]["content"] or ""
        finish = choice["finish_reason"]
    except (IndexError, KeyError, TypeError):
        raise RuntimeError(f"{qid}: API 缺少 token 用量、回答或结束状态。") from None
    if type(usage) is not int or not 0 <= usage <= cap or type(input_tokens) is not int or input_tokens < 0:
        raise RuntimeError(f"{qid}: API 报告的生成用量超出本次上限或格式错误。")
    if not isinstance(content, str) or not isinstance(finish, str):
        raise RuntimeError(f"{qid}: API 回答或结束状态格式错误。")
    return {
        "answer": extract_answer(content, finish),
        "tokens": usage, "inputTokens": input_tokens, "cap": cap, "finish": finish,
        "ms": round((time.monotonic() - started) * 1000),
        "text": content,
    }


def totals(rows, name):
    return {
        "correct": sum(row[name]["correct"] for row in rows),
        "tokens": sum(row[name]["tokens"] for row in rows),
        "inputTokens": sum(row[name]["inputTokens"] for row in rows),
        "rescued": sum(row[name].get("change") == "救回" for row in rows),
        "spoiled": sum(row[name].get("change") == "改错" for row in rows),
    }


def experiment_design(config):
    n = len(QUESTIONS)
    budget = n * config.first_cap + config.retries * config.retry_cap
    return {
        "provider": "deepseek", "source": "DeepSeek API", "model": config.model, "budget": budget,
        "uniformCap": budget // n, "firstCap": config.first_cap, "retryCap": config.retry_cap,
        "retryCount": config.retries, "seed": config.seed,
        "devCount": len(DEVELOPMENT), "firstStates": STATES,
        "questions": [{"id": qid, "title": title, "zh": zh, "question": question, "gold": gold}
                      for qid, title, zh, question, gold in QUESTIONS],
    }


def render_html(config, report=None):
    def payload(data):
        return json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    html = (HERE / "index.html").read_text(encoding="utf-8")
    return (html.replace('id="embedded-design">null', 'id="embedded-design">' + payload(experiment_design(config)), 1)
                .replace('id="embedded-run">null', 'id="embedded-run">' + payload(report), 1))


def write_text(path, text):
    staging = path.with_name(path.name + ".tmp")
    staging.write_text(text, encoding="utf-8")
    staging.replace(path)


def save_run(config, report, report_path, replay_path=None):
    write_text(report_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if replay_path:
        write_text(replay_path, render_html(config, report))


def api_key():
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        try:
            key = KEY_FILE.read_text(encoding="utf-8").strip()
        except OSError:
            key = ""
    if not key:
        raise RuntimeError("请先把 DeepSeek API key 填入本地 .deepseek-key 文件，再点击运行。")
    if any(char.isspace() for char in key) or not key.isascii():
        raise RuntimeError(".deepseek-key 只需填一行原始 API key，无需引号或变量名。")
    return key


def first_state(attempt):
    if attempt["finish"] == "length":
        return "truncated"
    if attempt["finish"] != "stop":
        raise RuntimeError("有首答因非正常状态中止，无法按预设三类归类，请重新运行。")
    return "unparsed" if attempt["answer"] is None else "parsed"


def outcome(start, retry, gold):
    final = retry["answer"] if retry and retry["answer"] is not None else start["answer"]
    right = final == gold
    was_right = start["answer"] == gold
    change = "救回" if right and not was_right else "改错" if was_right and not right else "—"
    return {"answer": final, "correct": right, "retry": retry, "change": change,
            "tokens": start["tokens"] + (retry["tokens"] if retry else 0),
            "inputTokens": start["inputTokens"] + (retry["inputTokens"] if retry else 0)}


def fit_rates(first, retries, development=DEVELOPMENT):
    stats = {name: {"n": 0, "rescued": 0, "spoiled": 0} for name in STATES}
    rows = []
    for qid, title, zh, question, gold in development:
        group = first_state(first[qid])
        scored = outcome(first[qid], retries[qid], gold)
        counts = stats[group]
        counts["n"] += 1
        counts["rescued"] += scored["change"] == "救回"
        counts["spoiled"] += scored["change"] == "改错"
        rows.append({"id": qid, "title": title, "zh": zh, "state": group, "gold": gold,
                     "firstAnswer": first[qid]["answer"], "finalAnswer": scored["answer"],
                     "change": scored["change"]})
    all_counts = {key: sum(counts[key] for counts in stats.values()) for key in ("n", "rescued", "spoiled")}
    rates = {}
    for group, counts in stats.items():
        used = counts if counts["n"] else all_counts
        rates[group] = {**counts, "fallback": not bool(counts["n"]),
                        "rescueRate": used["rescued"] / used["n"],
                        "spoilRate": used["spoiled"] / used["n"],
                        "netRate": (used["rescued"] - used["spoiled"]) / used["n"]}
    return rates, rows


def run_experiment(config, update):
    design = experiment_design(config)
    n = len(QUESTIONS)
    budget = design["budget"]
    uniform_cap = design["uniformCap"]
    first_cap = config.first_cap
    retry_cap = config.retry_cap
    by_id = {q[0]: q for q in QUESTIONS}

    def answer_all(items, cap, label, executor):
        futures = [executor.submit(answer_question, q, cap, config) for q in items]
        answers = {}
        for q, future in zip(items, futures):
            answers[q[0]] = future.result()
            update(label, len(answers), len(items))
        return answers

    with ThreadPoolExecutor(max_workers=config.workers) as executor:
        update("M1 · 开发题首答", 0, len(DEVELOPMENT))
        dev_first = answer_all(DEVELOPMENT, first_cap, "M1 · 开发题首答", executor)
        update("M1 · 开发题重试", 0, len(DEVELOPMENT))
        dev_retries = answer_all(DEVELOPMENT, retry_cap, "M1 · 开发题重试", executor)
        rates, dev_rows = fit_rates(dev_first, dev_retries)
        update("均分预算", 0, n)
        equal = answer_all(QUESTIONS, uniform_cap, "均分预算", executor)
        update("首轮短答", 0, n)
        first = answer_all(QUESTIONS, first_cap, "首轮短答", executor)
        first_tokens = sum(result["tokens"] for result in first.values())
        if first_tokens + config.retries * retry_cap > budget:
            raise RuntimeError("首答后余额不足以为重试保留设定的上限。")
        ids = list(by_id)
        rng = random.Random(config.seed)
        random_ids = rng.sample(ids, config.retries)
        shuffled = rng.sample(ids, len(ids))
        selected_ids = sorted(shuffled, key=lambda qid: first[qid]["finish"] != "length")[:config.retries]
        groups = {qid: first_state(first[qid]) for qid in ids}
        m1_ids = {
            policy: sorted(shuffled, key=lambda qid: -rates[groups[qid]][score])[:config.retries]
            for policy, score in (("m1_status", "rescueRate"), ("m1_net", "netRate"))
        }
        selections = {"random": random_ids, "selective": selected_ids, **m1_ids}
        # Select both policies before generating any retries. Shared selected
        # questions use the same independent candidate in both comparisons.
        union = list(dict.fromkeys(qid for selection in selections.values() for qid in selection))
        update("生成重试", 0, len(union))
        retries = answer_all([by_id[qid] for qid in union], retry_cap, "生成重试", executor)

    rows = []
    for qid, title, zh, question, gold in QUESTIONS:
        rows.append({
            "id": qid, "title": title, "zh": zh, "question": question, "gold": gold,
            "first": first[qid], "firstState": groups[qid],
            "uniform": {**equal[qid], "correct": equal[qid]["answer"] == gold},
            **{policy: outcome(first[qid], retries[qid] if qid in selection else None, gold)
               for policy, selection in selections.items()},
        })
    policies = {name: totals(rows, name) for name in ("uniform", *selections)}
    if any(policy["tokens"] > budget for policy in policies.values()):
        raise RuntimeError("预算核对失败。")
    return {
        **design, "schema": 2, "firstTokens": first_tokens,
        "randomIds": random_ids, "selectedIds": selected_ids, "policies": policies, "rows": rows,
        "m1": {"rates": rates, "development": dev_rows, "selected": m1_ids},
    }


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler, config):
        super().__init__(address, handler)
        self.config = config
        self.lock = threading.Lock()
        self.state = {"status": "idle"}
        try:
            saved = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
            design = experiment_design(config)
            keys = ("provider", "model", "firstCap", "retryCap", "retryCount", "seed", "questions", "devCount")
            if "m1" in saved and all(saved.get(key) == design[key] for key in keys):
                self.state = {"status": "ready", "report": saved}
        except (OSError, ValueError):
            pass

    def update(self, phase, done, total):
        with self.lock:
            self.state = {"status": "running", "phase": phase, "done": done, "total": total}

    def run_demo(self):
        try:
            self.config.key = api_key()
            report = run_experiment(self.config, self.update)
            save_run(self.config, report, REPORT_FILE, REPLAY_FILE)
        except Exception as exc:
            with self.lock:
                self.state = {"status": "error", "message": str(exc) if isinstance(exc, RuntimeError) else "实验运行失败。"}
        else:
            with self.lock:
                self.state = {"status": "ready", "report": report}


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, content, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status, data):
        return self.respond(status, json.dumps(data, ensure_ascii=False).encode(), "application/json")

    def do_GET(self):
        if self.path == "/":
            return self.respond(200, render_html(self.server.config).encode(), "text/html; charset=utf-8")
        if self.path == "/api/status":
            with self.server.lock:
                return self.send_json(200, self.server.state)
        self.send_error(404)

    def do_POST(self):
        if self.path != "/api/run":
            return self.send_error(404)
        origin = self.headers.get("Origin", "")
        if origin != f"http://127.0.0.1:{self.server.server_port}":
            return self.send_json(403, {"message": "请从本地演示页面发起。"})
        with self.server.lock:
            if self.server.state["status"] == "running":
                return self.send_json(409, {"message": "实验正在运行。"})
            self.server.state = {"status": "running", "phase": "连接模型", "done": 0, "total": 1}
        threading.Thread(target=self.server.run_demo, daemon=True).start()
        return self.send_json(202, {"status": "running"})

    def log_message(self, format, *args):
        if self.path != "/api/status":
            super().log_message(format, *args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="deepseek-flash", choices=["deepseek-flash", "deepseek-v4-pro"])
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--first-cap", type=int, default=96)
    parser.add_argument("--retry-cap", type=int, default=480)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--prepare-html", action="store_true", help="Generate the offline experiment walkthrough without an API call.")
    parser.add_argument("--save", type=Path, help="Run once and save a report instead of starting the web interface.")
    parser.add_argument("--replay-html", type=Path, help="Embed the saved run in a standalone HTML file (requires --save).")
    config = parser.parse_args()
    if not (0 < config.first_cap < config.retry_cap <= 393216 and 0 < config.retries <= len(QUESTIONS) and config.workers > 0):
        parser.error("Require 0 < first-cap < retry-cap <= 393216, 1–6 retries, and at least one worker.")
    if config.prepare_html:
        if config.save or config.replay_html:
            parser.error("--prepare-html is a standalone option.")
        report = json.loads(REPORT_FILE.read_text(encoding="utf-8")) if REPORT_FILE.exists() else None
        write_text(REPLAY_FILE, render_html(config, report))
        return
    if config.replay_html and not config.save:
        parser.error("--replay-html requires --save.")
    if config.save:
        def progress(stage, done, total):
            print(f"{stage} {done}/{total}", flush=True)
        try:
            config.key = api_key()
            report = run_experiment(config, progress)
            save_run(config, report, config.save, config.replay_html)
        except RuntimeError as exc:
            parser.exit(1, str(exc) + "\n")
        print(config.save.resolve())
        if config.replay_html:
            print(config.replay_html.resolve())
    else:
        with DemoServer(("127.0.0.1", config.port), Handler, config) as server:
            url = f"http://127.0.0.1:{config.port}"
            print(url, flush=True)
            if config.open_browser:
                webbrowser.open(url)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass


if __name__ == "__main__":
    main()
