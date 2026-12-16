"""Fast unit checks for the replay engine and parsers (no network)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.parse import extract_answer, extract_letter, first_answer_status
from harness.policies import estimate_m1, order_questions, replay_batch, replay_all


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_parsers():
    check(extract_answer("work\nFINAL: 42", "stop") == 42, "FINAL int")
    check(extract_answer("**FINAL: -7**", "stop") == -7, "bold FINAL")
    check(extract_answer("answer is \\boxed{13}", "stop") == 13, "boxed")
    check(extract_answer("3+4=7", "stop") == 7, "equation")
    check(extract_answer("FINAL: 42", "length") == 42, "FINAL even when truncated")
    check(extract_letter("reason\nFINAL: C", "stop", "ABCD") == "C", "letter")
    check(extract_letter("FINAL: E", "stop", "ABCD") is None, "invalid letter rejected")
    check(extract_letter("B", "stop", "ABCD") == "B", "bare letter")
    check(first_answer_status("length", None, 96, 96) == "truncated", "length status")
    check(first_answer_status("stop", None, 96, 40) == "unparsed", "unparsed status")


def make_rows(n=20, classes=None):
    rows = []
    for i in range(n):
        cls = (classes or ["truncated", "parsed", "unparsed"])[i % 3]
        rows.append({
            "qid": f"q{i}", "class": cls,
            "first_correct": i % 2 == 0, "first_out": 40, "first_in": 10,
            "retry_parseable": True, "retry_correct": i % 5 == 0, "retry_out": 25,
            "retry_in": 5, "first_answer": i, "retry_answer": i + 1,
        })
    return rows


def test_order_and_budget():
    rows = make_rows()
    m1 = estimate_m1([{"qid": r["qid"], "class": r["class"],
                       "first_correct": r["first_correct"],
                       "retry_parseable": True, "retry_correct": r["retry_correct"]}
                      for r in rows])
    o_tr = order_questions("truncated", rows, 1, 4, m1)
    check(all(next(r for r in rows if r["qid"] == q)["class"] == "truncated" for q in o_tr[:7]),
          "truncated first")
    o_net = order_questions("m1_net", rows, 1, 4, m1)
    check(len(o_net) == len(rows), "order keeps all questions")
    check(len(set(o_net)) == len(rows), "order unique")

    # cap 100, first spend 20*4=80, retry 5 -> four retries fit, remaining hits 0
    for r in rows:
        r["first_out"] = 4
        r["retry_out"] = 5
    res = replay_batch(rows, "truncated", B=5, R=5, batch_index=1, seed=4, m1=m1,
                       batch_cap=100)
    check(res["spent"] <= res["cap"], "no overspend")
    check(res["n_retries"] == 4, f"retry count by budget, got {res['n_retries']}")
    check(res["spent"] == 80 + 4 * 5, "spend accounting")


def test_no_retry_twice():
    rows = make_rows(6)
    m1 = estimate_m1([{"qid": r["qid"], "class": r["class"], "first_correct": r["first_correct"],
                       "retry_parseable": True, "retry_correct": r["retry_correct"]} for r in rows])
    res = replay_batch(rows, "random", 1000, 480, 1, 4, m1)
    check(res["n_retries"] == 6, "one retry per question")
    check(res["spent"] <= res["cap"], "cap respected")


def test_m1_rates():
    pairs = [
        {"qid": "a", "class": "truncated", "first_correct": False, "retry_parseable": True, "retry_correct": True},
        {"qid": "b", "class": "truncated", "first_correct": False, "retry_parseable": True, "retry_correct": False},
        {"qid": "c", "class": "parsed", "first_correct": True, "retry_parseable": True, "retry_correct": False},
    ]
    m1 = estimate_m1(pairs)
    check(abs(m1["classes"]["truncated"]["rescue"] - 0.5) < 1e-9, "rescue rate")
    check(abs(m1["classes"]["parsed"]["spoil"] - 1.0) < 1e-9, "spoil rate")
    check(m1["empty_classes"] == ["unparsed"], "empty class detected")
    check(m1["classes"]["unparsed"]["fallback_used"], "fallback used")


def test_replay_all_aggregates():
    batches = [make_rows(20), make_rows(20)]
    for b in batches:
        for r in b:
            r["unif_correct"] = True
            r["unif_out"] = 40
            r["unif_in"] = 10
    m1 = estimate_m1([{"qid": f"x{i}", "class": "parsed", "first_correct": True,
                       "retry_parseable": True, "retry_correct": False} for i in range(10)])
    res = replay_all(batches, "uniform", 160, 480, 4, m1)
    check(res["n"] == 40, "n aggregation")
    check(res["generated_tokens"] == 40 * 40, "token aggregation")


def test_blind_order():
    rows = [{"qid": "a", "class": "parsed"}, {"qid": "b", "class": "truncated"}]
    m1 = {"classes": {"parsed": {"rescue": .1, "net": -.1},
                      "truncated": {"rescue": .7, "net": .7}}}
    for policy in ("m1_rescue", "m1_net"):
        for label in (True, False):
            labeled = [dict(r, first_correct=label) for r in rows]
            check(order_questions(policy, rows, 0, 4, m1) ==
                  order_questions(policy, labeled, 0, 4, m1) == ["b", "a"], policy)


if __name__ == "__main__":
    for fn in [test_blind_order, test_parsers, test_order_and_budget, test_no_retry_twice,
               test_m1_rates, test_replay_all_aggregates]:
        fn()
        print("ok", fn.__name__)
