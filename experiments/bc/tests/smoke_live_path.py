import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness import config as C
from harness.runner import Runner

cfg = C.base("smoke", ROOT / "runs" / "smoke", ROOT / "data")
cfg["mode"] = "live"
cfg["model"].update({"id": "deepseek-flash", "base_url": "http://127.0.0.1:8765/v1",
                     "api_key_env": "FAKE_KEY"})
cfg["limits"]["hard_request_cap"] = 10
cfg["sampling"]["temperature"] = 0.0

r = Runner(cfg, ROOT / "runs" / "smoke")
r.add_dataset("arc_challenge", ROOT / "data" / "arc_challenge.jsonl", "development", "heldout_eval")
items = r.stage_items("arc_challenge", "dev", "first96", 96)[:2]
stats = r.client.ensure(items)
print("stats:", stats)
for q in r.datasets["arc_challenge"]["dev"][:2]:
    print(q["id"], r._get("arc_challenge", "dev", q, "first96", 96))
print("attempts used:", r.client.budget.used)
