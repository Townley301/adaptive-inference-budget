"""Offline check of the four Qwen M4-Restart tables against the branch data."""
import csv, sys, tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
exp = root / 'experiments'
source = root / 'experiments/cross_model/paper_comparison/data'
sys.path.insert(0, str(exp / 'cross_model/m4'))
import replay

def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

data, groups = replay.load()
with tempfile.TemporaryDirectory() as work:
    for model in ('qwen4-max', 'qwen4-35b-a3b'):
        for draw in ('new', 'old'):
            cache = {}
            for task in ('gsm', 'math'):
                for r in rows(source / f'{model}_{task}.csv'):
                    if r['draw'] != draw:
                        continue
                    key = r['id'], int(r['cap'])
                    assert key not in cache and key[0] in data
                    cache[key] = dict(answer=int(r['answer']) if r['answer'] else None,
                                      finish=r['finish'], tokens=int(r['tokens']),
                                      inputTokens=int(r['inputTokens']))
            assert len(cache) == 3865
            dest = Path(work) / f'{model}_{draw}.csv'
            replay.evaluate(data, groups, cache, model, draw, dest)
            assert rows(dest) == rows(exp / 'offline/m2/qwen_m4' / dest.name)
print('All four Qwen Restart tables matched.')
