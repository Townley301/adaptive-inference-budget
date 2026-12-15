"""No key or network. Temporary synthetic fixtures only."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import csv, io, os, sys
from contextlib import redirect_stdout
import deepseek


def attempt(key, q, k):
    return dict(model='deepseek-flash', text='' if k == 96 else 'FINAL: 1', tokens=k,
                inputTokens=10, cap=k, finish='length' if k == 96 else 'stop',
                answer=None if k == 96 else 1, ms=1)


data = {str(i): dict(split='development' if i < 6 else 'test', answer=1,
                     question='Test ' + str(i)) for i in range(29)}


def run(args):
    with patch.object(sys, 'argv', ['deepseek.py'] + args.split()), redirect_stdout(io.StringIO()):
        deepseek.main()


with TemporaryDirectory() as tmp, patch.object(deepseek, 'HERE', Path(tmp)), \
        patch.object(deepseek, 'dataset', return_value=data), \
        patch.object(deepseek, 'request', side_effect=attempt) as fake, \
        patch.dict(os.environ, {'DEEPSEEK_API_KEY': 'offline'}):
    run('plan --dataset gsm')
    assert not fake.called
    try:
        run('pilot --dataset gsm --live --max-calls 2')
    except RuntimeError as e:
        assert 'limit reached' in str(e)
    else:
        raise AssertionError('limit not enforced')
    assert fake.call_count == 2
    for stage in ['pilot', 'core', 'full']:
        run(stage + ' --dataset gsm --live --max-calls 127')
    run('replay --dataset gsm')
    assert fake.call_count == 127
    folder = Path(tmp) / 'results' / 'deepseek-flash' / 'gsm' / 'full'
    with (folder / 'batches.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 78 and all(int(r['remaining']) >= 0 for r in rows)
    with (folder / 'predictions.csv').open(encoding='utf-8') as f:
        assert len(list(csv.DictReader(f))) == 23 * 39
    assert not (folder / 'transfer.csv').exists()
print('PASS: deepseek runner, no live calls, hard limit, resume, replay, 13 policies, partial batch')
