"""DeepSeek-Flash runner for the 13-policy cross-model comparison. Default = local plan, no network. Python 3.9+."""
import argparse, hashlib, json, os, sqlite3, time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, build_opener
from urllib.error import HTTPError, URLError
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from contextlib import closing

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
import sys
sys.path.insert(0, str(ROOT / 'src'))
import app

MODEL = 'deepseek-flash'
SYSTEM = 'Solve the math problem. Show your working briefly. On a new line write FINAL: followed by only the integer answer.'
URL = os.getenv('DEEPSEEK_BASE_URL', 'https://api.deepseek.com').rstrip('/') + '/chat/completions'
FILES = {'gsm': 'gsm8k', 'math': 'math500_integer_pilot'}
VERSION = os.getenv('DEEPSEEK_RUN_ID', 'run-1')
PARAMS = dict(model=MODEL, thinking={'type': 'disabled'})


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def dataset(name):
    data = {}
    for line in (ROOT / 'data' / (FILES[name] + '.jsonl')).read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['split'] != 'calibration':
            assert row['id'] not in data
            data[row['id']] = row
    return data


def tasks(data, stage):
    for i, row in data.items():
        for cap in [96, 480]:
            yield i, cap
        if stage != 'pilot' and row['split'] == 'test':
            for cap in ([256] if stage == 'core' else [256, 160, 384]):
                yield i, cap


def request(key, q, cap):
    body = dict(PARAMS, max_tokens=cap, messages=[
        dict(role='system', content=SYSTEM), dict(role='user', content=q)])
    req = Request(URL, data=json.dumps(body).encode(), headers={
        'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    start = time.monotonic()
    with build_opener(app.NoRedirect()).open(req, timeout=120) as resp:
        d = json.load(resp)
    usage = d['usage']
    choice = d['choices'][0]
    msg = choice['message']
    text = msg.get('content') or ''
    finish = choice['finish_reason']
    tok, inp = usage['completion_tokens'], usage['prompt_tokens']
    if msg.get('reasoning_content') or (usage.get('completion_tokens_details') or {}).get('reasoning_tokens'):
        raise ValueError('Unexpected thinking tokens')
    if not (finish in ('stop', 'length') and isinstance(text, str) and
            type(tok) == int and 0 < tok <= cap and type(inp) == int and inp > 0):
        raise ValueError('Check stop reason, output cap and usage')
    return dict(answer=app.extract_answer(text, finish), text=text, finish=finish, cap=cap,
                tokens=tok, inputTokens=inp, ms=round(1000 * (time.monotonic() - start)),
                model=d['model'], usage=usage)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['plan', 'pilot', 'core', 'full', 'replay'], nargs='?', default='plan')
    p.add_argument('--dataset', choices=['gsm', 'math', 'both'], default='both')
    p.add_argument('--live', action='store_true')
    p.add_argument('--max-calls', type=int, default=0, help='Cumulative attempts including failures in this run')
    p.add_argument('--workers', type=int, choices=[1, 2, 3], default=3)
    a = p.parse_args()
    parts = {k: dataset(k) for k in FILES if a.dataset in ('both', k)}
    data = {i: r for part in parts.values() for i, r in part.items()}
    assert len(data) == sum(map(len, parts.values()))
    pilot = [i for i, r in data.items() if r['split'] == 'development'][:5]
    if a.stage == 'pilot':
        data = {i: data[i] for i in pilot}
    jobs = list(tasks(data, a.stage))
    url = urlsplit(URL)
    if url.scheme != 'https' or url.username or url.password or url.query or url.fragment or not url.hostname:
        raise SystemExit('Use an HTTPS base URL without credentials or query')
    print(MODEL, URL, VERSION, 'thinking OFF, other sampling defaults')
    for name, part in parts.items():
        print(name, 'dev/test', *[sum(r['split'] == s for r in part.values()) for s in ('development', 'test')])
    print('Logical calls:', len(jobs), 'completion cap sum:', sum(v for i, v in jobs),
          'price unknown, check account tariffs and input cost')
    if a.stage == 'plan' or (not a.live and a.stage != 'replay'):
        return
    if a.stage != 'replay' and (not os.getenv('DEEPSEEK_API_KEY') or a.max_calls <= 0):
        raise SystemExit('Live requires DEEPSEEK_API_KEY and --max-calls')
    path = HERE / 'runs'
    path.mkdir(exist_ok=True)
    with closing(sqlite3.connect(path / 'deepseek.sqlite3', check_same_thread=False,
                                 isolation_level=None)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS calls(run TEXT, job TEXT, payload TEXT, status TEXT)')
        run = digest([URL, PARAMS, SYSTEM, VERSION, 'max_tokens-v1'])
        lock = Lock()

        def ident(i, cap):
            return digest([i, data[i]['question'], cap])

        def lookup(i, cap):
            row = db.execute(
                "SELECT payload FROM calls WHERE run=? AND job=? AND status='ok' ORDER BY rowid LIMIT 1",
                (run, ident(i, cap))).fetchone()
            return json.loads(row[0]) if row else None

        def worker(job):
            i, cap = job
            with lock:
                cached = lookup(i, cap)
            if cached:
                return cached
            if a.stage == 'replay':
                raise RuntimeError('Missing cache entry: ' + str(job))
            for attempt in range(5):
                with lock:
                    db.execute('BEGIN IMMEDIATE')
                    if db.execute('SELECT count(*) FROM calls WHERE run=?', (run,)).fetchone()[0] >= a.max_calls:
                        db.rollback()
                        raise RuntimeError('Cumulative attempt limit reached')
                    rid = db.execute('INSERT INTO calls VALUES(?,?,NULL,?)',
                                     (run, ident(i, cap), 'pending')).lastrowid
                    db.commit()
                try:
                    item = request(os.environ['DEEPSEEK_API_KEY'], data[i]['question'], cap)
                except Exception as exc:
                    if isinstance(exc, HTTPError):
                        status = str(exc.code)
                    elif isinstance(exc, URLError):
                        status = 'URLError:' + repr(exc.reason)[:160]
                    else:
                        status = type(exc).__name__
                    with lock:
                        db.execute('UPDATE calls SET status=? WHERE rowid=?', (status, rid))
                    print('Retry', str(job), 'attempt', attempt + 1, 'status', status,
                          file=sys.stderr, flush=True)
                    if attempt == 4 or isinstance(exc, ValueError) or (
                            isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504)):
                        raise RuntimeError('Stopped at ' + str(job) + ' / ' + status +
                                           '; check model, provider, parameters and quota') from None
                    time.sleep(2 ** (attempt + 1))
                else:
                    with lock:
                        db.execute('UPDATE calls SET status=?,payload=? WHERE rowid=?',
                                   ('ok', json.dumps(item), rid))
                    return item

        if a.stage in ('core', 'full'):
            for part in parts.values():
                first = [i for i, r in part.items() if r['split'] == 'development'][:5]
                if any(not lookup(i, k) for i in first for k in [96, 480]):
                    raise SystemExit('Run and inspect the five-question pilot on each requested dataset first.')
        cache = {}
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for j in range(0, len(jobs), a.workers):
                chunk = jobs[j:j + a.workers]
                for job, item in zip(chunk, pool.map(worker, chunk)):
                    cache[job] = item
                    if a.stage == 'pilot':
                        print(job, item['model'], item['finish'], item['answer'],
                              item['inputTokens'], item['tokens'])
                if j % 60 == 0:
                    print(len(cache), '/', len(jobs), flush=True)
        status = dict(db.execute('SELECT status,count(*) FROM calls WHERE run=? GROUP BY status', (run,)))
        returned = sorted(set(x['model'] for x in cache.values()))
        if len(returned) != 1 or not returned[0].lower().startswith(MODEL):
            raise RuntimeError('Verify returned model IDs before proceeding: ' + str(returned))
        print('Run ledger:', status, 'model:', returned)
        if a.stage == 'pilot':
            return
        import replay_qwen
        for name, part in parts.items():
            dest = HERE / 'results' / 'deepseek-flash' / name / ('core' if a.stage == 'core' else 'full')
            dest.mkdir(parents=True, exist_ok=True)
            caps = [256] if a.stage == 'core' else [160, 256, 384]
            subset = [x for (i, k), x in cache.items() if i in part]
            config = dict(params=PARAMS, returned=returned, run_id=VERSION, provider=url.hostname,
                          system=SYSTEM, sampling='provider defaults', seed=4, batch=20, first=96, retry=480,
                          budgets=caps, dataset_hash=digest(part), logical_calls=len(subset),
                          successful_inputs=sum(x['inputTokens'] for x in subset),
                          successful_outputs=sum(x['tokens'] for x in subset),
                          cumulative_run_status=status)
            (dest / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
            replay_qwen.evaluate(name, part, cache, caps, dest)
            # The historical DeepSeek reference is only for the Qwen transfer table; avoid a self-comparison.
            (dest / 'transfer.csv').unlink(missing_ok=True)
            print('Results:', dest)


if __name__ == '__main__':
    main()
