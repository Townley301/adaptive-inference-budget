"""Offline M4 replay, verification and diagnostics. No API calls or credentials.

Default: check results from the two numeric observation tables alone.
--export: prepare tables from both original private run.py --replay outputs.
"""
import argparse
import csv
import json
import random
import shutil
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

import analysis as a
import compare
import run

ROOT = Path(__file__).resolve().parent
STORE = ROOT/'results'
FIELDS = ('id', 'draw', 'stage', 'cap', 'answer', 'finish', 'tokens', 'inputTokens', 'ms')
RATES = {'qwen4-max': (10, 30), 'qwen4-35b-a3b': (0.4, 2.4)}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def export_private():
    """Keep only numeric measurements, question ID, stage and finish status."""
    ledger = []
    features = []
    for model in compare.MODELS:
        src = ROOT/f'{model}_5draw'/'records.jsonl'
        compare.read_records(src, model, 5, a)
        with src.open(encoding='utf8') as f:
            raw = list(map(json.loads, f))
        observations = [{k:r[k] for k in FIELDS} for r in raw]
        # Historical M2 only reads these three counts from test short answers.
        for r in raw:
            if r['id'] in a.test and r['cap']==96 and r['stage']=='solve':
                text = r['text']
                features.append(dict(model=model,id=r['id'],draw=r['draw'],chars=len(text),
                                     newlines=text.count('\n'),equals=text.count('=')))
        db = sqlite3.connect((ROOT/f'{model}.sqlite3').as_uri()+'?mode=ro', uri=True)
        imported, = db.execute('select count(*) from imported').fetchone()
        calls, = db.execute('select count(*) from calls').fetchone()
        attempts = list(db.execute('select stage,status,payload from attempts join calls on calls.rowid=attempts.rid'))
        db.close()
        successes = [json.loads(p) for stage,status,p in attempts if status=='ok']
        status = Counter(x for _,x,_ in attempts)
        assert imported == 400 and calls == len(attempts)+imported
        assert len(successes)+imported == len(raw) and len(attempts)<=3200 and not status['pending']
        new = [r for r in raw if r['stage']=='resume' or r['id'] in a.test]
        canon = lambda r: json.dumps({k:v for k,v in r.items() if k not in ('id','draw','stage')},sort_keys=True)
        assert Counter(map(canon,new)) == Counter(map(canon,successes))
        ledger.append(dict(model=model,attempt_limit=3200,reused_dev=imported,
                           attempts=len(attempts),successful=len(successes),
                           failures=len(attempts)-len(successes),
                           statuses=json.dumps(status,sort_keys=True)))
        write_csv(STORE/'observations'/f'{model}.csv', observations)
    assert len(features)==2000
    write_csv(STORE/'short_features.csv',features)
    write_csv(STORE/'ledger.csv', ledger)


def read_observations(model):
    with (STORE/'observations'/f'{model}.csv').open(newline='', encoding='utf8') as f:
        reader = csv.DictReader(f)
        assert tuple(reader.fieldnames)==FIELDS
        for row in reader:
            for k in ('draw','cap','answer','tokens','inputTokens','ms'):
                row[k] = None if row[k]=='' else int(row[k])
            yield row


def reset(records):
    a.training.cache_clear()
    a.tables.clear()
    a.get = lambda i,k,s=0: records[i,k,s,'solve']
    a.resume = lambda i,s=0: records[i,480,s,'resume']


def usage(model, data, ledger):
    fresh = [r for r in data if r['stage']=='resume' or r['id'] in a.test]
    assert len(data)-len(fresh)==int(ledger['reused_dev'])==400
    assert len(fresh)==int(ledger['successful'])
    assert len(fresh)+int(ledger['failures'])==int(ledger['attempts'])<=int(ledger['attempt_limit'])
    inp,gen = (sum(r[k] for r in fresh) for k in ('inputTokens','tokens'))
    pi,po = RATES[model]
    return dict(model=model, new_solve=sum(r['stage']=='solve' for r in fresh),
                new_resume_dev=sum(r['id'] in a.dev for r in fresh),
                new_resume_test=sum(r['stage']=='resume' and r['id'] in a.test for r in fresh),
                input_tokens=inp, output_tokens=gen, cny_per_million_in=pi,
                cny_per_million_out=po, estimate_cny=round((inp*pi+gen*po)/1e6,6))


def diagnose(model, records):
    reset(records)
    ids = a.test.copy()
    random.Random(7608).shuffle(ids)
    qs = {i:a.D[i]['question'] for i in ids}
    near = a.neighborhood(ids,qs)
    gates, rounds = [], []
    for mode in ('restart','continue'):
        pred = a.fit(near,96,mode)
        margins = [up-max(us,ul) for _,us,ul,up,_,_ in pred.values()]
        gates.append(dict(model=model,mode=mode,n=len(ids),
                          long_preferred=sum(v[2]>v[1] for v in pred.values()),
                          probe_preferred=sum(d>1e-10 for d in margins),
                          max_probe_margin=round(max(margins),8)))
        for draw in range(5):
            for policy in ('direct','m4','all'):
                if policy=='direct' and mode=='restart':
                    continue
                groups, actions = a.replay(ids,qs,96,draw,policy,pred,a.get,mode)
                hits, cost, probes, retries, outputs = map(sum,zip(*groups))
                pi,po = RATES[model]
                rounds.append(dict(model=model,draw=draw,policy=compare.key_name(mode,policy),
                                   correct=hits,accuracy=hits/2,short=sum(v=='short' for v in actions.values()),
                                   long=sum(v=='long' for v in actions.values()),probes=probes,retries=retries,
                                   inputs=cost-outputs,generated=outputs,total=cost,
                                   estimate_cny=round(((cost-outputs)*pi+outputs*po)/1e6,6)))
    return gates,rounds


def development(model,records):
    reset(records)
    rows = []
    cols = list(zip(*(a.training(i,96,'continue') for i in a.dev)))
    n = len(a.dev)
    for name,hits,total in zip(('short','long','probe_continue'),cols[0::2],cols[1::2]):
        rows.append(dict(model=model,path=name,n=n,correct=sum(hits),
                         accuracy=100*sum(hits)/n,mean_tokens=sum(total)/n,
                         mean_utility=round((sum(hits)-sum(total)/1000)/n,8)))
    return rows


def followups(model,records):
    # Hold both the short response and the eligibility decision fixed. No
    # batch cap is applied in this diagnostic of the two second calls.
    reset(records)
    ids = a.test.copy()
    random.Random(7608).shuffle(ids)
    pairs = []
    counts = Counter()
    for batch in a.batches(ids):
        changes = []
        for i in batch:
            for s in range(5):
                first = a.get(i,96,s)
                if a.ok(first):
                    continue
                counts[a.app.first_state(first)] += 1
                outcomes = []
                for mode,item in [('restart',a.get(i,480,s)),('continue',a.resume(i,s))]:
                    score = a.correct(i,item)
                    outcomes.append(score)
                    counts[mode+'_hits'] += score
                    counts[mode+'_in'] += item['inputTokens']
                    counts[mode+'_out'] += item['tokens']
                changes.append(outcomes[1]-outcomes[0])
        pairs.append((sum(changes),len(changes)))
    n = sum(count for _,count in pairs)
    lo,hi = a.ci(pairs)
    return dict(model=model,observations=1000,eligible=n,
                truncated=counts['truncated'],unparsed=counts['unparsed'],
                restart_hits=counts['restart_hits'],continue_hits=counts['continue_hits'],
                restart_accuracy=round(100*counts['restart_hits']/n,4),
                continue_accuracy=round(100*counts['continue_hits']/n,4),
                delta_pp=round(100*sum(net for net,_ in pairs)/n,4),
                lo=round(lo,4),hi=round(hi,4),
                restart_in=counts['restart_in'],continue_in=counts['continue_in'],
                restart_out=counts['restart_out'],continue_out=counts['continue_out'])


def offline(tmp, export):
    with (STORE/'ledger.csv').open(encoding='utf8', newline='') as f:
        ledger = {row['model']:row for row in csv.DictReader(f)}
    usage_rows, gates, rounds, matched, dev = [], [], [], [], []
    for model in compare.MODELS:
        data = list(read_observations(model))
        usage_rows.append(usage(model,data,ledger[model]))
        for draws in (1,5):
            folder = tmp/f'{model}_{draws}draw'
            folder.mkdir()
            src = folder/'records.jsonl'
            with src.open('w',encoding='utf8') as f:
                for row in data:
                    if row['draw']<draws:
                        print(json.dumps(row),file=f)
            records = compare.read_records(src,model,draws,a)
            reset(records)
            run.evaluate(folder,draws,records)
            if draws==5:
                g,r = diagnose(model,records)
                dev.extend(development(model,records))
                matched.append(followups(model,records))
                gates.extend(g)
                rounds.extend(r)
            dest = tmp/'results'/f'{draws}draw'/model
            dest.mkdir(parents=True)
            for path in folder.glob('pilot_*.csv'):
                if export:
                    assert path.read_bytes()==(ROOT/folder.name/path.name).read_bytes(), path
                (dest/path.name).write_bytes(path.read_text(encoding='utf8').encode('utf8'))
    for filename, rows in [('usage',usage_rows),('gates',gates),('draws',rounds),('followups',matched),('development',dev)]:
        write_csv(tmp/'results'/f'{filename}.csv',rows)
    for draws in (1,5):
        compare.compare(ROOT,tmp,draws,tmp/'results'/f'{draws}draw'/'compare')
    verified = 0
    for src in sorted((tmp/'results').rglob('*.csv')):
        dst = STORE/src.relative_to(tmp/'results')
        if export:
            dst.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(src,dst)
        if not dst.exists() or dst.read_bytes()!=src.read_bytes():
            raise ValueError(f'Check failed: {dst}')
        verified += 1
    print('Verified',verified,'derived tables from the two observation files and ledger.')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O to keep verification enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',action='store_true',help='Build public data from both private native replays')
    args = parser.parse_args()
    run.setup()
    if args.export:
        export_private()
    with tempfile.TemporaryDirectory() as temp:
        offline(Path(temp),args.export)
