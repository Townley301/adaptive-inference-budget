"""Expand numeric snapshots into local replay inputs. Never call a model."""
from pathlib import Path
import gzip, hashlib, json, sqlite3

root = Path(__file__).resolve().parents[1]
offline = root / 'experiments/offline'
work = offline / 'm2/runs'
old = offline / 'reference/runs'

def read(name):
    with gzip.open(offline / 'observations' / (name + '.json.gz')) as f:
        return json.load(f)

def unpack(values, cap):
    if values is None:
        return None
    names = 'answer finish inputTokens tokens ms chars newlines equals'.split()
    return dict(zip(names, values), cap=cap)

def encode(values, cap):
    return json.dumps(unpack(values, cap)) if values else None

def database(folder, name, schema, rows):
    path = folder / (name + '.sqlite3')
    if path.exists():
        raise FileExistsError(path)
    db = sqlite3.connect(path)
    with db:
        db.execute('CREATE TABLE ' + schema)
        sql = 'INSERT INTO ' + schema.split('(')[0] + ' VALUES (' + ','.join('?' * len(rows[0])) + ')'
        db.executemany(sql, rows)
    db.close()

def main():
    if work.exists() or old.exists():
        raise SystemExit('Replay folders already exist. Use a clean checkout to rebuild.')
    for folder in (work, old):
        folder.mkdir(parents=True)
        (folder / 'NUMERIC').touch()
    for name in ('shared', 'math-integer'):
        meta, samples = read(name)
        for folder, result in meta.items():
            (old / folder).mkdir()
            (old / folder / 'results.json').write_text(json.dumps(result))
        c = next(iter(meta.values()))['config']
        data = {r['id']:r['question'].strip() for r in map(json.loads,(root/c['dataset']).read_text().splitlines())}
        prefix = [c[k] for k in ('request_protocol_sha256','model','sample_id')]
        rows = [(json.dumps(prefix + [stage,k,i,data[i]],ensure_ascii=False),encode(a,k)) for i,stage,k,a in samples]
        database(old,name,'attempts(key text primary key,payload text)',rows)

    # Public questions for the shared subset. Elsewhere the ID indexes features only.
    shared = json.loads((root/'experiments/cross_model/m4_continue/questions.json').read_text())
    items = {r['id']:r for r in shared['test']}
    for name, records in read('items').items():
        with (work/(name+'.jsonl')).open('w') as f:
            for i, gold, n, d, op, digest in records:
                if i in items:
                    assert hashlib.sha256(items[i]['question'].encode()).hexdigest()==digest
                    assert items[i]['answer']==gold
                else:
                    items[i] = dict(id=i,answer=gold,question=i)
                items[i]['features'] = [n,d,op]
                print(json.dumps(items[i]),file=f)
    rows = [(i,k,s,hashlib.sha256(items[i]['question'].encode()).hexdigest(),encode(a,k))
            for i,k,s,a in read('extension')]
    database(work,'extension','calls(q,cap,sample,hash,response)',rows)
    database(work,'fresh','calls(q,cap,sample,response)',[(i,k,s,encode(a,k)) for i,k,s,a in read('fresh')])
    with gzip.open(work/'pilot.json.gz','wt') as f:
        json.dump([[i,k,s,stage,unpack(a,k)] for i,k,s,stage,a in read('pilot')],f)
    print('Numeric replay inputs ready.')

if __name__ == '__main__':
    main()
