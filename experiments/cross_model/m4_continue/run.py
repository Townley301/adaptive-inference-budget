import argparse, json, os, random, sqlite3, threading, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
import analysis as a
import provider as api
from prompt import continuation

ROOT = Path(__file__).resolve().parent

def setup():
    data = json.loads((ROOT/'questions.json').read_text(encoding='utf8'))
    a.dev, a.test = ([r['id'] for r in data[s]] for s in ('dev','test'))
    a.D = {r['id']:r for split in data.values() for r in split}
    assert len(a.D)==400 and len(a.dev)==len(a.test)==200

def evaluate(dest, draws, records):
    a.out = dest
    a.get = lambda i,k,s=0: records[i,k,s,'solve']
    a.resume = lambda i,s=0: records[i,480,s,'resume']
    ids = a.test.copy()
    random.Random(7608).shuffle(ids)
    a.allocation(ids,'mixed' if draws==1 else 'repeat',draws,[96])
    a.save()
    a.costs(draws)
    a.save()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',choices=['qwen4-35b-a3b','qwen4-max'],default='qwen4-35b-a3b')
    parser.add_argument('--draws',type=int,choices=[1,5],default=1)
    parser.add_argument('--workers',type=int,choices=[1,2,3,4,5,6],default=3)
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--max-calls',type=int)
    args=parser.parse_args()
    setup()
    model=args.model
    n=200*(1+args.draws)
    limit=args.max_calls or 3*n
    print(model, 'draws:',args.draws,'logical calls:',2*n,'to',3*n,'attempt limit:',limit)
    if not (args.live or args.replay):return
    if args.live and args.replay:parser.error('Choose live or replay')
    url=urlsplit(api.URL)
    if url.scheme!='https' or not url.hostname or url.username or url.password or url.query or url.fragment:
        parser.error('Check QWEN_BASE_URL')
    key=os.getenv('DASHSCOPE_API_KEY')
    if args.live and not key:parser.error('Set DASHSCOPE_API_KEY')
    dest=ROOT/f'{model}_{args.draws}draw'
    dest.mkdir(exist_ok=True)
    db=sqlite3.connect(ROOT/f'{model}.sqlite3',check_same_thread=False,isolation_level=None)
    db.execute('CREATE TABLE IF NOT EXISTS calls(job TEXT, payload TEXT)')
    db.execute('CREATE INDEX IF NOT EXISTS lookup ON calls(job)')
    lock=threading.Lock()
    records={}
    def worker(job):
        i,k,s,stage=job
        q=a.D[i]['question']
        if stage=='resume':q=continuation(q,records[i,96,s,'solve']['text'])
        ident=api.digest([model,api.URL,api.SYSTEM,job,q,'thinking-off-v1'])
        with lock:
            hit=db.execute('SELECT payload FROM calls WHERE job=? AND payload IS NOT NULL',(ident,)).fetchone()
            if hit:return json.loads(hit[0])
            if args.replay:raise SystemExit(f'Missing cache: {job}')
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT COUNT(*) FROM calls').fetchone()[0]>=limit:
                db.rollback()
                raise SystemExit('Attempt limit reached. Check quota before raising --max-calls.')
            rid=db.execute('INSERT INTO calls VALUES(?,NULL)',(ident,)).lastrowid
            db.commit()
        try:
            item=api.request(key,q,k,model)
        except HTTPError as e:
            raise SystemExit(f'HTTP {e.code}; check model, key and quota. Rerun to resume.') from None
        if not item['model'].lower().startswith(model):raise SystemExit('Unexpected model: '+item['model'])
        with lock:db.execute('UPDATE calls SET payload=? WHERE rowid=?',(json.dumps(item),rid))
        return item
    pairs=[(i,0) for i in a.dev]+[(i,s) for s in range(args.draws) for i in a.test]
    with ThreadPoolExecutor(args.workers) as pool:
        for stage in ['solve','resume']:
            jobs=([(i,k,s,stage) for i,s in pairs for k in (96,480)] if stage=='solve' else
                  [(i,480,s,stage) for i,s in pairs if not a.ok(records[i,96,s,'solve'])])
            for j in range(0,len(jobs),args.workers):
                chunk=jobs[j:j+args.workers]
                records.update(zip(chunk,pool.map(worker,chunk)))
                if j%60==0:print(stage,j+len(chunk),'/',len(jobs),flush=True)
    db.close()
    if len({r['model'] for r in records.values()})!=1:raise SystemExit('Returned model changed; inspect cache')
    with (dest/'records.jsonl').open('w',encoding='utf8') as f:
        for (i,k,s,stage),r in records.items():
            print(json.dumps(dict(id=i,draw=s,stage=stage,**r)),file=f)
    evaluate(dest,args.draws,records)
    archive=dest.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['records.jsonl','pilot_allocation.csv','pilot_cost.csv']:
            if (dest/name).exists():z.write(dest/name,name)
    print('Send back:',archive)

if __name__=='__main__':main()
