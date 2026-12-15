"""Two-model M4 runner. Only --live can send requests. Native run.py --replay reads these caches.
Reserve a ledger entry before every new Qwen call, including failed attempts.
"""
import argparse, concurrent.futures as futures, fcntl, json, os, shlex, sqlite3
import threading, time, urllib.error
from pathlib import Path
os.umask(0o077)
os.environ['QWEN_BASE_URL']='https://dashscope.aliyuncs.com/compatible-mode/v1'
import run, provider as api, analysis as a, app
from prompt import continuation
ROOT=Path(__file__).resolve().parent
CROSS=ROOT.parent
REPO=CROSS.parents[1]
MODELS=['qwen4-max','qwen4-35b-a3b']
HARD_LIMIT=3200
stop=threading.Event()
def load_key():
    for line in (REPO/'.env').read_text().splitlines():
        k,sep,v=line.strip().removeprefix('export ').partition('=')
        if k.strip()=='DASHSCOPE_API_KEY':
            secret,=shlex.split(v,comments=True)
            if secret:return secret
    raise RuntimeError('No configured API key')

def valid(item,model,k):
    if (item['model']!=model or item['cap']!=k or item['finish'] not in ('stop','length')
        or item['answer']!=app.extract_answer(item['text'],item['finish'])
        or not 0<item['tokens']<=k or not item['inputTokens']>0 or item['ms']<0
        or (item['usage'].get('completion_tokens_details') or {}).get('reasoning_tokens')):
        raise ValueError('Check response ID, parser, usage or thinking status')

class Trial:
    def __init__(self,model,limit):
        self.model=model
        self.limit=limit
        self.records={}
        self.lock=threading.Lock()
        self.db=sqlite3.connect(ROOT/f'{model}.sqlite3',isolation_level=None,check_same_thread=False,timeout=30)
        self.db.executescript('''
        CREATE TABLE IF NOT EXISTS calls(job TEXT,payload TEXT);
        CREATE INDEX IF NOT EXISTS lookup ON calls(job);
        CREATE TABLE IF NOT EXISTS imported(job TEXT PRIMARY KEY,from_run TEXT);
        CREATE TABLE IF NOT EXISTS attempts(rid INTEGER PRIMARY KEY,stage TEXT,status TEXT);
        ''')
        ref=CROSS/'results'
        if model==MODELS[1]:ref/=model
        cfg=json.loads((ref/'gsm/full/config.json').read_text())
        if cfg['params']!=dict(model=model,enable_thinking=False,stream=False) or cfg['system']!=api.SYSTEM:
            raise ValueError('Mismatched protocol')
        prior=api.digest([api.URL,cfg['params'],api.SYSTEM,cfg['run_id'],'max_completion_tokens-v1'])
        source=sqlite3.connect((CROSS/'runs/qwen.sqlite3').as_uri()+'?mode=ro',uri=True)
        self.db.execute('BEGIN IMMEDIATE')
        for i in a.dev:
            q=a.D[i]['question']
            for k in (96,480):
                job=(i,k,0,'solve')
                h=api.digest([i,q,k])
                hit=source.execute("SELECT payload FROM calls WHERE run=? AND job=? AND status='ok'",(prior,h)).fetchone()
                if not hit:raise RuntimeError('Missing compatible development entry')
                item=json.loads(hit[0])
                valid(item,model,k)
                ident=self.ident(job,q)
                old=self.db.execute('SELECT payload FROM calls WHERE job=? AND payload IS NOT NULL',(ident,)).fetchone()
                if old:
                    if json.loads(old[0])!=item:raise ValueError('Conflicting development response')
                else:
                    self.db.execute('INSERT INTO calls VALUES(?,?)',(ident,hit[0]))
                    self.db.execute('INSERT INTO imported VALUES(?,?)',(ident,cfg['run_id']))
                self.records[job]=item
        self.db.commit()
        source.close()
        if self.db.execute('SELECT COUNT(*) FROM imported').fetchone()[0]!=400:raise RuntimeError('Development cache mismatch')
        print(model,'reused 400 development candidates, continuation needed:',sum(not a.ok(self.records[i,96,0,'solve']) for i in a.dev),'attempts',self.count(),flush=True)

    def count(self):
        return self.db.execute('SELECT COUNT(*) FROM calls').fetchone()[0]-400

    def ident(self,job,q):
        return api.digest([self.model,api.URL,api.SYSTEM,job,q,'thinking-off-v1'])

    def worker(self,job):
        i,k,s,stage=job
        q=a.D[i]['question']
        if stage=='resume':
            initial=self.records[i,96,s,'solve']
            assert not a.ok(initial)
            q=continuation(q,initial['text'])
        ident=self.ident(job,q)
        with self.lock:
            hit=self.db.execute('SELECT payload FROM calls WHERE job=? AND payload IS NOT NULL',(ident,)).fetchone()
            if hit:
                value=json.loads(hit[0])
                valid(value,self.model,k)
                self.records[job]=value
                return
        for t in range(3):
            with self.lock:
                if stop.is_set():return
                self.db.execute('BEGIN IMMEDIATE')
                if self.count()>=self.limit:
                    self.db.rollback()
                    stop.set()
                    raise RuntimeError('Authorized limit reached')
                rid=self.db.execute('INSERT INTO calls VALUES(?,NULL)',(ident,)).lastrowid
                self.db.execute('INSERT INTO attempts VALUES(?,?,?)',(rid,stage,'pending'))
                self.db.commit()
            try:
                value=api.request(KEY,q,k,self.model)
                valid(value,self.model,k)
            except Exception as e:
                http=isinstance(e,urllib.error.HTTPError)
                status=str(e.code) if http else type(e).__name__
                transient=e.code in (429,500,502,503,504) if http else isinstance(e,OSError)
                with self.lock:
                    print(self.model,job,status,flush=True)
                    self.db.execute('UPDATE attempts SET status=? WHERE rid=?',(status,rid))
                    if not transient or t==2:
                        stop.set()
                        raise RuntimeError(f'{self.model} {job} {status}') from None
                time.sleep(2**(t+1))
            else:
                with self.lock:
                    self.db.execute('BEGIN IMMEDIATE')
                    self.db.execute('UPDATE calls SET payload=? WHERE rowid=?',(json.dumps(value),rid))
                    self.db.execute("UPDATE attempts SET status='ok' WHERE rid=?",(rid,))
                    self.db.commit()
                    self.records[job]=value
                    if len(self.records)%250==0:print(time.strftime('%T'),self.model,stage,'valid including imported',len(self.records),'new attempts',self.count(),flush=True)
                return

    def batch(self,jobs,threads):
        todo=[job for job in jobs if job not in self.records]
        assert len(set(todo))==len(todo)
        with futures.ThreadPoolExecutor(max_workers=threads) as pool:
            list(pool.map(self.worker,todo))
        if stop.is_set():raise RuntimeError('Other worker stopped')
        assert all(j in self.records for j in jobs)
        print(time.strftime('%T'),self.model,'stage complete',len(jobs),'total attempts',self.count(),flush=True)

    def run(self,draws,pilot,threads):
        warm=[i for family in ('gsm8k-','new:') for i in [i for i in a.test if i.startswith(family)][:3]]
        assert len(warm)==6
        self.batch([(i,k,0,'solve') for i in warm for k in (96,480)],3)
        first=[self.records[i,96,0,'solve'] for i in warm]
        assert any(a.ok(self.records[i,480,0,'solve']) for i in warm)
        resume=[(i,480,0,'resume') for i in warm if not a.ok(self.records[i,96,0,'solve'])]
        self.batch(resume,3)
        print(self.model,'pilot 12, short parsed',sum(map(a.ok,first)),'continuations',len(resume),'returned models',set(item['model'] for item in self.records.values()),flush=True)
        if pilot:return
        for s in range(draws):
            pairs=[(i,s) for i in a.test]
            if not s:pairs=[(i,0) for i in a.dev]+pairs
            self.batch([(i,k,t,'solve') for i,t in pairs for k in (96,480)],threads)
            extra=[(i,480,t,'resume') for i,t in pairs if not a.ok(self.records[i,96,t,'solve'])]
            self.batch(extra,threads)
            print(self.model,'draw',s+1,'records',len(self.records),'new attempts',self.count(),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--live',action='store_true')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--workers',type=int,choices=range(1,21),default=18)
    parser.add_argument('--draws',type=int,choices=(1,5),default=5)
    parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args()
    (ROOT/'runs').mkdir(exist_ok=True)
    guard=(ROOT/'runs/acquire.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run.setup()
    if args.live and not 0<args.limit<=HARD_LIMIT:raise SystemExit('Provide an approved per-model attempt limit')
    trials=[Trial(m,args.limit) for m in MODELS]
    if args.live:
        KEY=load_key()
        with futures.ThreadPoolExecutor(max_workers=2) as pool:
            tasks=[pool.submit(x.run,args.draws,args.pilot,args.workers) for x in trials]
            for task in tasks:task.result()
    for x in trials:x.db.close()
