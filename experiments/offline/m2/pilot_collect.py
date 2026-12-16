"""M4 follow-up. Explicit --live only. Cache scoped to question, prompt, cap and sample."""
import concurrent.futures as cf
import fcntl,hashlib,json,random,re,sqlite3,sys,threading,time
from types import SimpleNamespace
from study import D,sets,root,out,app

work=out/'runs'
source=root.parent/'tmp'
live='--live' in sys.argv
curve=[64,96,128,160,256,384,512,768,1024]
probes=[32,48,64,96,128,160]
def read(p):return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
def prepare():
    import duckdb
    rows=duckdb.execute('select problem,answer from read_parquet(?) order by id',[str(source/'aime24.parquet')]).fetchall()
    assert len(rows)==30
    for file in ('aime25a.jsonl','aime25b.jsonl'):
        part=read(source/file);assert len(part)==15
        rows.extend((r['question'],r['answer']) for r in part)
    assert len(set(q.strip() for q,a in rows))==60
    items=[dict(id=f'aime{24+i//30}-{i%30+1:02}',question=q.strip(),answer=int(str(a).removesuffix(r'^\circ'))) for i,(q,a) in enumerate(rows)]
    assert all(0<=r['answer']<1000 for r in items)
    (work/'pilot_aime.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in items))

def setup():
    global db,cfg,lock,attempts,reserved,dev,hard,gsm,test,aime
    rng=random.Random(7608)
    dev=sum([rng.sample(p['dev'],100) for p in sets.values()],[])
    def add(rows):
        ids=[]
        for a in rows:
            i=a['id'];assert i not in D
            D[i]=a;ids.append(i)
        return ids
    hard=add(rng.sample(read(work/'hard200.jsonl'),100));gsm=add(rng.sample(read(work/'holdout1000.jsonl'),100))
    test=hard+gsm;aime=add(read(work/'pilot_aime.jsonl'))
    assert len({' '.join(D[i]['question'].lower().split()) for i in dev+test+aime})==460
    if (work/'NUMERIC').exists():
        import gzip
        with gzip.open(work/'pilot.json.gz') as f:
            db={(i,k,s,stage):a for i,k,s,stage,a in json.load(f)}
        return
    dbpath=work/'pilot4.sqlite3'
    if live:
        lock=(work/'pilot4.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=SimpleNamespace(model='deepseek-flash',key=__import__('os').environ['DEEPSEEK_API_KEY'].strip())
        if not cfg.key or not cfg.key.isascii() or any(ch.isspace() for ch in cfg.key):raise SystemExit('Invalid key file')
        db=sqlite3.connect(dbpath,check_same_thread=False)
        db.execute('create table if not exists calls(job text,stage text,cap integer,response text)')
        db.execute('create index if not exists by_job on calls(job)')
    else:db=sqlite3.connect(dbpath.resolve().as_uri()+'?mode=ro',uri=True,check_same_thread=False)
    attempts,reserved=db.execute('select count(*),coalesce(sum(cap),0) from calls').fetchone()

mutex=threading.Lock()
def get(i,k,s=0,stage='solve',prompt=None):
    global attempts,reserved
    if isinstance(db,dict):return db[i,k,s,stage]
    q=prompt or D[i]['question']
    job=hashlib.sha256(json.dumps([i,k,s,stage,q,'deepseek-flash-v1']).encode()).hexdigest()
    with mutex:
        hit=db.execute('select response from calls where job=? and response is not null',(job,)).fetchone()
    if hit:return json.loads(hit[0])
    if not live:raise KeyError((i,k,s,stage))
    for retry in range(5):
        with mutex,db:
            if attempts>=18000 or reserved+k>7000000:raise RuntimeError('pilot quota reached')
            attempts+=1;reserved+=k
            rid=db.execute('insert into calls values(?,?,?,null)',(job,stage,k)).lastrowid
        try:
            a=app.answer_question((i,'','',q,None),k,cfg) if stage not in ('rewrite','verify') else text_call(q,k,stage)
        except RuntimeError as err:
            if retry==4 or not re.search('HTTP (429|5..)|超时|temporary',str(err)):raise
            time.sleep(2**(retry+1));continue
        with mutex,db:db.execute('update calls set response=? where rowid=?',(json.dumps(a),rid))
        return a

def text_call(q,k,stage):
    from urllib.request import Request,build_opener
    from urllib.error import HTTPError,URLError
    body=dict(model=cfg.model,thinking={'type':'disabled'},max_tokens=k,messages=[{'role':'user','content':q}])
    req=Request(app.DEEPSEEK_URL,data=json.dumps(body).encode(),headers={'Content-Type':'application/json','Authorization':'Bearer '+cfg.key})
    try:
        with build_opener(app.NoRedirect()).open(req,timeout=90) as res:a=json.load(res)
    except HTTPError as err:raise RuntimeError(f'{stage} HTTP {err.code}') from None
    except (URLError,TimeoutError,ValueError):raise RuntimeError('temporary network error') from None
    c=a['choices'][0];u=a['usage'];assert 0<u['completion_tokens']<=k
    return dict(text=c['message']['content'].strip(),tokens=u['completion_tokens'],inputTokens=u['prompt_tokens'],finish=c['finish_reason'])

def resume(i,s=0):
    a=get(i,96,s)
    if app.first_state(a)=='parsed':return None
    if 'text' not in a:return get(i,480,s,'resume')
    q=f"Original problem:\n{D[i]['question']}\n\nYour previous partial work, cut off by the generation limit:\n{a['text']}\n\nContinue from the useful work above. Correct mistakes if needed. Do not repeat completed steps. End with FINAL: followed by the integer answer."
    return get(i,480,s,'resume',q)

def batch(jobs):
    with cf.ThreadPoolExecutor(10) as ex:
        for j in range(0,len(jobs),80):
            list(ex.map(lambda args:get(*args),jobs[j:j+80]))

def core():
    batch([(i,k) for i in dev+test for k in probes+[480]])
    batch([(i,k,s) for s in range(5) for i in test for k in curve+[480] if s or k not in probes+[480]])
    with cf.ThreadPoolExecutor(10) as ex:
        list(ex.map(lambda t:resume(*t),[(i,0) for i in dev]+[(i,s) for i in test for s in range(5)]))
    batch([(i,k,s) for s in range(3) for i in aime for k in [96,256,480,1024,2048]])

if __name__=='__main__':
    if '--prepare' in sys.argv:prepare()
    if '--core' in sys.argv:
        setup();core();print('Core finished',attempts,reserved)
