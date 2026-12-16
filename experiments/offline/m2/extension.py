"""Follow-up DeepSeek study. Only --live permits cache misses."""
from study import *
import mixed as m
from priority import predict_binary
import time,fcntl,threading,concurrent.futures as cf
from types import SimpleNamespace
from collections import Counter
work=out/'runs'
live='--live' in sys.argv
def load(p):return list(map(json.loads,p.read_text().splitlines()))
def norm(q):return ' '.join(q.casefold().split())
gsm=load(work/'holdout1000.jsonl')
old={norm(a['question']) for a in list(D.values())+load(work/'fresh.jsonl')}
assert len(gsm)==1000
def prepare():
    import duckdb
    p=root.parent/'tmp/hard.parquet' # DigitalLearningGmbH/MATH-lighteval test
    print(hashlib.sha256(p.read_bytes()).hexdigest())
    seen=old|{norm(a['question']) for a in gsm}|{norm(a.get('question',a.get('problem'))) for a in load(src/'data/math500.jsonl')}
    pool=[]
    for q,level,sol in duckdb.execute('select problem,level,solution from read_parquet(?) order by problem',[str(p)]).fetchall():
        q=q.strip();ans=re.findall(r'\\boxed\{(-?\d+)\}',sol)
        if level not in ('Level 4','Level 5') or len(ans)!=1 or sol.count('\\boxed')!=1 or norm(q) in seen or '[asy]' in q:continue
        seen.add(norm(q));pool.append(dict(id='new:'+hashlib.sha256(q.encode()).hexdigest()[:16],question=q,answer=int(ans[0]),level=int(level[-1])))
    hard=random.Random(7608).sample(pool,200)
    (work/'hard200.jsonl').write_text(''.join(json.dumps(a)+'\n' for a in hard))
    print(len(pool),Counter(a['level'] for a in hard))

def collect(items):
    assert len(set(a['id'] for a in items))==len(items)==len({norm(a['question']) for a in items})
    assert not old.intersection(norm(a['question']) for a in items)
    assert not D.keys()&{a['id'] for a in items}
    for a in items:D[a['id']]=a
    ids=[a['id'] for a in items]
    jobs=[(i,k,s) for i in ids for k in (96,256,480) for s in range(5 if i in ids[:40] else 1)]
    with cf.ThreadPoolExecutor(8) as ex:
        for j in range(0,len(jobs),40):list(ex.map(lambda args:call(*args),jobs[j:j+40]))
    return ids

mutex=threading.Lock()
def start():
    global db,cfg,lock
    lock=(work/'extension.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    db=sqlite3.connect(work/'extension.sqlite3',check_same_thread=False)
    db.execute('create table if not exists calls (q,cap,sample,hash,response)')
    db.execute('create index if not exists lookup on calls(q,cap,sample)')
    if live:cfg=SimpleNamespace(model='deepseek-flash',key=__import__('os').environ['DEEPSEEK_API_KEY'].strip())
def call(i,k,s=0):
    for attempt in range(4):
        try:return request(i,k,s)
        except RuntimeError as err:
            if attempt==3 or not re.search('HTTP (429|5..)|超时',str(err)):raise
            time.sleep(2**(attempt+1))

def request(i,k,s):
    q=D[i]['question'];h=hashlib.sha256(q.encode()).hexdigest()
    with mutex:
        row=db.execute('select hash,response from calls where q=? and cap=? and sample=? and response is not null',(i,k,s)).fetchone()
        if row:
            assert row[0]==h
            return json.loads(row[1])
        if not live:raise KeyError((i,k,s))
        n,b=db.execute('select count(*),coalesce(sum(cap),0) from calls').fetchone()
        if n>=5200 or b+k>1500000:raise RuntimeError('quota')
        with db:r=db.execute('insert into calls values(?,?,?,?,null)',(i,k,s,h)).lastrowid
    a=app.answer_question((i,'','',q,None),k,cfg)
    with mutex,db:db.execute('update calls set response=? where rowid=?',(json.dumps(a),r))
    return a

if __name__=='__main__':
    if '--prepare' in sys.argv:prepare()
    if '--collect' in sys.argv:
        start();collect(load(work/'hard200.jsonl')+gsm)
        print(db.execute('select count(*),count(response),sum(cap) from calls').fetchone())
