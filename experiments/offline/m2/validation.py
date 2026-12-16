"""Exercise full holdout scoring on cached examples or launch the approved GSM8K protocol."""
from study import *
import mixed
from types import SimpleNamespace
import socket,fcntl
work=out/'runs'
def validate(items,call):
    ids=[a['id'] for a in items]
    for a in items:
        i=a['id'];D[i]=a
        F[i]=call(i,96);U[i,256]=call(i,256);R[i]=call(i,480)
        S[i]=app.first_state(F[i])
    mixed.setup(ids)
    gs=batches(ids)
    rows={}
    for p in ['uniform','route','hybrid','first','question','trunc','random']:
        z=mixed.run(gs,256,p,256,fetch=call)
        rows[p]=dict(zip(['correct','generated','inputs','calls','fixes','regressions','sum_ms'],map(sum,zip(*(v for g in z for v in g.values())))))
    return rows
def main():
    if '--live' not in sys.argv:
        # Validate accounting and policy execution with real local attempts, never score new items.
        ids=mixed.test.copy();random.Random(20261214).shuffle(ids)
        z=validate([D[i] for i in ids],mixed.get)
        for row in csv.DictReader((out/'mixed.csv').open()):
            if row['group']=='all' and row['budget']=='256' and row['mode']=='fixed' and row['policy'] in z:
                assert all(int(row[k])==z[row['policy']][k] for k in ['correct','generated','inputs','calls'])
        print('Offline validation passed for seven policies')
        return
    path=work/'fresh.jsonl'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='7d0a18e9baff08aa7d30be0f4bfddc0c8f5e37b57ba1567fc30e716545ef3d37'
    items=list(map(json.loads,path.read_text().splitlines()))
    assert len(items)==100 and not set(a['id'] for a in items)&D.keys()
    lock=(work/'fresh.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:socket.getaddrinfo('api.deepseek.com',443)
    except socket.gaierror:sys.exit('DNS unavailable. No request sent.')
    key=__import__('os').environ['DEEPSEEK_API_KEY'].strip()
    if not key or not key.isascii() or any(ch.isspace() for ch in key):
        sys.exit('Enter a single DeepSeek API key in DEEPSEEK_API_KEY first.')
    cfg=SimpleNamespace(model='deepseek-flash',key=key)
    db=sqlite3.connect(work/'fresh.sqlite3')
    db.execute('create table if not exists calls(q text,stage text,cap integer,response text)')
    def call(i,cap):
        stage={96:'first',256:'uniform'}.get(cap,'retry')
        hit=db.execute('select response from calls where q=? and stage=? and cap=? and response is not null',(i,stage,cap)).fetchone()
        if hit:return json.loads(hit[0])
        count,spent=db.execute('select count(*),coalesce(sum(cap),0) from calls').fetchone()
        if count>=400 or spent+cap>121600:raise RuntimeError('Hard quota reached')
        with db:row=db.execute('insert into calls values(?,?,?,null)',(i,stage,cap)).lastrowid
        a=app.answer_question((i,'','',D[i]['question'],None),cap,cfg)
        with db:db.execute('update calls set response=? where rowid=?',(json.dumps(a),row))
        return a
    report=validate(items,call)
    (out/'validation_results.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
