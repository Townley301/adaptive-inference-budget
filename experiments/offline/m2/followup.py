"""Held-out evaluation. Run after extension.py --collect. Default: offline only."""
import extension as e
from study import *
from extension import call,load,work,gsm,cf,Counter,m,time
from priority import predict_binary,replay

def save(name,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

def features(ids,s):
    for i in ids:
        F[i],U[i,256],R[i]=[call(i,k,s) for k in (96,256,480)]
        t=F[i];S[i]=app.first_state(F[i])
        X[i]=m.qx(i)+[math.log1p(v) for v in (F[i]['tokens'],*response_counts(t),int(F[i]['answer'] is not None))]

def evaluate(ids,s,name):
    features(ids,s);gs=batches(ids);m.setup(ids)
    binary=predict_binary(m.dev,ids)
    scores={**binary,'m2':train(m.dev,ids,False)[0]['m2']}
    def fetch(i,k):return call(i,k,s)
    results={}
    for p in ['uniform','route','length','question','first','random','trunc','question_k','first_k']:
        z=m.run(gs,256,p,256,fetch=fetch)
        results[p]=[(sum(a[0] for a in g.values()),sum(a[1]+a[2] for a in g.values()),sum(a[3] for a in g.values())) for g in z]
    for p in scores:results[p]=[replay(g,j,256,'fixed',p,scores) for j,g in enumerate(gs,1)]
    if name!='repeat':
        eligible=[(j,g) for j,g in enumerate(gs,1) if sum(U[i,256]['tokens'] for i in g)>=96*len(g)]
        n=sum(len(g) for _,g in eligible)
        matched={**scores,'route':binary['route2'],'length':m.scores['length']}
        for p in ['uniform',*matched]:
            rows=[replay(g,j,256,'matched',p,matched,fetch) for j,g in eligible]
            if p=='uniform':base=rows
            assert all(a[1]<=b[1] for a,b in zip(rows,base))
            if n:
                c,t,r=map(sum,zip(*rows))
                lo,hi=ci([(a[0]-b[0],len(g)) for a,b,(_,g) in zip(rows,base,eligible)])
                log('matched_new',dataset=name,policy=p,n=n,excluded=len(ids)-n,accuracy=100*c/n,tokens=t,calls=r,lo=lo,hi=hi)
        if name=='hard':
            for p,z in results.items():
                c,t,r=map(sum,zip(*z[:5]));log('subset100',policy=p,correct=c,tokens=t,calls=r)
    assert [a[2] for a in results['first_k']]==[a[2] for a in results['question_k']]
    for p,z in results.items():
        c,t,r=map(sum,zip(*z));ref='question_k' if p=='first_k' else 'uniform'
        diff=[(a[0]-b[0],len(g)) for g,a,b in zip(gs,z,results[ref])];lo,hi=ci(diff)
        log('followup',dataset=name,sample=s,policy=p,correct=c,n=len(ids),accuracy=100*c/len(ids),tokens=t,calls=r,ref=ref,delta=100*sum(a for a,b in diff)/len(ids),lo=lo,hi=hi)
    for p,ref in [('route','gain2'),('route','length'),('route2','gain2')]:
        d=[(a[0]-b[0],len(g)) for g,a,b in zip(gs,results[p],results[ref])];lo,hi=ci(d)
        log('paired',dataset=name,sample=s,policy=p,ref=ref,delta=100*sum(a for a,b in d)/len(ids),lo=lo,hi=hi)

def vote(rows):
    counts=Counter(a['answer'] for a in rows if a['answer'] is not None)
    return counts.most_common(1)[0] if counts else (None,0)

def bandit(ids):
    # Zuo & Zhu §3.3 SC elimination, K=2, strict majority, 3n calls per batch.
    def sample(i,j):return call(i,256,j)
    with cf.ThreadPoolExecutor(8) as ex:list(ex.map(lambda i:[sample(i,j) for j in range(3)],ids))
    for p in ['one','fixed3','eliminate']:
        for idx,g in enumerate(batches(ids),1):
            order=sorted(g);random.Random(f'4:{idx}').shuffle(order)
            rows={i:[] for i in g};remaining=len(g)*(1 if p=='one' else 3)
            active=order
            while active and remaining:
                for i in active:
                    k=min(remaining,2 if p=='eliminate' else 3 if p=='fixed3' else 1)
                    for _ in range(k):rows[i].append(sample(i,len(rows[i])))
                    remaining-=k
                active=[i for i in active if 2*vote(rows[i])[1]<=len(rows[i])]
            a=[v for vs in rows.values() for v in vs]
            log('bandit',policy=p,batch=idx,correct=sum(vote(rows[i])[0]==D[i]['answer'] for i in g),calls=len(a),tokens=sum(v['tokens']+v['inputTokens'] for v in a),coverage=sum(any(v['answer']==D[i]['answer'] for v in rows[i]) for i in g))

def latency(ids):
    # Separate, serial requests; rotate ordering. Never report cache reads as latency.
    rows=[];policies=['uniform','route','first']
    for j,g in enumerate(batches(ids)):
        for p in policies[j:]+policies[:j]:
            sample='wall-'+p
            if e.db.execute('select count(*) from calls where sample=? and q in ('+','.join('?' for i in g)+')',[sample]+g).fetchone()[0]:continue
            start=time.monotonic()
            def fetch(i,k):return call(i,k,sample)
            if p=='uniform':
                for i in g:U[i,256]=fetch(i,256)
            if p=='first':
                for i in g:F[i]=fetch(i,96);S[i]=app.first_state(F[i])
                m.scores={'first':m.ridge(g,True)}
            if p=='route':m.scores={'route':m.route_scores(g)[0]}
            z=m.run([g],256,p,256,fetch=fetch)[0]
            elapsed=time.monotonic()-start
            rows.append(dict(batch=j,policy=p,seconds=round(elapsed,3),calls=sum(a[3] for a in z.values()),correct=sum(a[0] for a in z.values())))
            with (work/'wall.jsonl').open('a') as f:f.write(json.dumps(rows[-1])+'\n')
    save('wall',load(work/'wall.jsonl'))

if __name__=='__main__':
    e.start();ids=e.collect(load(work/'hard200.jsonl')+gsm)
    evaluate(ids[:200],0,'hard');evaluate(ids[200:],0,'gsm')
    for s in range(5):evaluate(ids[:40],s,'repeat')
    for name,rows in tables.items():save(name,rows)
    bandit(ids[:100]);save('bandit',tables['bandit'])
    if e.live:latency(ids[100:160])
    print(e.db.execute("select count(*),count(response),sum(json_extract(response,'$.inputTokens')),sum(json_extract(response,'$.tokens')) from calls").fetchone())
