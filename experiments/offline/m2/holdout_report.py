"""Read-only holdout replay. Never import credentials or send requests."""
import csv,json,sqlite3,statistics
import mixed as m
from study import D,batches,ci,out
from priority import predict_binary,replay
from validation import validate,work

def main():
    items=list(map(json.loads,(work/'fresh.jsonl').read_text().splitlines()))
    ids=[a['id'] for a in items]
    normalize=lambda a:' '.join(a['question'].casefold().split())
    assert len(set(ids))==len(set(map(normalize,items)))==100
    assert not set(map(normalize,items))&set(map(normalize,D.values()))
    with sqlite3.connect((work/'fresh.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        calls=db.execute('select q,cap,response from calls').fetchall()
    cache={(i,k):json.loads(r) for i,k,r in calls if r}
    assert len(cache)==sum(bool(r) for _,_,r in calls)
    assert len(calls)<=400 and sum(k for _,k,_ in calls)<=121600
    get=lambda i,k:cache[i,k]
    report=validate(items,get)
    import hashlib
    assert hashlib.sha256(json.dumps(report,sort_keys=True).encode()).hexdigest()=='140ba95cd465039fbb9dba97e3c5c676fe353e661b2cb9a1f8003d91a1ed7fcd'
    groups=batches(ids)
    results={}
    for p in report:
        z=m.run(groups,256,p,256,fetch=get)
        results[p]=[(sum(a[0] for a in g.values()),sum(a[1]+a[2] for a in g.values()),sum(a[3] for a in g.values())) for g in z]
    # Extra binary-action comparisons require no new calls.
    for i in ids:
        assert len({get(i,k)['inputTokens'] for k in (96,256,480)})==1
    gain,_=m.route_scores(ids)
    # Use development-set gain without cost normalization as a second ranking.
    scores=predict_binary(m.dev,ids)
    assert scores['route2']==gain
    for p in ('gain2','route2'):
        results[p]=[replay(g,j,256,'fixed',p,scores) for j,g in enumerate(groups,1)]
    rows=[]
    for p,z in results.items():
        c,t,r=map(sum,zip(*z))
        lo,hi=ci([(a[0]-b[0],len(g)) for g,a,b in zip(groups,z,results['uniform'])])
        rows.append(dict(policy=p,correct=c,total_tokens=t,calls=r,delta_pp=c-report['uniform']['correct'],lo=lo,hi=hi))
    with (out/'holdout_report.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print('Attempts:',len(calls),'completed:',len(cache),'input:',sum(a['inputTokens'] for a in cache.values()),'output:',sum(a['tokens'] for a in cache.values()),'median request ms:',statistics.median(a['ms'] for a in cache.values()))
    print((out/'holdout_report.csv').read_text())

if __name__=='__main__':main()
