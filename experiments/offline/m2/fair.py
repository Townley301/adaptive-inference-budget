"""Retrospective equal generated-token ceiling. Inputs separately charged."""
from study import *
import mixed as m
def replay(groups,b,p):
    rows=[]
    for idx,g in enumerate(groups,1):
        limit=sum(U[i,b]['tokens'] for i in g)
        assert limit>=96*len(g)
        order=sorted(g);random.Random(f'4:{idx}').shuffle(order)
        order.sort(key=m.scores['route' if p=='hybrid' else p].get,reverse=True)
        first={};selected={};used=0
        def cap(n):return next(k for k in [480,384,256,160,96] if k<=n)
        for j,i in enumerate(order):
            k=cap(limit-used-96*(len(g)-1-j))
            if p=='hybrid':
                if m.short[i]>=.5:k=96
                elif m.short[i]>=.2:k=min(k,256)
            first[i]=m.get(i,k);used+=first[i]['tokens']
        if p=='hybrid':
            for i in order:
                if limit-used<160:break
                if first[i]['finish']=='length' and first[i]['answer'] is None and cap(limit-used)>first[i]['cap']:
                    selected[i]=m.get(i,cap(limit-used));used+=selected[i]['tokens']
        assert used<=limit
        a=[app.outcome(first[i],selected.get(i),D[i]['answer']) for i in g]
        rows.append((sum(z['correct'] for z in a),used,sum(z['inputTokens'] for z in a)))
    return rows
m.setup(m.test)
ids=m.test.copy();random.Random(20261214).shuffle(ids)
for b in [160,256,384]:
    gs=batches(ids)
    eligible=[g for g in gs if sum(U[i,b]['tokens'] for i in g)>=96*len(g)]
    z={'uniform':[(sum(U[i,b]['answer']==D[i]['answer'] for i in g),sum(U[i,b]['tokens'] for i in g),sum(U[i,b]['inputTokens'] for i in g)) for g in eligible]}
    for p in ['route','length','hybrid']:z[p]=replay(eligible,b,p)
    for p,rows in z.items():
        c,t,u=map(sum,zip(*rows));n=sum(map(len,eligible))
        lo,hi=ci([(a[0]-r[0],len(g)) for a,r,g in zip(rows,z['uniform'],eligible)])
        log('mixed_fair',budget=b,policy=p,n=n,excluded=len(ids)-n,correct=c,accuracy=100*c/n,generated=t,inputs=u,total=t+u,lo=lo,hi=hi)
with (out/'mixed_fair.csv').open('w',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=tables['mixed_fair'][0]);w.writeheader();w.writerows(tables['mixed_fair'])
