"""Choose policy per task and budget using only calibration queries, then evaluate."""
from study import *
def rank(dev,ids):
    sd=[st.pstdev(col) or 1 for col in zip(*(X[j][:3] for j in dev))]
    def estimate(i):
        near=sorted(dev,key=lambda j:sum(((X[i][k]-X[j][k])/sd[k])**2 for k in range(3)))[:30]
        gain=sum(int(R[j]['answer']==D[j]['answer'])-int(F[j]['answer']==D[j]['answer']) for j in near)
        cost=sum(R[j]['tokens']-F[j]['tokens'] for j in near)
        return gain/max(1,cost)
    return {i:estimate(i) for i in ids}
def evaluate(groups,policy):
    rows=[]
    for idx,g in enumerate(groups,1):
        order=sorted(g);random.Random(f'4:{idx}').shuffle(order)
        if policy=='route':order.sort(key=score.get,reverse=True)
        if policy=='short':order.sort(key=lambda i:X[i][0])
        used=inputs=correct=0
        for j,i in enumerate(order):
            remaining=per*len(g)-used-96*(len(g)-1-j)
            cap=b if policy=='uniform' else next(k for k in (480,384,256,160,96) if k<=remaining)
            a=F[i] if cap==96 else R[i] if cap==480 else U[i,cap]
            correct+=a['answer']==D[i]['answer']
            used+=a['tokens'];inputs+=a['inputTokens']
        assert used<=(b if policy=='uniform' else per)*len(g)
        rows.append((correct,inputs+used,len(g)))
    return rows
def rep(ids,p,seed):
    x=ids.copy();random.Random(seed).shuffle(x)
    return sum(a for a,_,_ in evaluate(batches(x),p))
for name,part in sets.items():
    cal=sum(part['calibration'],[]);test=sum(part['test'],[])
    score=rank(part['dev'],cal+test)
    for b in [160,256,384]:
        per=max(96,int(st.mean(U[i,b]['tokens'] for i in cal)))
        u=sum(a for a,_,_ in evaluate(part['calibration'],'uniform'))
        vals=[rep(cal,'route',seed) for seed in range(100)]
        pick='route' if st.mean(vals)>u else 'uniform'
        log('hybrid_choice',dataset=name,budget=b,route_cap=per,uniform_pct=100*u/len(cal),route_pct=100*st.mean(vals)/len(cal),choice=pick)
        z={p:evaluate(part['test'],p) for p in ['uniform','route','short']}
        for p,rows in z.items():
            correct,tokens,n=map(sum,zip(*rows))
            prev=next(r for r in csv.DictReader((out/'combined.csv').open()) if r['dataset']==name and r['split']=='test' and r['mode']=='calibrated' and int(r['budget'])==b and r['policy']==('shortest' if p=='short' else p))
            assert (correct,tokens)==(int(prev['correct']),int(prev['total']))
            log('hybrid',dataset=name,budget=b,policy=p,selected=p==pick,n=n,correct=correct,accuracy=100*correct/n,total=tokens)
            pairs=[(a-x,n) for (a,_,n),(x,_,_) in zip(z[pick],rows)]
            lo,hi=ci(pairs)
            diffs=[rep(test,pick,s)-rep(test,p,s) for s in range(100)]
            log('hybrid_checks',dataset=name,budget=b,reference=p,lo=lo,hi=hi,wins=sum(x>0 for x in diffs),ties=diffs.count(0),losses=sum(x<0 for x in diffs))
for k,rows in tables.items():
    with (out/(k+'.csv')).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
