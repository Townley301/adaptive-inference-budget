"""Paired token replay. Equal input/output weights, not a monetary bill."""
from study import *
def attempt(i,k):
    return F[i] if k==96 else R[i] if k==480 else U[i,k]
def ratios(dev,ids):
    sd=[st.pstdev(col) or 1 for col in zip(*(X[j][:3] for j in dev))]
    def estimate(i):
        near=sorted(dev,key=lambda j:sum(((X[i][k]-X[j][k])/sd[k])**2 for k in range(3)))[:30]
        gain=sum(int(R[j]['answer']==D[j]['answer'])-int(F[j]['answer']==D[j]['answer']) for j in near)
        cost=sum(R[j]['tokens']-F[j]['tokens'] for j in near)
        return gain/max(1,cost)
    return {i:estimate(i) for i in ids}
def run(g,idx,b,mode,policy):
    order=sorted(g);random.Random(f'4:{idx}').shuffle(order)
    inputs=sum(F[i]['inputTokens'] for i in g)
    assert all(attempt(i,k)['inputTokens']==F[i]['inputTokens'] for i in g for k in caps)
    pool=sum(U[i,b]['tokens'] for i in g) if mode=='retrospective' else b*len(g)
    if mode=='calibrated':pool=per*len(g)
    if policy=='uniform':
        return sum(U[i,b]['answer']==D[i]['answer'] for i in g),sum(U[i,b]['tokens'] for i in g),inputs,0
    if policy in ['plus','aware']:
        used=sum(F[i]['tokens'] for i in g)
        extra=correct=count=0
        for i in sorted(order,key=scores[policy].get,reverse=True):
            cap=next((k for k in caps[:-1] if used+extra+F[i]['inputTokens']+k<=pool),None)
            a=None
            if cap and scores[policy][i]>0:
                a=attempt(i,cap)
                used+=a['tokens'];extra+=a['inputTokens'];count+=1
            correct+=app.outcome(F[i],a,D[i]['answer'])['correct']
        assert used+extra<=pool
        return correct,used,inputs+extra,count
    if policy=='route':order.sort(key=route.get,reverse=True)
    if policy=='shortest':order.sort(key=lambda i:X[i][0])
    used=correct=0
    for j,i in enumerate(order):
        available=pool-used-96*(len(g)-1-j)
        cap=next(k for k in caps if k<=available)
        a=attempt(i,cap)
        used+=a['tokens'];correct+=a['answer']==D[i]['answer']
    assert used<=pool
    return correct,used,inputs,0
caps=[480,384,256,160,96]
policies=['uniform','plus','aware','shuffle','shortest','route']
for name,part in sets.items():
    for split in ['calibration','test']:
        groups=part[split];ids=sum(groups,[])
        sc,diag=train(part['dev'],ids,False)
        scores={'plus':sc['m2'],'aware':{i:g/(cost+F[i]['inputTokens']) for i,g,cost,_,_ in diag}}
        route=ratios(part['dev'],ids)
        for b in (160,256,384):
            calibration=sum(part['calibration'],[])
            per=max(96,int(st.mean(U[i,b]['tokens'] for i in calibration)))
            for mode in ['retrospective','fixed','calibrated']:
                if mode=='calibrated' and split=='calibration':continue
                changes=defaultdict(list)
                for seed in range(-1,100 if split=='test' else 0):
                    shuffled=ids.copy();random.Random(seed).shuffle(shuffled)
                    gs=groups if seed==-1 else batches(shuffled)
                    # All compared policies must be feasible before selecting any response.
                    if mode=='retrospective':
                        gs=[g for g in gs if sum(U[i,b]['tokens'] for i in g)>=96*len(g)]
                    if not gs:continue
                    n=sum(map(len,gs))
                    z={p:[run(g,j,b,mode,p) for j,g in enumerate(gs,1)] for p in policies}
                    for p,rows in z.items():
                        t=[sum(col) for col in zip(*rows)]
                        if seed>=0:
                            for ref in ['uniform','plus','shuffle','shortest']:
                                changes[p,ref].append(100*(t[0]-sum(r[0] for r in z[ref]))/n)
                            continue
                        meta=dict(dataset=name,split=split,budget=b,mode=mode,pre_cap=per if mode=="calibrated" else None,n=n,excluded=len(ids)-n,policy=p)
                        log('combined',**meta,correct=t[0],accuracy=100*t[0]/n,generated=t[1],inputs=t[2],total=t[1]+t[2],retries=t[3])
                        for ref in ['uniform','plus','shuffle','shortest']:
                            if p==ref:continue
                            pairs=[(a[0]-r[0],len(g)) for a,r,g in zip(rows,z[ref],gs)]
                            lo,hi=ci(pairs)
                            log('combined_ci',**meta,ref=ref,delta=100*sum(v[0] for v in pairs)/n,lo=lo,hi=hi)
                for (p,ref),v in changes.items():
                    if p!=ref:log('combined_seeds',dataset=name,budget=b,mode=mode,policy=p,ref=ref,mean=st.mean(v),wins=sum(x>0 for x in v),ties=v.count(0),losses=sum(x<0 for x in v))
for k,rows in tables.items():
    with (out/(k+'.csv')).open('w',newline='') as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
