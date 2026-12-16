"""Mixed-pool study. No dataset identity or difficulty supplied to predictors."""
from study import *
from collections import Counter
dev=sum((p['dev'] for p in sets.values()),[])
test=sum((sum(p['test'],[]) for p in sets.values()),[])
cal=sum((sum(p['calibration'],[]) for p in sets.values()),[])
assert len(set(dev+test+cal))==len(dev)+len(test)+len(cal)
source={i:name for name,p in sets.items() for i in sum(p['test'],[])}
def qx(i):
    if "features" in D[i]:return [math.log1p(v) for v in D[i]["features"]]
    q=D[i]['question']
    return [math.log1p(v) for v in (len(q),len(re.findall(r'\d+',q)),len(re.findall(r'[+*/=\-]',q)))]
def vector(i,full):
    return qx(i)+([math.log1p(F[i]['tokens']),int(S[i]=='truncated'),int(F[i]['answer'] is not None)] if full else [])
def ridge(ids,full,alpha=10):
    rows=[vector(i,full) for i in dev]
    mu=list(map(st.mean,zip(*rows)));sd=[st.pstdev(c) or 1 for c in zip(*rows)]
    def z(row):return [(v-m)/s for v,m,s in zip(row,mu,sd)]
    rows=list(map(z,rows));n=len(mu);base=st.mean(Y[i] for i in dev)
    A=[[sum(x[j]*x[k] for x in rows)+alpha*(j==k) for k in range(n)]+[sum(x[j]*(Y[i]-base) for i,x in zip(dev,rows))] for j in range(n)]
    for j in range(n):
        A[j]=[v/A[j][j] for v in A[j]]
        for k in range(n):
            if j!=k:A[k]=[v-A[k][j]*w for v,w in zip(A[k],A[j])]
    return {i:base+sum(v*r[-1] for v,r in zip(z(vector(i,full)),A)) for i in ids}
def route_scores(ids):
    xs={i:qx(i) for i in dev+ids}
    sd=[st.pstdev(c) or 1 for c in zip(*(xs[i] for i in dev))]
    scores={};short={}
    for i in ids:
        nn=sorted(dev,key=lambda j:sum(((a-b)/s)**2 for a,b,s in zip(xs[i],xs[j],sd)))[:30]
        success=sum(F[j]['answer']==D[j]['answer'] for j in nn)
        scores[i]=(sum(R[j]['answer']==D[j]['answer'] for j in nn)-success)/max(1,sum(R[j]['tokens']-F[j]['tokens'] for j in nn))
        short[i]=success/len(nn)
    return scores,short
def setup(ids):
    global scores,short
    route,short=route_scores(ids)
    scores={'question':ridge(ids,False),'first':ridge(ids,True),'route':route,'trunc':{i:int(S[i]=='truncated') for i in ids},'random':dict.fromkeys(ids,0),'length':{i:-(D[i]['features'][0] if 'features' in D[i] else len(D[i]['question'])) for i in ids}}
def get(i,k):
    if k==96:return F[i]
    if k==480:return R[i]
    return U[i,k]
def run(gs,b,p,per,trace=False,fetch=get):
    outrows=[]
    for j,g in enumerate(gs,1):
        order=sorted(g);random.Random(f'4:{j}').shuffle(order)
        policy='route' if p in ('hybrid','direct') else p
        if policy in scores:order.sort(key=scores[policy].get,reverse=True)
        used=0;limit=per*len(g);first={};retry={}
        def choose(avail):
            return next(k for k in [480,384,256,160,96] if k<=avail)
        if p in ['question','first','random','trunc','first_k','question_k']:
            if p.endswith('_k'):order.sort(key=scores[p[:-2]].get,reverse=True)
            first={i:F[i] for i in g};used=sum(a['tokens'] for a in first.values())
            k=(limit-used)//480 if p.endswith('_k') else len(g)
            for i in order[:k]:
                if limit-used<480:break
                retry[i]=fetch(i,480);used+=retry[i]['tokens']
        elif p=='uniform':
            first={i:U[i,b] for i in g};used=sum(a['tokens'] for a in first.values())
        else:
            for t,i in enumerate(order):
                room=limit-used-96*(len(g)-1-t)
                cap=choose(room)
                if p in ['hybrid','direct']:
                    if short[i]>=.5:cap=96
                    elif short[i]>=.2:cap=min(256,cap)
                first[i]=fetch(i,cap);used+=first[i]['tokens']
            if p=='hybrid':
                eligible=[i for i in order if first[i]['finish']=='length' and first[i]['answer'] is None]
                for i in eligible:
                    if limit-used<160:break
                    cap=choose(limit-used)
                    if cap<=first[i]['cap']:continue
                    retry[i]=fetch(i,cap);used+=retry[i]['tokens']
        assert used<=(b*len(g) if p=='uniform' else limit)
        batch={}
        for i in g:
            a=first[i];r=retry.get(i)
            z=app.outcome(a,r,D[i]['answer'])
            batch[i]=(int(z['correct']),z['tokens'],z['inputTokens'],1+int(r is not None),int(z['change']=='救回'),int(z['change']=='改错'),a['ms']+(r['ms'] if r else 0))
        assert sum(x[1] for x in batch.values())==used
        outrows.append(batch)
    return outrows
def acc(z):return sum(x[0] for g in z for x in g.values())
def main():
    setup(test)
    orig=test.copy();random.Random(20261214).shuffle(orig);gs=batches(orig)
    for b in [160,256,384]:
        for mode,per in [('fixed',b),('calibrated',max(96,int(st.mean(U[i,b]['tokens'] for i in cal))))]:
            pols=['uniform','length','route','direct','hybrid']
            if mode=='fixed':pols+=['random','trunc','question','first','question_k','first_k']
            z={p:run(gs,b,p,per) for p in pols}
            meta=dict(budget=b,mode=mode,per=per)
            for p,rows in z.items():
                for group in ['all',*sets]:
                    a=[x for g in rows for i,x in g.items() if group=='all' or source[i]==group]
                    c,t,u,calls,fix,loss,ms=map(sum,zip(*a))
                    log('mixed',**meta,policy=p,group=group,n=len(a),correct=c,accuracy=100*c/len(a),generated=t,inputs=u,total=t+u,calls=calls,fix=fix,loss=loss,mean_cached_ms=ms/len(a))
            if mode=='fixed':
                assert all(sum(v[3] for v in x.values())==sum(v[3] for v in y.values()) for x,y in zip(z['first_k'],z['question_k']))
            pairs=[('route','uniform'),('hybrid','uniform'),('hybrid','route'),('route','length'),('hybrid','direct')]
            if mode=='fixed':pairs+=[('first','question'),('first','trunc'),('first_k','question_k')]
            changes=defaultdict(list)
            for seed in range(100):
                ids=test.copy();random.Random(seed).shuffle(ids)
                groups=batches(ids)
                vals={p:acc(run(groups,b,p,per)) for p in set(sum(([a,bp] for a,bp in pairs),[]))}
                for p,q in pairs:changes[p,q].append(vals[p]-vals[q])
            for p,q in pairs:
                diff=[[a[i][0]-c[i][0] for i in a] for a,c in zip(z[p],z[q])]
                lo,hi=ci([(sum(x),len(x)) for x in diff])
                counts=Counter(sum(diff,[]));n=len(test)
                rng=random.Random(42)
                sims=sorted(100*sum(rng.choices(list(counts),weights=list(counts.values()),k=n))/n for _ in range(2000))
                v=changes[p,q]
                log('mixed_checks',**meta,left=p,right=q,delta=100*(acc(z[p])-acc(z[q]))/n,batch_lo=lo,batch_hi=hi,item_lo=sims[50],item_hi=sims[1950],wins=sum(x>0 for x in v),ties=v.count(0),losses=sum(x<0 for x in v))
    for k,rows in tables.items():
        with (out/(k+'.csv')).open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
