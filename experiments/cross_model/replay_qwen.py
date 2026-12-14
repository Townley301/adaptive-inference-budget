"""Pair all policies on identical batches. No API calls or external packages."""
import csv, math, random, re, statistics as st, sys
from pathlib import Path
from collections import defaultdict
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'src'))
import app

def save(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def fit(data,dev,ids,F,R):
    # Only dev labels and dev long attempts are visible to predictors.
    def qx(i):
        q=data[i]['question']
        return [math.log1p(v) for v in (len(q),len(re.findall(r'\d+',q)),len(re.findall(r'[+*/=\-]',q)))]
    S={i:app.first_state(F[i]) for i in dev+ids}
    X={i:qx(i)+[math.log1p(v) for v in (F[i]['tokens'],len(F[i]['text']),F[i]['text'].count('\n'),F[i]['text'].count('='),int(F[i]['answer'] is not None))] for i in dev+ids}
    Y={i:int(app.outcome(F[i],R[i],data[i]['answer'])['correct'])-int(F[i]['answer']==data[i]['answer']) for i in dev}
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
    scores={'random':dict.fromkeys(ids,0),'truncated':{i:int(S[i]=='truncated') for i in ids},
            'length':{i:-len(data[i]['question']) for i in ids},
            'ridge_q':ridge(ids,False),'ridge_first':ridge(ids,True)}
    scores=defaultdict(dict,scores)
    sd=[st.pstdev(a) or 1 for a in zip(*(X[i] for i in dev))]
    states=[]
    for label in app.STATES:
        members=[i for i in dev if S[i]==label]
        pool=members or dev
        rescue=sum(Y[i]>0 for i in pool)/len(pool)
        net=sum(Y[i] for i in pool)/len(pool)
        states.append(dict(state=label,n=len(members),fallback=not members,rescue=rescue,net=net))
        for i in ids:
            if S[i]==label:
                scores['m1_rescue'][i]=rescue
                scores['m1_net'][i]=net
    for i in ids:
        def distance(j,n):
            return sum(((X[i][k]-X[j][k])/sd[k])**2 for k in range(n))
        pool=[j for j in dev if S[j]==S[i]] or dev
        near=sorted(pool,key=lambda j:distance(j,8))[:30]
        gain=sum(Y[j] for j in near)/len(near)
        scores['m2'][i]=gain/st.mean(R[j]['tokens'] for j in near)
        near=sorted(dev,key=lambda j:distance(j,3))[:30]
        benefit=sum(int(R[j]['answer']==data[j]['answer'])-int(F[j]['answer']==data[j]['answer']) for j in near)
        scores['route'][i]=benefit/max(1,sum(R[j]['tokens']-F[j]['tokens'] for j in near))
    return scores,states

def evaluate(name,data,cache,caps,dest):
    dev=[i for i in data if data[i]['split']=='development']
    ids=[i for i in data if data[i]['split']=='test']
    assert not set(dev)&set(ids) and len(dev)+len(ids)==len(data)
    random.Random(4).shuffle(ids)
    groups=[ids[j:j+20] for j in range(0,len(ids),20)]
    F={i:cache[i,96] for i in data}
    scores,states=fit(data,dev,ids,F,{i:cache[i,480] for i in dev})
    save(dest/'development.csv',states)
    rows=[];audit=[];summary=[];comparisons=[]
    policies=['uniform','random','truncated','m1_rescue','m1_net','m2','ridge_q','ridge_first','ridge_q_fixed','ridge_first_fixed']
    if set(caps)=={160,256,384}:policies+=['length','route','m2_plus']
    for b in caps:
        correct={}
        for p in policies:
            one=[]
            for idx,g in enumerate(groups,1):
                limit=b*len(g)
                order=sorted(g)
                random.Random(f'4:{idx}').shuffle(order)
                key='m2' if p=='m2_plus' else p.removesuffix('_fixed')
                if p!='uniform':order.sort(key=scores[key].get,reverse=True)
                selected={}
                if p in ('uniform','length','route'):
                    first={};used=0
                    for t,i in enumerate(order):
                        room=limit-used-96*(len(g)-1-t)
                        k=b if p=='uniform' else next(v for v in (480,384,256,160,96) if v<=room)
                        first[i]=cache[i,k]
                        used+=first[i]['tokens']
                else:
                    first={i:F[i] for i in g}
                    used=sum(a['tokens'] for a in first.values())
                    count=(limit-used)//480 if p.endswith('_fixed') else len(g)
                    for i in order[:count]:
                        if p=='m2_plus' and scores['m2'][i]<=0:break
                        choices=(480,384,256,160) if p=='m2_plus' else (480,)
                        k=next((v for v in choices if v<=limit-used),None)
                        if not k:break
                        selected[i]=cache[i,k]
                        used+=selected[i]['tokens']
                assert used<=limit
                batch=[]
                for i in g:
                    a=first[i];r=selected.get(i)
                    o=app.outcome(a,r,data[i]['answer'])
                    batch.append(dict(dataset=name,budget=b,policy=p,batch=idx,id=i,first_cap=a['cap'],
                                      state=app.first_state(a),first_answer=a['answer'],retried=int(bool(r)),
                                      retry_cap=r['cap'] if r else 0,answer=o['answer'],correct=int(o['correct']),
                                      fix=int(o['change']=='救回'),loss=int(o['change']=='改错'),
                                      inputs=o['inputTokens'],generated=o['tokens'],ms=a['ms']+(r['ms'] if r else 0)))
                assert sum(x['generated'] for x in batch)==used
                audit.append(dict(budget=b,policy=p,batch=idx,n=len(g),limit=limit,used=used,remaining=limit-used))
                one.extend(batch)
            assert [x['id'] for x in one]==ids
            rows.extend(one)
            totals={k:sum(x[k] for x in one) for k in ['correct','retried','fix','loss','inputs','generated','ms']}
            n=len(ids)
            summary.append(dict(dataset=name,budget=b,policy=p,n=n,accuracy=totals['correct']/n,**totals,
                calls=n+totals['retried'],retry_rate=totals['retried']/n,per_1k=1000*totals['correct']/totals['generated']))
            correct[p]=[x['correct'] for x in one]
        for p in policies:
            refs=['uniform','truncated']
            if p=='ridge_first':refs+=['ridge_q']
            if p=='ridge_first_fixed':refs=['ridge_q_fixed']
            if p=='route':refs+=['length']
            for ref in refs:
                if p==ref:continue
                delta=[a-c for a,c in zip(correct[p],correct[ref])]
                pairs=[(sum(delta[t:t+20]),len(delta[t:t+20])) for t in range(0,len(delta),20)]
                rng=random.Random(42);samples=[]
                for _ in range(2000):
                    draw=rng.choices(pairs,k=len(pairs))
                    samples.append(100*sum(x for x,n in draw)/sum(n for x,n in draw))
                samples.sort()
                comparisons.append(dict(dataset=name,budget=b,policy=p,reference=ref,delta_pp=100*sum(delta)/len(ids),
                                        lo_pp=samples[50],hi_pp=samples[1950]))
    for file,records in [('predictions',rows),('summary',summary),('batches',audit),('comparisons',comparisons)]:
        save(dest/(file+'.csv'),records)
    reference=HERE/'deepseek_reference.csv'
    if reference.exists():
        with reference.open() as f:
            ds={(int(x['budget']),x['policy']):float(x['accuracy']) for x in csv.DictReader(f) if x['dataset']==name}
        changes=[]
        for x in comparisons:
            b=x['budget'];p=x['policy'];ref=x['reference']
            base=100*(ds[b,p]-ds[b,ref])
            changes.append(dict(**x,deepseek_delta_pp=base,qwen_minus_deepseek_pp=x['delta_pp']-base))
        save(dest/'transfer.csv',changes)
    return summary
