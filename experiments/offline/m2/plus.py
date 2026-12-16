"""M2+ paired replay. F, R, U are the observed first, 480 retry and baseline attempts."""
from study import *
def batch(g,idx,b,score,policy,limit,fetch):
    order=sorted(g); random.Random(f'4:{idx}').shuffle(order)
    used=sum(F[i]['tokens'] for i in g)
    inp=sum(F[i]['inputTokens'] for i in g)
    selected={}
    if policy=='uniform':
        return (sum(U[i,b]['answer']==D[i]['answer'] for i in g),sum(U[i,b]['tokens'] for i in g),sum(U[i,b]['inputTokens'] for i in g),0)
    for i in sorted(order,key=score.get,reverse=True):
        if policy!='m2' and score[i]<=0:continue
        caps=[480] if policy=='m2' else [480,384,256,160]
        cap=next((x for x in caps if x<=limit-used and (policy!='exclude' or x!=b)),None)
        if cap is None:break
        a=fetch(i,cap)
        assert 0<a['tokens']<=cap
        selected[i]=a;used+=a['tokens'];inp+=a['inputTokens']
    assert used<=limit
    correct=sum(app.outcome(F[i],selected.get(i),D[i]['answer'])['correct'] for i in g)
    return correct,used,inp,len(selected)
def compare(gs,b,score,mode,fetch,policies):
    results=defaultdict(list)
    for idx,g in enumerate(gs,1):
        limit=len(g)*b
        for policy in policies:
            val=batch(g,idx,b,score,policy,limit,fetch)
            results[policy].append(val)
            if mode=='m2_used' and policy=='m2':limit=val[1]
    return results
def totals(rows):
    return tuple(map(sum,zip(*rows)))
def replay(i,cap):return R[i] if cap==480 else U[i,cap]
if __name__=='__main__':
    old=list(csv.DictReader((out/'efficiency.csv').open()))
    for name,part in sets.items():
        gs=part['test'];ids=sum(gs,[])
        score=train(part['dev'],ids,False)[0]['m2']
        for b in [160,256,384]:
            for mode in ['nominal','m2_used']:
                diffs=defaultdict(list)
                for seed in range(-1,100):
                    shuffled=ids.copy();random.Random(seed).shuffle(shuffled)
                    groups=gs if seed<0 else batches(shuffled)
                    z=compare(groups,b,score,mode,replay,['m2','plus','exclude'])
                    ref=totals(z['m2'])
                    for p,rows in z.items():
                        val=totals(rows)
                        if seed>=0:
                            diffs[p].append(100*(val[0]-ref[0])/len(ids))
                            continue
                        if mode=='nominal' and p!='exclude':
                            a=next(x for x in old if x['dataset']==name and x['split']=='test' and x['budget']==str(b) and x['mode']=='nominal' and x['policy']==('original' if p=='m2' else 'positive_flex'))
                            assert val==tuple(int(a[k]) for k in ('correct','generated','inputs','retries'))
                        lo,hi=ci([(x[0]-r[0],len(g)) for x,r,g in zip(rows,z['m2'],gs)])
                        log('plus',dataset=name,budget=b,mode=mode,policy=p,correct=val[0],accuracy=100*val[0]/len(ids),generated=val[1],inputs=val[2],retries=val[3],vs_m2_pp=100*(val[0]-ref[0])/len(ids),lo=lo,hi=hi)
                for p,v in diffs.items():
                    if p!='m2':log('plus_stability',dataset=name,budget=b,mode=mode,policy=p,mean_pp=st.mean(v),wins=sum(x>0 for x in v),ties=v.count(0),losses=sum(x<0 for x in v))
    for k,rows in tables.items():
        with (out/(k+'.csv')).open('w',newline='') as fp:
            w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
