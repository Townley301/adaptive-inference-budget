import csv,json,math,random,re,statistics as st
from collections import Counter,defaultdict
from functools import lru_cache
import sys,app
p=sys.modules[__name__]
def ci(pairs):
    rng=random.Random(42)
    sims=[]
    for _ in range(4000):
        draw=rng.choices(pairs,k=len(pairs))
        n=sum(x[1] for x in draw)
        if n:sims.append(100*sum(x[0] for x in draw)/n)
    sims.sort()
    return sims[len(sims)//40],sims[39*len(sims)//40]
def batches(ids,size=20):
    return [ids[j:j+size] for j in range(0,len(ids),size)]
tables=defaultdict(list)
def log(name,**row):
    tables[name].append({k:round(v,4) if isinstance(v,float) else v for k,v in row.items()})
def save():
    for name,rows in tables.items():
        with (out/('pilot_'+name+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def correct(i,a):return int(a['answer']==p.D[i]['answer'])
def tokens(a):return a['tokens']+a['inputTokens']
def ok(a):return p.app.first_state(a)=='parsed'
def qx(q):return [math.log1p(n) for n in (len(q),len(re.findall(r'\d+',q)),len(re.findall(r'[+*/=\-]',q)))]

def neighborhood(ids,questions):
    x={i:qx(p.D[i]['question']) for i in p.dev};assert not set(x)&set(ids)
    sd=[st.pstdev(col) or 1 for col in zip(*x.values())]
    result={}
    for i in ids:
        row=qx(questions[i])
        result[i]=sorted(p.dev,key=lambda j:sum(((a-b)/s)**2 for a,b,s in zip(row,x[j],sd)))[:30]
    return result

@lru_cache(None)
def training(i,k,mode):
    f=p.get(i,k);r=p.get(i,480)
    follow=f if ok(f) else p.resume(i) if mode=='continue' else r
    return (correct(i,f),tokens(f),correct(i,r),tokens(r),correct(i,follow),tokens(f)+(0 if ok(f) else tokens(follow)),r['tokens']-f['tokens'])

def fit(near,k,mode):
    if mode=='hybrid':
        restart=fit(near,k,'restart');cont=fit(near,k,'continue')
        return {i:max([restart[i],cont[i]],key=lambda v:v[3]) for i in near}
    pred={}
    for i,nn in near.items():
        a,b,c,d,e,f,delta=map(st.mean,zip(*(training(j,k,mode) for j in nn)))
        pred[i]=((c-a)/max(1/30,delta),a-b/1000,c-d/1000,e-f/1000,c>a,mode)
    return pred

def replay(ids,questions,k,s,policy,pred,fetch,mode='restart',b=256):
    results=[];actions={}
    for j,g in enumerate(batches(ids),1):
        order=sorted(g);random.Random(f'4:{j}').shuffle(order)
        order.sort(key=lambda i:-len(questions[i]) if policy=='length' else pred[i][0],reverse=True)
        used=cost=count=probes=retries=0
        for pos,i in enumerate(order):
            _,us,ul,up,gain,retry_mode=pred[i];room=b*len(g)-used-k*(len(g)-pos-1)
            if policy=='uniform':act='uniform'
            elif policy=='all' or (policy=='m4' and room>=k+480 and up-max(us,ul)>1e-10):act='probe'
            elif room>=480 and (gain if policy=='route2' else True if policy=='length' else ul>us):act='long'
            else:act='short'
            a=fetch(i,256 if act=='uniform' else 480 if act=='long' else k,s)
            actions[i]=act;used+=a['tokens'];cost+=tokens(a)
            if act=='probe':
                probes+=1
                if not ok(a) and room-a['tokens']>=480:
                    a=p.resume(i,s) if retry_mode=='continue' else fetch(i,480,s)
                    used+=a['tokens'];cost+=tokens(a);retries+=1
            count+=correct(i,a)
        assert used<=b*len(g)
        results.append((count,cost,probes,retries,used))
    return results,actions

def allocation(ids,label,samples,ks):
    qs={i:p.D[i]['question'] for i in ids};near=neighborhood(ids,qs)
    for k in ks:
        for mode in (['restart','continue','hybrid'] if k==96 and label!='aime' else ['restart']):
            pred=fit(near,k,mode)
            for policy in ['direct','m4','all']+(['route2','length'] if k==96 and mode=='restart' else []):
                z=[replay(ids,qs,k,s,policy,pred,p.get,mode)[0] for s in range(samples)]
                if policy=='direct':base=z
                if policy=='direct' and mode=='continue':assert z==direct
                if policy=='direct' and mode=='restart':direct=z
                acc=[100*sum(r[0] for r in rows)/len(ids) for rows in z]
                # Average paired differences over draws before resampling whole question batches.
                diffs=[(st.mean(z[s][j][0]-base[s][j][0] for s in range(samples)),len(g)) for j,g in enumerate(batches(ids))]
                lo,hi=ci(diffs)
                _,cost,probes,retries,generated=[sum(col)/samples for col in zip(*sum(z,[]))]
                log('allocation',dataset=label,k=k,mode=mode,policy=policy,n=len(ids),samples=samples,accuracy=st.mean(acc),sd=st.stdev(acc) if samples>1 else '',mean_probes=probes,mean_retries=retries,mean_tokens=cost,mean_generated=generated,delta_vs_direct=100*sum(x for x,_ in diffs)/len(ids),lo=lo,hi=hi)

def run(g,j,s,limit,pred,policy,inputs):
    order=sorted(g);random.Random(f'4:{j}').shuffle(order)
    order.sort(key=lambda i:pred[i][0],reverse=True)
    # Base input lengths are constant for a question across samples and caps.
    left=limit-sum(inputs[i] for i in order)
    assert left>=96*len(g)
    score=used=probes=retries=0
    for pos,i in enumerate(order):
        _,us,ul,up,_,mode=pred[i]
        room=left-96*(len(g)-pos-1)
        # Reserve second input conservatively before seeing the short response.
        overhead=inputs[i]+(96+64 if mode=='continue' else 0)
        probe=policy=='all' or (policy=='m4' and up>max(us,ul)+1e-10 and room>=96+480+overhead)
        cap=480 if not probe and room>=480 and ul>us else 96
        a=p.get(i,cap,s);left-=a['tokens'];used+=tokens(a)
        if probe:
            probes+=1
            if not ok(a) and room-a['tokens']>=480+overhead:
                a=p.resume(i,s) if mode=='continue' else p.get(i,480,s)
                assert a['inputTokens']<=overhead
                left-=tokens(a);used+=tokens(a);retries+=1
        score+=correct(i,a)
    assert 0<=left==limit-used
    return score,used,probes,retries

def costs(samples):
    ids=p.test.copy();random.Random(7608).shuffle(ids);gs=batches(ids)
    inputs={i:p.get(i,96)['inputTokens'] for i in ids}
    assert all(p.get(i,k,s)['inputTokens']==inputs[i] for i in ids for k in (96,480) for s in range(samples))
    near=neighborhood(ids,{i:p.D[i]['question'] for i in ids})
    preds={mode:fit(near,96,mode) for mode in ('restart','continue')}
    for per in [320,360,400]:
        if any(sum(inputs[i]+96 for i in g)>per*len(g) for g in gs):continue
        for policy,mode in [('direct','restart'),('m4','restart'),('m4','continue'),('all','continue')]:
            z=[[run(g,j,s,per*len(g),preds[mode],policy,inputs) for j,g in enumerate(gs,1)] for s in range(samples)]
            if policy=='direct':base=z
            diff=[(st.mean(z[s][j][0]-base[s][j][0] for s in range(samples)),len(g)) for j,g in enumerate(gs)]
            lo,hi=ci(diff);c,t,f,r=[sum(col)/samples for col in zip(*sum(z,[]))]
            log('cost',limit=per,policy=policy,mode=mode,accuracy=c/2,mean_tokens=t,probes=f,retries=r,delta=sum(v for v,_ in diff)/2,lo=lo,hi=hi)
