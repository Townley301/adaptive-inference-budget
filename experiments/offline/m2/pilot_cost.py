"""Replay pre-set input+output caps. No calls, no hindsight uniform usage."""
import random,statistics as st
from functools import lru_cache
from pilot_report import p,fit,neighborhood,correct,tokens,ok,batches,ci,log,save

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

if __name__=='__main__':
    assert not p.live
    p.setup();p.get=lru_cache(None)(p.get);p.resume=lru_cache(None)(p.resume)
    ids=p.test.copy();random.Random(7608).shuffle(ids);gs=batches(ids)
    inputs={i:p.get(i,96)['inputTokens'] for i in ids}
    assert all(p.get(i,k,s)['inputTokens']==inputs[i] for i in ids for k in (96,480) for s in range(5))
    near=neighborhood(ids,{i:p.D[i]['question'] for i in ids})
    preds={mode:fit(near,96,mode) for mode in ('restart','continue')}
    for per in [240,280,300,320,360,400]:
        for policy,mode in [('direct','restart'),('m4','restart'),('m4','continue'),('all','continue')]:
            z=[[run(g,j,s,per*len(g),preds[mode],policy,inputs) for j,g in enumerate(gs,1)] for s in range(5)]
            if policy=='direct':base=z
            diff=[(st.mean(z[s][j][0]-base[s][j][0] for s in range(5)),len(g)) for j,g in enumerate(gs)]
            lo,hi=ci(diff);c,t,f,r=[sum(col)/5 for col in zip(*sum(z,[]))]
            log('cost',limit=per,policy=policy,mode=mode,accuracy=c/2,mean_tokens=t,probes=f,retries=r,delta=sum(v for v,_ in diff)/2,lo=lo,hi=hi)
    save()
