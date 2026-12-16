"""Offline only. Run python3 -B supplement.py within the archived tree."""
from pathlib import Path
import sys,csv,json,random,statistics as st
from collections import defaultdict
from functools import lru_cache

out=Path(__file__).resolve().parent
root=out.parent
m=root/'experiments/offline/m2'
cross=root/'experiments/cross_model'
qw=cross/'m4_continue'
sys.path.insert(0,str(m))
import pilot_report as a
p=a.p
p.setup()
p.get=lru_cache(None)(p.get)
p.resume=lru_cache(None)(p.resume)
ds_get,ds_resume=p.get,p.resume
def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,rows):
    with (out/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

ids=p.test.copy();random.Random(7608).shuffle(ids)
qs={i:p.D[i]['question'] for i in ids}
near=a.neighborhood(ids,qs)
for split,items in json.loads((qw/'questions.json').read_text()).items():
    assert [r['id'] for r in items]==getattr(p,split)
    assert all(all(p.D[r['id']][k]==v for k,v in r.items()) for r in items)
ranking=[];sweep=[];pairs=[];summary=[]
features={(r['model'],r['id'],int(r['draw'])):int(r['equals']) for r in read(qw/'results/short_features.csv')}
for model,folder in [('deepseek-flash','deepseek-flash'),('qwen4-35b-a3b','qwen4-35b-a3b'),('qwen4-max','')]:
    preds=read(cross/'results'/folder/'math/full/predictions.csv')
    for B in (160,256,384):
        grouped=defaultdict(dict)
        for r in preds:
            if int(r['budget'])==B and r['policy'] in ('ridge_first_fixed','ridge_q_fixed'):
                grouped[r['batch'],r['id']][r['policy']]=r
        assert len(grouped)==311
        by=defaultdict(list)
        for (b,i),z in grouped.items():
            x,y=z['ridge_first_fixed'],z['ridge_q_fixed']
            assert x['first_answer']==y['first_answer'] and x['state']==y['state']
            by[b].append((x,y))
        diffs=[];counts=[0,0];cost=[0,0];retries=0
        for g in by.values():
            sums=lambda j,k:sum(int(t[j][k]) for t in g)
            assert sums(0,'retried')==sums(1,'retried')
            retries+=sums(0,'retried')
            for j in (0,1):
                assert sums(j,'generated')<=len(g)*B
                counts[j]+=sums(j,'correct');cost[j]+=sums(j,'inputs')+sums(j,'generated')
            diffs.append((sums(0,'correct')-sums(1,'correct'),len(g)))
        assert len(diffs)==16
        lo,hi=a.ci(diffs)
        ranking.append(dict(model=model,B=B,retries_each=retries,q_correct=counts[1],first_correct=counts[0],
            gain_pp=round(100*(counts[0]-counts[1])/311,3),lo=round(lo,3),hi=round(hi,3),q_total=cost[1],first_total=cost[0],
            batches_up=sum(d>0 for d,n in diffs),batches_down=sum(d<0 for d,n in diffs)))
    ref=m
    if model.startswith('qwen'):
        cache={}
        for r in read(qw/f'results/observations/{model}.csv'):
            key=(r['id'],int(r['cap']),int(r['draw']),r['stage'])
            assert key not in cache
            cache[key]=dict(answer=int(r['answer']) if r['answer'] else None,finish=r['finish'],tokens=int(r['tokens']),inputTokens=int(r['inputTokens']))
        p.get=lambda i,k,s=0:cache[i,k,s,'solve']
        p.resume=lambda i,s=0:cache[i,480,s,'resume']
        ref=qw/'results/5draw'/model
    a.training.cache_clear()
    expected=read(ref/'pilot_allocation.csv')
    for lam in (0,0.25,0.5,1,2):
        pred={}
        for i,nn in near.items():
            u,t,v,h,w,f,delta=map(st.mean,zip(*(a.training(j,96,'continue') for j in nn)))
            pred[i]=((v-u)/max(1/30,delta),u-lam*t/1000,v-lam*h/1000,w-lam*f/1000,v>u,'continue')
        for policy in ('direct','m4'):
            runs=[a.replay(ids,qs,96,s,policy,pred,p.get,'continue')[0] for s in range(5)]
            if policy=='direct':base=runs
            diffs=[(st.mean(runs[s][j][0]-base[s][j][0] for s in range(5)),len(g)) for j,g in enumerate(a.batches(ids))]
            lo,hi=a.ci(diffs)
            hit,total,probes,calls,gen=map(st.mean,zip(*[list(map(sum,zip(*run))) for run in runs]))
            if lam==1:
                original=next(r for r in expected if r['policy']==policy and r['mode']=='continue' and r['k']=='96' and r['samples']=='5')
                assert [hit/2,total,probes,calls,gen]==[float(original[k]) for k in ['accuracy','mean_tokens','mean_probes','mean_retries','mean_generated']]
            sweep.append(dict(model=model,penalty=lam,policy=policy,accuracy=hit/2,delta_pp=round(sum(d for d,n in diffs)/2,3),lo=round(lo,3),hi=round(hi,3),mean_probes=probes,mean_resumed=calls,mean_total=total,mean_output=gen))
    for i in ids:
        for s in range(5):
            short=p.get(i,96,s)
            if a.ok(short):continue
            r,c=p.get(i,480,s),p.resume(i,s)
            eq=short['equals'] if model=='deepseek-flash' else features[model,i,s]
            pairs.append(dict(model=model,id=i,draw=s,task='gsm' if i in p.gsm else 'hard',
                equal_signs=eq,eq_group='eq0' if eq==0 else 'eq1' if eq==1 else 'eq2plus',
                qlen='short' if len(qs[i])<=st.median(map(len,qs.values())) else 'long',
                first_finish=short['finish'],restart=a.correct(i,r),continuation=a.correct(i,c),
                r_parsed=int(r['answer'] is not None),c_parsed=int(c['answer'] is not None),
                r_total=a.tokens(r),c_total=a.tokens(c)))
    for group in ('all','gsm','hard','short','long','eq0','eq1','eq2plus'):
        rows=[r for r in pairs if r['model']==model and group in ('all',r['task'],r['qlen'],r['eq_group'])]
        by=defaultdict(list)
        for r in rows:by[r['id']].append(r['continuation']-r['restart'])
        lo,hi=a.ci([(sum(t),len(t)) for t in by.values()])
        n=len(rows);diff=sum(sum(t) for t in by.values())
        wins=lambda v:sum(x==v for t in by.values() for x in t)
        parsed=sum(r['continuation']-r['restart'] for r in rows if r['r_parsed'] and r['c_parsed'])
        summary.append(dict(model=model,group=group,questions=len(by),eligible=n,continue_only=wins(1),restart_only=wins(-1),
            both_correct=sum(r['continuation']*r['restart'] for r in rows),both_wrong=sum(not(r['continuation'] or r['restart']) for r in rows),
            gain_pp=round(100*diff/n,3),lo=round(lo,3),hi=round(hi,3),net_both_parsed=parsed,net_parse_asymmetry=diff-parsed,
            restart_total=sum(r['r_total'] for r in rows),continue_total=sum(r['c_total'] for r in rows)))
save('ridge_check.csv',ranking);save('penalty.csv',sweep);save('pairs.csv',pairs);save('mechanism.csv',summary)
print('Verified original policy rows and budget checks. Eligible pairs:',len(pairs))
