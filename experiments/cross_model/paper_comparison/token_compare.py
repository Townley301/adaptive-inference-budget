"""Matched token replay on the two Qwen4 models. All inputs are local numeric observations.
Usage: python3 -B token_compare.py [root]. No API calls. See README.md for protocol.
"""
import argparse, csv, json, math, random, statistics as st
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
import same_cap
from repo_inputs import dataset_path, reference_path, replay_module

MODELS=('qwen4-max','qwen4-35b-a3b')
BUDGETS=(160,256,384)
CAPS=(480,384,256,160,96)
NATIVE=('uniform','length','route','random','truncated','m1_net','m2','m2_plus')
ALL=NATIVE+('d_quota','d_random','d_recycle','d_grid','z_elim','z_noelim','m2_reward','z_elim3','z_sc','sc_round_robin')
CONTRASTS=(('route','d_quota'),('route','d_recycle'),('route','d_grid'),('d_grid','d_quota'),
           ('d_quota','d_random'),('d_recycle','d_quota'),('d_grid','d_recycle'),('route','length'),
           ('m2','z_elim'),('m2_plus','z_elim'),('m2','z_sc'),('m2_plus','z_sc'),('m2','z_elim3'),
           ('m2_reward','z_elim'),('z_elim','z_noelim'),('z_sc','sc_round_robin'),
           ('route','z_elim'),('route','z_sc'),('m2','d_grid'),('m2','d_quota'),('m2_plus','d_grid'))
ORDER_CHECK=('d_random','z_elim','z_noelim','z_elim3','z_sc','sc_round_robin','m2','m2_plus','route','d_grid','m2_reward')

def rows(file):
    with file.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def save(path,items):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(items)

def load(root,model,ds):
    bank={r['id']:r for r in map(json.loads,dataset_path(ds).read_text().splitlines()) if r['split']!='calibration'}
    dev=[i for i in bank if bank[i]['split']=='development']
    test=[i for i in bank if bank[i]['split']=='test']
    assert len(bank)==len(dev)+len(test) and set(dev).isdisjoint(test)
    random.Random(4).shuffle(test)
    gold={i:bank[i].pop('answer') for i in test}  # isolate all test labels before any fitting or allocation
    cache={}
    for r in rows(root/'data'/f'{model}_{ds}.csv'):
        i,k,d=r['id'],int(r['cap']),r['draw']
        assert i in bank and (i,k,d) not in cache
        item=dict(cap=k,draw=d,answer=int(r['answer']) if r['answer'] else None,finish=r['finish'],
                  tokens=int(r['tokens']),inputTokens=int(r['inputTokens']))
        if d=='new': item['text']=same_cap.TextCounts(r)
        assert item['finish'] in ('length','stop') and 0<item['tokens']<=k and item['inputTokens']>0
        cache[i,k,d]=item
    assert set(cache)=={(i,k,d) for i in bank for k in (CAPS if i in gold else (96,480)) for d in ('new','old')}
    return bank,dev,test,cache,gold

def preference(bank,dev,ids,cache,draws=("new","old")):
    """Damani et al. Eqs. 6 and 8. Bounded preference, query-only ridge, unit upgrade."""
    x={i:same_cap.query_features(bank[i]['question']) for i in dev+ids}
    cols=list(zip(*(x[i] for i in dev)))
    moments=[(st.mean(c),st.pstdev(c) or 1.) for c in cols]
    z={i:tuple((v-m)/s for v,(m,s) in zip(x[i],moments)) for i in x}
    def y(i):
        def correct(k,d):return int(cache[i,k,d]['answer']==bank[i]['answer'])
        return st.mean(1/(1+math.exp(correct(96,d)-correct(480,d))) for d in draws)
    labels={i:y(i) for i in dev}
    intercept=st.mean(labels.values())
    h=[[sum(z[i][a]*z[i][b] for i in dev)+10*(a==b) for b in range(3)] for a in range(3)]
    rhs=[sum(z[i][a]*(labels[i]-intercept) for i in dev) for a in range(3)]
    beta=same_cap.solve(h,rhs)
    return {i:intercept+sum(a*b for a,b in zip(beta,z[i])) for i in ids}

def prepare(root,bank,dev,ids,cache):
    replay_qwen = replay_module()
    f={i:cache[i,96,'new'] for i in bank}
    long={i:cache[i,480,'new'] for i in dev}
    scores,_=replay_qwen.fit(bank,dev,ids,f,long)
    scores['preference']=preference(bank,dev,ids,cache)
    scorers={k:same_cap.make_reward(bank,dev,*({i:cache[i,k,d] for i in dev} for d in ('new','old'))) for k in (96,480)}
    @lru_cache(None)
    def grade(i,k,d):return scorers[k](i,cache[i,k,d])
    return scores,grade

def play(policy,g,idx,b,scores,grade,cache,seed=4,threshold=.97):
    # seed 4 uses precisely the ordering in replay_qwen.py. Decisions never read a future output.
    order=sorted(g)
    random.Random(f'{seed}:{idx}').shuffle(order)
    left=b*len(g)
    history={i:[] for i in g}
    chosen={}; removed=set()
    def draw(i,k,d='new'):
        nonlocal left
        assert k<=left and all((p['cap'],p['draw'])!=(k,d) for p in history[i])
        a=cache[i,k,d]
        history[i].append(a)
        left-=a['tokens']
        return a
    if policy in ('uniform','length','route','d_quota','d_random','d_recycle','d_grid'):
        key='preference' if policy.startswith('d_') else policy
        if policy not in ('d_random','uniform'):order.sort(key=scores[key].get,reverse=True)
        quota=len(g)*(b-96)//(480-96)
        for t,i in enumerate(order):
            room=left-96*(len(g)-1-t)
            if policy=='uniform':k=b
            elif policy in ('d_quota','d_random'):k=480 if t<quota else 96
            elif policy=='d_recycle': k=480 if room>=480 else 96
            else:k=next(j for j in CAPS if j<=room)
            chosen[i]=draw(i,k)
    elif policy in ('random','truncated','m1_net','m2','m2_plus'):
        for i in g:chosen[i]=draw(i,96)
        key='m2' if policy=='m2_plus' else policy
        order.sort(key=scores[key].get,reverse=True)
        for i in order:
            if policy=='m2_plus' and scores['m2'][i]<=0:break
            options=(480,384,256,160) if policy=='m2_plus' else (480,)
            k=next((v for v in options if v<=left),None)
            if k is None:break
            a=draw(i,k)
            if a['answer'] is not None:chosen[i]=a
    else:
        # Zuo and Zhu, Algorithm 1 with K=1. Tie handling uses a strict score increase.
        # 96 -> 480 -> optional second distinct 480 draw. The final incomplete round stops at budget.
        use_sc=policy in ('z_sc','sc_round_robin')
        schedule=[(96,'new'),(480,'new')]
        if policy in ('z_elim3','z_sc','sc_round_robin'):schedule.append((480,'old'))
        best={}
        for t,(k,d) in enumerate(schedule):
            if t and policy=='m2_reward':order.sort(key=scores['m2'].get,reverse=True)
            for i in order:
                if i in removed: continue
                if left<k:break
                a=draw(i,k,d)
                if use_sc:
                    votes=Counter(r['answer'] for r in history[i] if r['answer'] is not None)
                    ans,n=votes.most_common(1)[0] if votes else (None,0)
                    chosen[i]=next(r for r in history[i] if r['answer']==ans)
                    if policy=='z_sc' and n>=2 and 2*n>len(history[i]):removed.add(i)
                else:
                    score=grade(i,k,d)
                    if score>best.get(i,-1):
                        best[i]=score
                        chosen[i]=a
                    if policy!='z_noelim' and score>=threshold:removed.add(i)
    assert left>=0 and len(chosen)==len(g)
    assert sum(a['tokens'] for v in history.values() for a in v)+left==b*len(g)
    return [dict(batch=idx,id=i,answer=chosen[i]['answer'],calls=len(history[i]),
                 inputs=sum(a['inputTokens'] for a in history[i]),generated=sum(a['tokens'] for a in history[i]),
                 cap_sequence='|'.join(str(a['cap']) for a in history[i]),chosen_cap=chosen[i]['cap'],
                 chosen_draw=chosen[i]['draw'],threshold_reached=int(i in removed)) for i in g]

@lru_cache(None)
def resamples(sizes):
    rng=random.Random(42)
    draws=[]
    for _ in range(2000):
        d=rng.choices(range(len(sizes)),k=len(sizes))
        draws.append((d,sum(sizes[j] for j in d)))
    return draws

def run(root):
    out=root/'results/token'
    out.mkdir(exist_ok=True,parents=True)
    preds=[]; batches=[]; summary=[]; pairs=[]; robustness=[]; extra=[]
    for model in MODELS:
        for ds in ('gsm','math'):
            bank,dev,ids,cache,gold=load(root,model,ds)
            scores,grade=prepare(root,bank,dev,ids,cache)
            one_scores=dict(scores,preference=preference(bank,dev,ids,cache,("new",)))
            one_scorers={k:same_cap.make_reward(bank,dev,{i:cache[i,k,'new'] for i in dev}) for k in (96,480)}
            @lru_cache(None)
            def single_grade(i,k,d):return one_scorers[k](i,cache[i,k,d])
            groups=[ids[t:t+20] for t in range(0,len(ids),20)]
            sizes=tuple(map(len,groups))
            ref={(int(r['budget']),r['policy']):r for r in rows(reference_path(model, ds))}
            for b in BUDGETS:
                def simulate(policy,seed):
                    return [play(policy,g,j,b,scores,grade,cache,seed) for j,g in enumerate(groups,1)]
                results={p:simulate(p,4) for p in ALL}
                prefix=dict(model=model,dataset=ds,budget=b)
                wins={};summaries={}
                for p,group_results in results.items():
                    meta=dict(**prefix,policy=p)
                    wins[p]=[]
                    by_p=[]
                    for j,group in enumerate(group_results,1):
                        assert [r['id'] for r in group]==groups[j-1]
                        for r in group:
                            r['correct']=int(r['answer']==gold[r['id']])
                            preds.append(dict(**meta,**r))
                        stats={k:sum(r[k] for r in group) for k in ('calls','inputs','generated','correct','threshold_reached')}
                        limit=b*len(group)
                        assert stats['generated']<=limit
                        wins[p].append(stats['correct'])
                        by_p.append(dict(**meta,batch=j,n=len(group),limit=limit,remaining=limit-stats['generated'],**stats))
                    batches.extend(by_p)
                    totals={k:sum(row[k] for row in by_p) for k in ('n','limit','calls','inputs','generated','correct','threshold_reached')}
                    if p in NATIVE:
                        assert all(int(ref[b,p][key])==totals[key] for key in ('n','calls','inputs','generated','correct')),(meta,totals)
                    result=dict(**meta,**totals,accuracy=totals['correct']/len(ids),gain_pp=100*(totals['correct']-int(ref[b,'uniform']['correct']))/len(ids),
                                output_per_question=totals['generated']/len(ids),budget_used=totals['generated']/totals['limit'])
                    summary.append(result);summaries[p]=result
                for p,ref_p in CONTRASTS+tuple((p,'uniform') for p in ALL if p!='uniform'):
                    dif=[a-c for a,c in zip(wins[p],wins[ref_p])]
                    samples=sorted(100*sum(dif[j] for j in draw)/n for draw,n in resamples(sizes))
                    changes={'delta_'+k:summaries[p][k]-summaries[ref_p][k] for k in ('calls','inputs','generated','correct')}
                    pairs.append(dict(**prefix,policy=p,reference=ref_p,delta_pp=100*sum(dif)/len(ids),lo_pp=samples[50],hi_pp=samples[1950],**changes))
                for ndev,sc,gr in [(1,one_scores,single_grade),(2,scores,grade)]:
                    for p in ('d_grid','d_quota','z_elim','z_elim3','m2_reward'):
                        for threshold in ((.97,.98,.99,1.0) if p.startswith('z_') else (.97,)):
                            runs=[play(p,g,j,b,sc,gr,cache,4,threshold) for j,g in enumerate(groups,1)]
                            correct=sum(r['answer']==gold[r['id']] for group in runs for r in group)
                            totals={k:sum(r[k] for group in runs for r in group) for k in ('calls','inputs','generated')}
                            if ndev==2 and threshold==.97:assert correct==summaries[p]['correct']
                            extra.append(dict(**prefix,policy=p,dev_draws=ndev,threshold=threshold if not p.startswith('d_') else '',
                                              n=len(ids),correct=correct,accuracy=correct/len(ids),**totals))
                for p in ORDER_CHECK:
                    counts=[];gens=[]
                    for seed in range(32):
                        more=simulate(p,seed)
                        counts.append(sum(r['answer']==gold[r['id']] for group in more for r in group))
                        gens.append(sum(r['generated'] for group in more for r in group))
                    assert counts[4]==summaries[p]['correct']
                    robustness.append(dict(**prefix,policy=p,seeds=32,mean_accuracy=st.mean(counts)/len(ids),min_accuracy=min(counts)/len(ids),
                                           max_accuracy=max(counts)/len(ids),mean_generated=st.mean(gens)))
            print('Verified original eight policies, quotas and budgets:',model,ds,flush=True)
    for name,items in [('summary',summary),('batches',batches),('predictions',preds),('paired',pairs),('order_sensitivity',robustness),('settings',extra)]:
        save(out/f'{name}.csv',items)
        print(name,len(items))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',nargs='?',type=Path,default=Path(__file__).resolve().parent)
    run(ap.parse_args().root.resolve())
