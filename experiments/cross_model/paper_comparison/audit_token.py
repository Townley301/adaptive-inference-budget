"""Independent read-only audit. Usage: python3 -B audit_token.py [path-to-original-cross-model-results]"""
from pathlib import Path
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from repo_inputs import dataset_path, reference_path
import csv, json, random, sys
root=Path(__file__).resolve().parent
data=root/'data'
out=root/'results'/'token'
original=Path(sys.argv[1]) if len(sys.argv)>1 else None
def read(file):
    with file.open(newline='') as f:
        yield from csv.DictReader(f)
def index(path,fields):
    a={}
    for r in read(path):
        key=tuple(r[k] for k in fields.split())
        assert key not in a,(path,key)
        a[key]=r
    return a
def check(r,**vals):
    for k,v in vals.items():
        if type(v)==float:assert abs(float(r[k])-v)<1e-10,(r,k,v)
        else:assert r[k]==str(v),(r,k,v)
models=['qwen4-max','qwen4-35b-a3b']
native='uniform length route random truncated m1_net m2 m2_plus'.split()
policies=native+' d_quota d_random d_recycle d_grid z_elim z_noelim m2_reward z_elim3 z_sc sc_round_robin'.split()
caps={96,160,256,384,480}
cols='model dataset budget policy'
by_pred=index(out/'predictions.csv',cols+' id')
by_batch=index(out/'batches.csv',cols+' batch')
by_summary=index(out/'summary.csv',cols)
by_pair=index(out/'paired.csv',cols+' reference')
by_order=index(out/'order_sensitivity.csv',cols)
assert len(by_summary)==216 and len(by_batch)==2808 and len(by_pred)==55188 and len(by_pair)==456 and len(by_order)==132
@lru_cache(None)
def choices(sizes):
    rng=random.Random(42)
    return [rng.choices(range(len(sizes)),k=len(sizes)) for _ in range(2000)]
observed=Counter()
stats='calls inputs generated correct threshold_reached'.split()
for model in models:
    changed=Counter()
    for ds,n in [('gsm',200),('math',311)]:
        rows=list(map(json.loads,dataset_path(ds).read_text().splitlines()))
        assert len(set(x['id'] for x in rows))==len(rows)
        bank={r['id']:r for r in rows if r['split'] in ('test','development')}
        dev=[i for i in bank if bank[i]['split']=='development']
        ids=[i for i in bank if bank[i]['split']=='test']
        assert len(ids)==n and set(bank[i]['question'] for i in dev).isdisjoint(bank[i]['question'] for i in ids)
        random.Random(4).shuffle(ids)
        draws=index(data/f'{model}_{ds}.csv','id cap draw')
        wanted={(i,str(k),d) for i in bank for k in (caps if i in ids else [96,480]) for d in ['old','new']}
        assert wanted==draws.keys()
        for i,k,d in wanted:
            val=draws[i,k,d]
            assert int(val['inputTokens'])>0 and 0<int(val['tokens'])<=int(k) and val['finish'] in ('length','stop')
            if d=='old':
                other=draws[i,k,'new']
                assert other['inputTokens']==val['inputTokens']
                changed.update(n_pairs=1,changed_answers=int(val['answer']!=other['answer']),changed_output_lengths=int(val['tokens']!=other['tokens']))
        ref=index(reference_path(model, ds),'budget policy')
        if original:
            base=(original if model==models[0] else original/model)/ds/'full'
            assert index(base/'summary.csv','budget policy')==ref
            rp=index(base/'predictions.csv','budget policy id')
        sizes=tuple(min(20,n-j) for j in range(0,n,20))
        for b in ('160','256','384'):
            wins={}
            for p in policies:
                key=(model,ds,b,p)
                wins[p]=[]
                totals=Counter()
                for j,size in enumerate(sizes,1):
                    group=ids[(j-1)*20:j*20]
                    batch=Counter()
                    quota=0
                    for i in group:
                        r=by_pred.pop((*key,i))
                        seq=r['cap_sequence'].split('|')
                        indexed=[(k,'old' if t==2 else 'new') for t,k in enumerate(seq)]
                        attempts=[draws[i,k,d] for k,d in indexed]
                        if p in ('uniform','length','route','d_quota','d_random','d_recycle','d_grid'):
                            assert len(seq)==1
                            if p=='uniform':assert seq==[b]
                            if p in ('d_quota','d_random','d_recycle'):assert seq[0] in ('96','480')
                            quota+=int(seq[0]=='480')
                        else:
                            assert seq[0]=='96'
                            if p in ('z_sc','sc_round_robin','z_elim3'):assert seq[1:] in ([],['480'],['480','480'])
                            elif p=='m2_plus':assert len(seq)<=2 and '96' not in seq[1:]
                            else:assert seq[1:] in ([],['480'])
                        assert (r['chosen_cap'],r['chosen_draw']) in indexed
                        answer=draws[i,r['chosen_cap'],r['chosen_draw']]['answer']
                        if p in ('z_sc','sc_round_robin'):
                            votes=Counter(x['answer'] for x in attempts if x['answer'])
                            assert answer==(votes.most_common(1)[0][0] if votes else '')
                        if p in native:
                            assert answer==(attempts[-1]['answer'] or attempts[0]['answer'])
                            if original:
                                rr=rp[b,p,i]
                                assert seq==[rr['first_cap']]+([rr['retry_cap']] if int(rr['retried']) else [])
                                for col in ('answer','inputs','generated','correct','batch'):assert r[col]==rr[col]
                                observed['native_checked']+=1
                        check(r,batch=j,calls=len(seq),inputs=sum(int(a['inputTokens']) for a in attempts),
                              generated=sum(int(a['tokens']) for a in attempts),answer=answer,correct=int(answer==str(bank[i]['answer'])))
                        batch.update({c:int(r[c]) for c in stats})
                    if p in ('d_quota','d_random'):assert quota==(int(b)-96)*size//384
                    limit=int(b)*size
                    assert batch['generated']<=limit
                    check(by_batch.pop((*key,str(j))),**batch,n=size,limit=limit,remaining=limit-batch['generated'])
                    totals.update(batch)
                    wins[p].append(batch['correct'])
                check(by_summary[key],**totals,n=n,limit=n*int(b),accuracy=totals['correct']/n,
                      gain_pp=100*(totals['correct']-int(ref[b,'uniform']['correct']))/n,
                      output_per_question=totals['generated']/n,budget_used=totals['generated']/(n*int(b)))
                if p in native:
                    check(ref[b,p],**{c:totals[c] for c in stats[:-1]},n=n)
                    observed['native_summary_checked']+=1
                if key in by_order:
                    op=by_order.pop(key)
                    assert int(op['seeds'])==32 and float(op['min_accuracy'])<=totals['correct']/n<=float(op['max_accuracy'])
            for k in [k for k in by_pair if k[:3]==(model,ds,b)]:
                r=by_pair.pop(k)
                a,c=k[-2:]
                dif=[x-y for x,y in zip(wins[a],wins[c])]
                values=sorted(100*sum(dif[i] for i in draw)/sum(sizes[i] for i in draw) for draw in choices(sizes))
                delta={'delta_'+f:int(by_summary[k[:-1]][f])-int(by_summary[(*k[:3],c)][f]) for f in stats[:-1]}
                check(r,delta_pp=100*sum(dif)/n,lo_pp=values[50],hi_pp=values[1950],**delta)
    provenance=json.loads((data/'provenance.json').read_text())[model]
    for k,v in changed.items():assert v==provenance[k]
    print(model,dict(changed))
assert not by_pred and not by_pair and not by_batch and not by_order
print('PASS: 55,188 rows, 2,808 batches, 216 summaries, 456 paired differences and intervals.',dict(observed))
