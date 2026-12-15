"""Replay previous policies on M4 batches without private text, keys or network.

Run in the checkout with python -B previous_vs_m4.py to check the published CSV.
Use --write only to replace it with a fresh offline replay.
"""
import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

m4 = Path(__file__).resolve().parent
cross = m4.parent
paper = cross / 'paper_comparison'
sys.path.insert(0, str(paper))
import token_compare as t
import same_cap
from repo_inputs import replay_module

# Load the earlier replay with its own src/app.py for answer replacement.
old = replay_module()
from analysis import ci


def candidates_for(model, historic, dev, test):
    features = {}
    for row in t.rows(m4 / 'results/short_features.csv'):
        if row['model'] != model:
            continue
        key = (row['id'], int(row['draw']))
        assert key not in features
        counts = same_cap.TextCounts(row)
        assert 0 <= counts.count('\n') + counts.count('=') <= len(counts)
        features[key] = counts
    assert set(features) == {(i,s) for i in test for s in range(5)}

    # The same 400 development responses already have features in paper_comparison.
    candidates = {}
    matched = set()
    for r in t.rows(m4 / 'results/observations' / f'{model}.csv'):
        if r['stage'] != 'solve':
            continue
        i, k, s = r['id'], int(r['cap']), int(r['draw'])
        item = dict(cap=k, draw='new', finish=r['finish'], tokens=int(r['tokens']),
                    inputTokens=int(r['inputTokens']), answer=int(r['answer']) if r['answer'] else None)
        assert k in (96,480) and 0 < item['tokens'] <= k and item['inputTokens'] > 0
        if i in dev:
            assert s == 0 and (i,k) not in matched
            assert all(historic[i,k,'new'][f] == value for f,value in item.items())
            matched.add((i,k))
        else:
            assert i in test and (i,k,s) not in candidates and 0 <= s < 5
            if k == 96:
                item['text'] = features[i,s]
            candidates[i,k,s] = item
    assert len(matched) == 400 and len(candidates) == 2000
    return candidates


def evaluate():
    questions=json.loads((m4/'questions.json').read_text())
    bank={q['id']:q.copy() for part in questions.values() for q in part}
    dev=[q['id'] for q in questions['dev']]
    test=[q['id'] for q in questions['test']]
    gold={i:bank[i].pop('answer') for i in test}
    assert len(bank)==400 and len(test)==len(dev)==200
    random.Random(7608).shuffle(test)
    groups=[test[j:j+20] for j in range(0,200,20)]
    def data(name):
        return t.rows(m4/'results/5draw/compare'/(name+'.csv'))
    batches=[r for r in data('paired_batches') if r['dataset']=='mixed' and r['limit']=='256']
    allocation=data('allocation_compare')
    comparisons=[]
    for model,key in zip(t.MODELS,('max','b35')):
        historic={}
        old_dev=set()
        old_text=set()
        for dataset in ('gsm','math'):
            db,dd,tt,cc,_=t.load(paper,model,dataset)
            old_dev.update(dd)
            old_text.update(r['question'].strip() for r in db.values())
            for i in dd:
                if i in dev:
                    assert all(db[i][f]==bank[i][f] for f in ('question','answer'))
                    for k in (96,480):
                        for d in ('new','old'):
                            historic[i,k,d]=cc[i,k,d]
        assert old_dev.intersection(dev)==set(dev)
        assert not {bank[i]['question'].strip() for i in test}.intersection(old_text)
        assert len(historic)==800
        candidates = candidates_for(model, historic, dev, test)
        correct={}
        totals={}
        for row in allocation:
            p=row['policy']
            rr=sorted([r for r in batches if r['policy']==p],key=lambda r:int(r['batch']))
            correct[p]=[int(round(5*float(r[key+'_correct']))) for r in rr]
            assert len(correct[p])==10 and abs(sum(correct[p])/10-float(row[key+'_accuracy']))<1e-7
            totals[p]=[float(row[key+'_'+f]) for f in ('calls','inputs','generated')]
        cases=['m2','truncated','random','z_elim','d_recycle','m2_reward','z_elim_1dev','d_recycle_1dev']
        hist={p:[0]*10 for p in cases}
        used={p:[0]*3 for p in cases}
        for draw in range(5):
            cache={**historic,**{(i,k,'new'):candidates[i,k,draw] for i in test for k in (96,480)}}
            scores,grade=t.prepare(paper,bank,dev,test,cache)
            score1=dict(scores,preference=t.preference(bank,dev,test,cache,('new',)))
            scorer={k:same_cap.make_reward(bank,dev,{i:cache[i,k,'new'] for i in dev}) for k in (96,480)}
            def grade1(i,k,d):return scorer[k](i,cache[i,k,d])
            assert all('answer' not in bank[i] for i in test)
            for j,g in enumerate(groups,1):
                for p in cases:
                    single=p.endswith('_1dev')
                    rows=t.play(p.removesuffix('_1dev'),g,j,256,score1 if single else scores,grade1 if single else grade,cache)
                    assert [r['id'] for r in rows]==g
                    assert sum(r['generated'] for r in rows)<=5120
                    hist[p][j-1]+=sum(r['answer']==gold[r['id']] for r in rows)
                    for h,field in enumerate(('calls','inputs','generated')):
                        used[p][h]+=sum(r[field] for r in rows)
                    if p=='m2':
                        order=sorted(g)
                        random.Random(f'4:{j}').shuffle(order)
                        order.sort(key=scores['m2'].get,reverse=True)
                        left=5120-sum(cache[i,96,'new']['tokens'] for i in g)
                        retry={}
                        for i in order:
                            if left<480:break
                            retry[i]=cache[i,480,'new']
                            left-=retry[i]['tokens']
                        for r in rows:
                            i=r['id']
                            want=old.app.outcome(cache[i,96,'new'],retry.get(i),gold[i])
                            assert (want['answer'],want['tokens'],want['inputTokens'])==(r['answer'],r['generated'],r['inputs'])
        correct.update(hist)
        totals.update({p:[n/5 for n in v] for p,v in used.items()})
        for p,counts in correct.items():
            calls,inp,out=totals[p]
            row=dict(model=model,policy=p,unique_questions=200,draws=5,correct_out_of_1000=sum(counts),accuracy_pct=sum(counts)/10,
                     calls_per_draw=calls,inputs_per_draw=inp,outputs_per_draw=out,total_tokens_per_draw=round(inp+out,1))
            for base in ('direct','m2','z_elim','d_recycle','m4_continue','all_continue'):
                pairs=[(a-b,100) for a,b in zip(counts,correct[base])]
                lo,hi=ci(pairs)
                row['minus_'+base+'_pp']=(sum(counts)-sum(correct[base]))/10
                row['minus_'+base+'_lo']=round(lo,4)
                row['minus_'+base+'_hi']=round(hi,4)
            comparisons.append(row)
    return comparisons


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O to keep verification enabled.')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Rebuild the comparison CSV')
    args = parser.parse_args()
    rows = evaluate()
    target = m4 / 'results/previous_vs_m4.csv'
    if args.write:
        t.save(target, rows)
    else:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / target.name
            t.save(path, rows)
            if path.read_text(encoding='utf8') != target.read_text(encoding='utf8'):
                raise ValueError('Previous policy replay differs from published results')
    print('Wrote' if args.write else 'Verified', len(rows), 'model-policy rows on M4 batches.')
