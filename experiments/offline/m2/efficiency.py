"""Cached cost experiments. No sampling, no synthetic truncation."""
from collections import Counter
from study import *
def run(name,split,cap):
    part=sets[name];gs=part[split];ids=sum(gs,[])
    score=train(part['dev'],ids,False)[0]['m2']
    for b in [160,256,384]:
        for mode in ['nominal','actual','combined']:
            for policy in ['uniform','original','positive','truncated','flex','positive_flex','truncated_flex']:
                if cap==240 and 'flex' in policy:continue
                sums=Counter();pairs=[]
                for idx,g in enumerate(gs,1):
                    uniform=sum(U[i,b]['tokens'] for i in g)
                    ui=sum(U[i,b]['inputTokens'] for i in g)
                    ref=sum(U[i,b]['answer']==D[i]['answer'] for i in g)
                    comb=mode=='combined'
                    limit={'nominal':len(g)*b,'actual':uniform,'combined':uniform+ui}[mode]
                    used=sum(F[i]['tokens'] for i in g)
                    inp=sum(F[i]['inputTokens'] for i in g)
                    if used+comb*inp>limit:continue
                    order=sorted(g);random.Random(f'4:{idx}').shuffle(order)
                    selected={}
                    if policy=='uniform':
                        correct,used,inp=ref,uniform,ui
                    else:
                        for i in sorted(order,key=score.get,reverse=True):
                            if policy.startswith('positive') and score[i]<=0:continue
                            if policy.startswith('truncated') and S[i]!='truncated':continue
                            remaining=limit-used-comb*(inp+F[i]['inputTokens'])
                            choices=[cap,384,256,160] if 'flex' in policy else [cap]
                            chosen=next((x for x in choices if x<=remaining),None)
                            if chosen is None:continue
                            a=R[i] if chosen==cap else U[i,chosen]
                            assert a['inputTokens']==F[i]['inputTokens'] and a['tokens']<=chosen
                            selected[i]=a
                            used+=a['tokens'];inp+=a['inputTokens']
                            sums['short']+=int(chosen<cap)
                        correct=sum(app.outcome(F[i],selected.get(i),D[i]['answer'])['correct'] for i in g)
                        assert used+comb*inp<=limit
                    pairs.append((correct-ref,len(g)))
                    sums.update(dict(n=len(g),correct=correct,generated=used,inputs=inp,retries=len(selected)))
                if not pairs:continue
                lo,hi=ci(pairs)
                log('efficiency',dataset=name,split=split,cap=cap,budget=b,mode=mode,policy=policy,n=sums['n'],excluded=len(ids)-sums['n'],correct=sums['correct'],accuracy=100*sums['correct']/sums['n'],generated=sums['generated'],inputs=sums['inputs'],retries=sums['retries'],short=sums['short'],vs_uniform_pp=100*sum(x for x,n in pairs)/sums['n'],lo=lo,hi=hi)
for name in sets:
    for split in ['calibration','test']:run(name,split,480)
db=sqlite3.connect((src/'runs/math-integer.sqlite3').resolve().as_uri()+'?mode=ro',uri=True)
short={}
for key,payload in db.execute('select key,payload from attempts'):
    h,m,s,stage,cap,i,q=json.loads(key)
    if (h,m,s,stage,cap)==(c['request_protocol_sha256'],c['model'],c['sample_id'],'retry',240) and q==D[i]['question'].strip():
        short[i]=json.loads(payload)
db.close()
assert set(short)==set(sets['MATH311']['dev']+sum(sets['MATH311']['calibration'],[]))
for i,a in short.items():
    R[i]=a
    Y[i]=int(app.outcome(F[i],a,D[i]['answer'])['correct'])-int(F[i]['answer']==D[i]['answer'])
run('MATH311','calibration',240)
rows=tables['efficiency']
for r in rows:
    if r['policy']=='original' and r['cap']==480 and r['mode']!='combined':
        baseline=next(x for x in csv.DictReader((out/'summary.csv').open()) if x['dataset']==r['dataset'] and x['split']==r['split'] and x['policy']=='m2' and int(x['budget'])==r['budget'] and x['mode']==('standard' if r['mode']=='nominal' else 'matched'))
        assert all(int(baseline[k])==r[k] for k in ['correct','generated','inputs','n'])
with (out/'efficiency.csv').open('w',newline='') as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(len(rows))
