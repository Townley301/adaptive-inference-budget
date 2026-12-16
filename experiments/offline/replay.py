"""Offline replay. Run python3 -B experiments/offline/replay.py [original our-work folder]."""
import csv,hashlib,json,math,random,re,sqlite3,statistics as st,sys
from pathlib import Path
from collections import defaultdict,Counter
out=Path(__file__).resolve().parent
root=out.parents[1]
src=Path(sys.argv[1]) if len(sys.argv)>1 else root/'experiments/offline/reference'
sys.path.insert(0,str(root/'src'))
import app,experiment
def response_counts(a):
    if 'text' in a:
        t=a['text']
        return len(t),t.count('\n'),t.count('=')
    return a['chars'],a['newlines'],a['equals']
tables=defaultdict(list)
def add(table,**row):
    tables[table].append(dict(dataset=name,**row))
def interval(pairs):
    rng=random.Random(42)
    sims=[]
    for _ in range(4000):
        draw=rng.choices(pairs,k=len(pairs))
        n=sum(x[1] for x in draw)
        if n:sims.append(100*sum(x[0] for x in draw)/n)
    sims.sort()
    return dict(lo_pp=round(sims[len(sims)//40],3),hi_pp=round(sims[39*len(sims)//40],3))
def features(i):
    q=data[i]['question']
    t=f[i]
    return [math.log1p(v) for v in [len(q),len(re.findall(r'\d+',q)),len(re.findall(r'[+*/=\-]',q)),f[i]['tokens'],*response_counts(t),int(f[i]['answer'] is not None)]]
def predict():
    # Within-state nearest neighbors. Only development labels and costs enter training.
    x={i:features(i) for i in dev+test}
    sd=[st.pstdev(col) or 1 for col in zip(*(x[i] for i in dev))]
    for i in test:
        pool=[j for j in dev if state[j]==state[i]] or dev
        nn=sorted(pool,key=lambda j:sum(((a-b)/s)**2 for a,b,s in zip(x[i],x[j],sd)))[:30]
        gain=sum(delta[j] for j in nn)/len(nn)
        cost=st.mean(r[j]['tokens'] for j in nn)
        score[i]=gain,gain/cost
def replay(groups,b,extended=True):
    res=defaultdict(dict)
    for k,g in enumerate(groups,1):
        ranks=experiment.ranks_for({i:f[i] for i in g},run['development_rates'],c['seed'],k)
        initial=sum(f[i]['tokens'] for i in g)
        if extended:
            for j,p in enumerate(['gain_only','m2']):
                ranks[p]=sorted(ranks['random'],key=lambda i:-score[i][j])
        else:
            # Unit positive gains. The cheapest k-1 must fit before reserving 480 for the last.
            ranks['oracle']=sorted([i for i in g if delta[i]>0],key=lambda i:r[i]['tokens'])
        for p,order in ranks.items():
            sel=experiment.allocate(order,initial,b*len(g),480,r.get)
            assert initial+sum(v['tokens'] for v in sel.values())<=b*len(g)
            for i in g:
                z=app.outcome(f[i],sel.get(i),data[i]['answer'])
                res[p][i]=(int(z['correct']),z['tokens'],int(i in sel),z['answer'],z['inputTokens'])
        for i in g:
            a=cache['uniform',b,i]
            res['uniform'][i]=(int(a['answer']==data[i]['answer']),a['tokens'],0,a['answer'],a['inputTokens'])
    return res
def total(rows,j=0):
    return sum(v[j] for v in rows.values())
for name,folder in [('GSM8K','test'),('MATH311','math-integer-test')]:
    run=json.loads((src/'runs'/folder/'results.json').read_text())
    c=run['config']
    path=root/c['dataset']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==c['dataset_sha256']
    data={x['id']:x for x in map(json.loads,path.read_text().splitlines())}
    groups=c['batches'];dev=c['development_ids'];test=sum(groups,[])
    assert len(set(dev+test))==len(dev+test)
    cache={}
    db=sqlite3.connect((src/c['cache']).resolve().as_uri()+'?mode=ro',uri=True)
    for key,payload in db.execute('select key,payload from attempts'):
        h,m,s,stage,cap,i,q=json.loads(key)
        if [h,m,s]==[c['request_protocol_sha256'],c['model'],c['sample_id']] and i in data and q==data[i]['question'].strip():
            a=json.loads(payload)
            assert 0<a['tokens']<=cap
            cache[stage,cap,i]=a
    db.close()
    f={i:cache['first',96,i] for i in dev+test}
    r={i:cache['retry',480,i] for i in dev+test}
    state={i:app.first_state(f[i]) for i in f}
    delta={i:int(app.outcome(f[i],r[i],data[i]['answer'])['correct'])-int(f[i]['answer']==data[i]['answer']) for i in f}
    for label,rate in run['development_rates'].items():
        add('states',state=label,test_n=sum(state[i]==label for i in test),**rate)
    base={}
    for b in c['budget_per_question']:
        z=replay(groups,b,False)
        base[b]=z
        for row in run['summary']:
            if row['budget_per_question']==b and row['mode']=='budget_only':
                a=z[row['policy']]
                assert [total(a,j) for j in (0,1,2,4)]==[row[t] for t in ('correct','generated_tokens','retried','input_tokens')]
        if name=='MATH311':
            for l in range(1,6):
                ids=[i for i in test if data[i]['level']==l]
                u,v=[sum(z[p][i][0] for i in ids) for p in ('uniform','m1_net')]
                pairs=[(sum(z['m1_net'][i][0]-z['uniform'][i][0] for i in g if i in ids),sum(i in ids for i in g)) for g in groups]
                add('difficulty',budget=b,level=l,n=len(ids),uniform=u,m1=v,delta_pp=round(100*(v-u)/len(ids),3),**interval(pairs))
        for p in ['m1_rescue','m1_net']:
            add('ablation',budget=b,policy=p,**{key:sum(z[p][i][j]!=z['truncated'][i][j] for i in test) for key,j in [('selection_diff',2),('answer_diff',3)]})
    score={}
    predict()
    for b,z in base.items():
        z.update(replay(groups,b))
        ref=z['m1_net']
        for p,a in z.items():
            pairs=[(sum(a[i][0]-ref[i][0] for i in g),len(g)) for g in groups]
            add('results',budget=b,policy=p,n=len(test),correct=total(a),accuracy_pct=round(100*total(a)/len(test),3),generated=total(a,1),inputs=total(a,4),retries=total(a,2),vs_m1_pp=round(100*(total(a)-total(ref))/len(test),3),**interval(pairs))
        for level in ([1,2,3,4,5,None] if name=='MATH311' else [None]):
            ids={i for i in test if level is None or data[i]['level']==level}
            counts={p:sum(z[p][i][0] for i in ids) for p in ('uniform','m1_net','gain_only','m2')}
            pairs=[(sum(z['m2'][i][0]-z['gain_only'][i][0] for i in g if i in ids),sum(i in ids for i in g)) for g in groups]
            add('cost_effect',budget=b,level=level or 'all',n=len(ids),**counts,m2_minus_gain_pp=round(100*(counts['m2']-counts['gain_only'])/len(ids),3),**interval(pairs))
        values=[]
        for seed in range(30):
            ids=test.copy();random.Random(seed).shuffle(ids)
            v=replay([ids[j:j+20] for j in range(0,len(ids),20)],b)
            row={p:total(v[p]) for p in ['m1_net','gain_only','m2','uniform','truncated']}
            add('seeds',budget=b,seed=seed,**row)
            values.append(row)
        diffs=[100*(x['m2']-x['m1_net'])/len(test) for x in values]
        add('stability',budget=b,mean_pp=round(st.mean(diffs),3),sd_pp=round(st.stdev(diffs),3),wins=sum(d>0 for d in diffs),ties=diffs.count(0),losses=sum(d<0 for d in diffs))
for key,rows in tables.items():
    with (out/(key+'.csv')).open('w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
