"""Local-only M2 study, Python 3.9+, no network. Optional argv[1] = original our-work."""
import sys,sqlite3,json,csv,random,math,re,statistics as st,hashlib
from pathlib import Path
from collections import defaultdict
out=Path(__file__).resolve().parent
root=out.parents[2]
sys.path.insert(0,str(root/'src'))
import app,experiment
src=Path(sys.argv[1]) if len(sys.argv)>1 and not sys.argv[1].startswith('--') else root/'experiments/offline/reference'
def response_counts(a):
    if 'text' in a:
        t=a['text']
        return len(t),t.count('\n'),t.count('=')
    return a['chars'],a['newlines'],a['equals']
if '--live' in sys.argv and (out/'runs/NUMERIC').exists():
    raise SystemExit('Numeric replay directory. Use a separate workspace for live calls.')
tables=defaultdict(list)
def log(file,**row):
    tables[file].append({k:round(v,5) if isinstance(v,float) else v for k,v in row.items()})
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
D,F,R,U,X,Y,S={},{},{},{},{},{},{}
sets={}
for name,tf,cf in [('GSM8K','test','calibration'),('MATH311','math-integer-test','math-integer-calibration')]:
    runs=[json.loads((src/'runs'/folder/'results.json').read_text()) for folder in [tf,cf]]
    c=runs[0]['config']
    p=root/c['dataset']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==c['dataset_sha256']
    assert hashlib.sha256((root/'src/app.py').read_bytes()).hexdigest()==c['request_protocol_sha256']
    d={x['id']:x for x in map(json.loads,p.read_text().splitlines())}
    assert not D.keys()&d.keys()
    D.update(d)
    dev=c['development_ids']
    sets[name]={'dev':dev}
    for split,run in zip(['test','calibration'],runs):
        cfg=run['config']
        assert all(c[k]==cfg[k] for k in ['model','sample_id','first_cap','retry_cap','seed','request_protocol_sha256'])
        gs=cfg['batches']
        assert set(sum(gs,[]))=={i for i in d if d[i]['split']==split}
        sets[name][split]=gs
    assert len(dev)+sum(len(sum(sets[name][s],[])) for s in ['test','calibration'])==len(d)
    assert set(dev)=={i for i in d if d[i]['split']=='development'}
    db=sqlite3.connect((src/c['cache']).resolve().as_uri()+'?mode=ro',uri=True)
    for key,payload in db.execute('select key,payload from attempts'):
        h,m,s,stage,cap,i,q=json.loads(key)
        if (h,m,s)!=(c['request_protocol_sha256'],c['model'],c['sample_id']) or i not in d or q!=d[i]['question'].strip():continue
        a=json.loads(payload)
        assert 0<a['tokens']<=cap
        if (stage,cap)==('first',96):F[i]=a
        if (stage,cap)==('retry',480):R[i]=a
        if stage=='uniform':U[i,cap]=a
    db.close()
    for i in d:
        q=d[i]['question'];t=F[i]
        S[i]=app.first_state(F[i])
        X[i]=[math.log1p(v) for v in [len(q),len(re.findall(r'\d+',q)),len(re.findall(r'[+*/=\-]',q)),F[i]['tokens'],*response_counts(t),int(F[i]['answer'] is not None)]]
        Y[i]=int(app.outcome(F[i],R[i],d[i]['answer'])['correct'])-int(F[i]['answer']==d[i]['answer'])
cols='question_chars numbers operators first_tokens response_chars newlines equals parsed_flag'.split()
def train(trainids,ids,full):
    assert not set(trainids)&set(ids)
    sd=[st.pstdev(a) or 1 for a in zip(*(X[i] for i in trainids))]
    pools={s:[j for j in trainids if S[j]==s] or trainids for s in app.STATES}
    scores=defaultdict(dict);diag=[]
    for i in ids:
        pool=pools[S[i]]
        scores['m1'][i]=sum(Y[j] for j in pool)/len(pool)
        scores['short_question'][i]=-X[i][0]
        scores['truncated'][i]=int(S[i]=='truncated')
        scores['random'][i]=0
        distances={j:[((a-b)/v)**2 for a,b,v in zip(X[i],X[j],sd)] for j in (trainids if full else pool)}
        def order(js,axes):
            return sorted(js,key=lambda j:sum(distances[j][a] for a in axes))
        def estimate(nn):
            return sum(Y[j] for j in nn)/len(nn),sum(R[j]['tokens'] for j in nn)/len(nn)
        def ratio(nn):
            g,cost=estimate(nn)
            return g/cost
        ranked=order(pool,range(8))
        gain,cost=estimate(ranked[:30])
        scores['gain'][i]=gain
        scores['cost_only'][i]=-cost
        scores['m2'][i]=gain/cost
        diag.append((i,gain,cost,scores['m1'][i],st.mean(R[j]['tokens'] for j in pool)))
        if full:
            for k in [1,5,10,15,20,40,50,75,100]:
                scores['k'+str(k)][i]=ratio(ranked[:k])
            for l,label in enumerate(cols):
                scores['drop_'+label][i]=ratio(order(pool,[a for a in range(8) if a!=l])[:30])
            scores['question_state'][i]=ratio(order(pool,range(3))[:30])
            scores['response_state'][i]=ratio(order(pool,range(3,8))[:30])
            scores['no_state_filter'][i]=ratio(order(trainids,range(8))[:30])
            scores['short_within_state'][i]=10*int(S[i]=='truncated')-X[i][0]
    return scores,diag
def evaluate(gs,b,scores,match=False,seed=4,fixed=False):
    result=defaultdict(dict)
    for idx,g in enumerate(gs,1):
        order=sorted(g);random.Random(f'{seed}:{idx}').shuffle(order)
        initial=sum(F[i]['tokens'] for i in g)
        cap=b*len(g)
        if match:
            cap=sum(U[i,b]['tokens'] for i in g)
            if initial>cap:continue
        for p,sc in scores.items():
            ranking=sorted(order,key=sc.get,reverse=True)
            limit=(cap-initial)//480 if fixed else None
            selected=experiment.allocate(ranking,initial,cap,480,R.get,limit)
            assert initial+sum(a['tokens'] for a in selected.values())<=cap
            for i in g:
                a=app.outcome(F[i],selected.get(i),D[i]['answer'])
                result[p][i]=(int(a['correct']),a['tokens'],a['inputTokens'],int(i in selected),int(a['change']=='救回'),int(a['change']=='改错'))
        if (g[0],b) in U:
            for i in g:
                a=U[i,b];result['uniform'][i]=(int(a['answer']==D[i]['answer']),a['tokens'],a['inputTokens'],0,0,0)
    return result
def total(a,j=0):return sum(x[j] for x in a.values())
def report(split,gs,b,scores,mode='standard'):
    z=evaluate(gs,b,scores,mode=='matched',fixed=mode=='fixed')
    meta=dict(dataset=name,split=split,mode=mode,budget=b)
    if not z:
        log('excluded',**meta,excluded_batches=len(gs))
        return
    n=len(z['m2'])
    for p,a in z.items():
        log('summary',**meta,policy=p,n=n,excluded=sum(map(len,gs))-n,correct=total(a),accuracy=100*total(a)/n,generated=total(a,1),inputs=total(a,2),retried=total(a,3),rescued=total(a,4),spoiled=total(a,5))
    for p in ['m1','gain','uniform','short_within_state','cost_only','k5','k100','question_state','response_state','no_state_filter']:
        if p not in z:continue
        pairs=[(sum(z['m2'][i][0]-z[p][i][0] for i in g),len(g)) for g in gs if g[0] in z[p]]
        lo,hi=ci(pairs)
        log('contrasts',**meta,reference=p,batches=len(pairs),n=n,m2_minus_ref_pp=100*sum(x for x,_ in pairs)/n,lo=lo,hi=hi)
    if mode=='standard' and split=='test':
        for row in csv.DictReader((out.parent/'results.csv').open()):
            if row['dataset']==name and int(row['budget'])==b and row['policy'] in ('m2','m1_net','gain_only','uniform','random','truncated'):
                a=z[{'m1_net':'m1','gain_only':'gain'}.get(row['policy'],row['policy'])]
                assert [total(a,j) for j in range(4)]==[int(row[k]) for k in ('correct','generated','inputs','retries')]
    return z
def diagnostics(split,rows):
    for state in ['all','truncated','parsed']:
        a=[r for r in rows if state=='all' or S[r[0]]==state]
        if not a:continue
        for label,j in [('state',3),('knn',1)]:
            log('prediction',dataset=name,split=split,state=state,method=label,n=len(a),gain_mse=st.mean((r[j]-Y[r[0]])**2 for r in a),cost_mae=st.mean(abs(r[j+1]-R[r[0]]['tokens']) for r in a))
if __name__ == '__main__':
    for name,part in sets.items():
        other=next(k for k in sets if k!=name)
        for split in ['calibration','test']:
            gs=part[split];ids=sum(gs,[])
            scores,diag=train(part['dev'],ids,True)
            diagnostics(split,diag)
            transfer,_=train(sets[other]['dev'],ids,False)
            for b in [160,256,384]:
                report(split,gs,b,scores)
                report(split,gs,b,transfer,'transfer')
                small={k:scores[k] for k in ['m1','gain','m2']}
                report(split,gs,b,small,'matched')
                fixed=report(split,gs,b,small,'fixed')
                assert len({total(fixed[k],3) for k in small})==1
                if split=='test':
                    for size in [10,20,40]:
                        for seed in range(30):
                            shuffled=ids.copy();random.Random(seed).shuffle(shuffled)
                            z=evaluate(batches(shuffled,size),b,small)
                            log('regroup',dataset=name,budget=b,size=size,seed=seed,n=len(ids),**{p:total(z[p]) for p in small})
        order=part['dev'].copy();random.Random(42).shuffle(order)
        scores=defaultdict(dict);gs=[];diag=[]
        for l in range(5):
            hold=order[l::5];trainids=[j for j in part['dev'] if j not in hold]
            fold,rows=train(trainids,hold,True)
            gs.extend(batches(hold));diag.extend(rows)
            for k,v in fold.items():scores[k].update(v)
        diagnostics('dev_oof',diag)
        for b in [160,256,384]:report('dev_oof',gs,b,scores)
    for ds in sets:
        for b in [160,256,384]:
            for size in [10,20,40]:
                rows=[r for r in tables['regroup'] if (r['dataset'],r['budget'],r['size'])==(ds,b,size)]
                for ref in ['m1','gain']:
                    v=[100*(r['m2']-r[ref])/r['n'] for r in rows]
                    log('stability',dataset=ds,budget=b,size=size,ref=ref,mean_pp=st.mean(v),sd_pp=st.stdev(v),wins=sum(x>0 for x in v),ties=v.count(0),losses=sum(x<0 for x in v))
    for key,rows in tables.items():
        with (out/(key+'.csv')).open('w',newline='') as fh:
            w=csv.DictWriter(fh,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print(key,len(rows))
