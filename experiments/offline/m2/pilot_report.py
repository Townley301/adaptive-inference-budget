"""Offline analysis; all request-dependent inputs are read from the completed cache."""
import csv,json,math,random,re,statistics as st
from collections import Counter,defaultdict
from functools import lru_cache
import pilot_collect as p
import pilot_rewrite as rewrite
from study import batches,out,ci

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
def qx(q):
    if q in p.D and 'features' in p.D[q]:return [math.log1p(v) for v in p.D[q]['features']]
    return [math.log1p(n) for n in (len(q),len(re.findall(r'\d+',q)),len(re.findall(r'[+*/=\-]',q)))]

def curves(ids,label,caps,n):
    for k in caps:
        values=[];used=[];cut=0
        for s in range(n):
            z=[p.get(i,k,s) for i in ids];values.append(sum(correct(i,a) for i,a in zip(ids,z))*100/len(ids))
            used.extend(map(tokens,z));cut+=sum(a['finish']=='length' for a in z)
        log('curve',dataset=label,cap=k,n=len(ids),samples=n,accuracy=st.mean(values),sd=st.stdev(values) if n>1 else '',mean_total=st.mean(used),cut_pct=100*cut/len(used),runs=';'.join(f'{v:.2f}' for v in values))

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
        order.sort(key=lambda i:-(p.D[i]['features'][0] if questions[i]==i else len(questions[i])) if policy=='length' else pred[i][0],reverse=True)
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
            for policy in ['direct','m4','all']+(['uniform','route2','length'] if k==96 and mode=='restart' else []):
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

def resume_pairs(ids,label):
    rows=[]
    for i in ids:
        for s in range(5):
            a=p.get(i,96,s)
            if not ok(a):rows.append((i,a,p.get(i,480,s),p.resume(i,s)))
    for pos,mode in [(2,'restart'),(3,'continue')]:
        log('resume',dataset=label,mode=mode,pairs=len(rows),correct=sum(correct(t[0],t[pos]) for t in rows),
            generated=sum(t[pos]['tokens'] for t in rows),inputs=sum(t[pos]['inputTokens'] for t in rows),total=sum(tokens(t[pos]) for t in rows),
            exclusive=sum(correct(t[0],t[pos]) and not correct(t[0],t[5-pos]) for t in rows))

def rewrite_audit(offline=False):
    if offline:
        ids=p.gsm[:50]+p.hard[:50];random.Random(7608).shuffle(ids)
        vs={i:{'original':p.D[i]['question'],'padded_half':('The following exercise is printed on a page with a plain border. The page is lying on a desk in a quiet room. None of this context affects the mathematical conditions. ' if j%2 else '')+p.D[i]['question']} for j,i in enumerate(ids)}
    else:ids,vs=rewrite.load()
    for variant in (['padded_half'] if offline else ['compact','verbose','padded']):
        subset=[i for i in ids if variant in vs[i]]
        if not subset:continue
        original={i:vs[i]['original'] for i in subset}
        for condition in (['original','ranking_only'] if offline else ['original','ranking_only','real']):
            qs={i:vs[i][variant] if condition!='original' else original[i] for i in subset}
            pred=fit(neighborhood(subset,qs),96,'restart')
            def fetch(i,k,s):return p.get(i,k,s,variant,qs[i]) if condition=='real' else p.get(i,k,s)
            if condition=='original':base={}
            for policy in ('uniform','length','route2','m4'):
                z,actions=replay(subset,qs,96,0,policy,pred,fetch,b=256)
                if condition=='original':base[policy]=actions
                c,t,_,_,_=map(sum,zip(*z))
                log('rewrite',variant=variant,condition=condition,policy=policy,n=len(subset),mean_chars=st.mean(map(len,qs.values())),correct=c,accuracy=100*c/len(subset),changed_actions=sum(actions[i]!=base[policy][i] for i in subset),tokens=t)

if __name__=='__main__':
    assert not p.live
    p.setup();p.get=lru_cache(None)(p.get);p.resume=lru_cache(None)(p.resume)
    for label,ids in [('hard',p.hard),('gsm',p.gsm)]:
        curves(ids,label,p.curve,5);resume_pairs(ids,label)
    caps=[96,256,480,1024,2048];complete=0
    for s in range(3):
        try:
            for i in p.aime:
                for k in caps:p.get(i,k,s)
        except KeyError:break
        complete+=1
    if complete:
        for year,g in [('2024',p.aime[:30]),('2025',p.aime[30:])]:curves(g,year,caps,complete)
    mixed=p.test.copy();random.Random(7608).shuffle(mixed)
    allocation(mixed,'mixed',1,p.probes)
    allocation(mixed,'repeat',5,p.probes if '--finish-repeats' in p.sys.argv else [64,96,128,160])
    if complete:allocation(p.aime,'aime',complete,[96])
    save()
    if isinstance(p.db,dict):p.sys.exit(0)
    rewrite_audit(offline='--rewrite' not in p.sys.argv);save()
    usage=defaultdict(Counter)
    for stage,r in p.db.execute('select stage,response from calls'):
        if r:
            a=json.loads(r);usage[stage].update(success=1,inputs=a['inputTokens'],outputs=a['tokens'])
        else:usage[stage].update(failed=1)
    for name,v in usage.items():log('usage',stage=name,success=v['success'],failed=v['failed'],inputs=v['inputs'],outputs=v['outputs'])
    save();print(dict(usage))
