"""Offline M4 on qwen.py caches. Python 3.9+, no credentials or network."""
import argparse, csv, hashlib, json, math, random, re, sqlite3, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent

def load():
    data, groups = {}, {}
    for name in ('gsm8k', 'math500_integer_pilot'):
        rows = (HERE.parents[2]/'data'/(name+'.jsonl')).read_text(encoding='utf8').splitlines()
        ids = []
        for line in rows:
            a = json.loads(line)
            if a['split'] == 'calibration': continue
            i = a['id']
            assert i not in data
            data[i] = a
            if a['split'] == 'test': ids.append(i)
        random.Random(4).shuffle(ids)
        groups[name] = ids
    assert [len(g) for g in groups.values()] == [200,311] and len(data)==1166
    return data, groups

def read_cache(path, data, run):
    with sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True) as db:
        runs = [r for r,n in db.execute("select run,count(*) from calls where status='ok' group by run order by count(*) desc")]
        if not run and len(runs)==1: run=runs[0]
        if run not in runs: raise SystemExit('Choose --run from: '+str(runs))
        jobs={}
        for job,payload in db.execute("select job,payload from calls where run=? and status='ok' order by rowid",(run,)):
            jobs.setdefault(job,payload)
    cache={}
    for i,a in data.items():
        for k in ([96,480,256] if a['split']=='test' else [96,480]):
            key=hashlib.sha256(json.dumps([i,a['question'],k],sort_keys=True).encode()).hexdigest()
            if key not in jobs: raise SystemExit(f'Missing cache: {i}, cap {k}. No requests sent.')
            v=json.loads(jobs[key])
            if v['cap']!=k or not 0<v['tokens']<=k or v['inputTokens']<=0: raise ValueError((i,k))
            cache[i,k]=v
    models={v['model'] for v in cache.values()}
    if len(models)!=1: raise ValueError('Mixed model IDs: '+str(models))
    return cache,models.pop(),run

def cost(a): return a['inputTokens']+a['tokens']
def parsed(a): return a['finish']!='length' and a['answer'] is not None

def fit(data,cache):
    dev=[i for i,a in data.items() if a['split']=='development']
    assert len(dev)==655
    x={}
    for i,a in data.items():
        q=a['question']
        x[i]=[math.log1p(v) for v in (len(q),len(re.findall(r'\d+',q)),len(re.findall(r'[+*/=\-]',q)))]
    sd=[statistics.pstdev(col) or 1 for col in zip(*(x[i] for i in dev))]
    stats={}
    for i in dev:
        f,r,y=cache[i,96],cache[i,480],data[i]['answer']
        stats[i]=(int(f['answer']==y),cost(f),int(r['answer']==y),cost(r),
                  int((f if parsed(f) else r)['answer']==y),cost(f)+(0 if parsed(f) else cost(r)),r['tokens']-f['tokens'])
    pred={}
    for i,a in data.items():
        if a['split']!='test':continue
        def distance(j): return sum(((u-v)/s)**2 for u,v,s in zip(x[i],x[j],sd))
        near=sorted(dev,key=distance)[:30]
        pred[i]=tuple(map(statistics.mean,zip(*(stats[j] for j in near))))
    return pred

def allocate(g,j,pred,cache,b,policy):
    def rank(i):
        ps,cs,pl,cl,pp,cp,delta=pred[i]
        return (pl-ps)/max(delta,1/30)
    order=sorted(g);random.Random(f'4:{j}').shuffle(order);order.sort(key=rank,reverse=True)
    used=0;rows=[]
    for pos,i in enumerate(order):
        ps,cs,pl,cl,pp,cp,_=pred[i]
        us,ul=ps-cs/1000,pl-cl/1000
        room=b*len(g)-used-96*(len(g)-pos-1)
        if policy=='uniform': action='uniform'
        elif policy=='all' or (policy=='m4' and room>=576 and pp-cp/1000-max(us,ul)>1e-10):action='probe'
        elif room>=480 and (pl>ps if policy=='route2' else ul>us):action='long'
        else:action='short'
        k={'uniform':256,'probe':96,'short':96,'long':480}[action]
        a=cache[i,k];used+=a['tokens'];tokens=cost(a)
        retry=action=='probe' and not parsed(a) and room-a['tokens']>=480
        if retry:
            a=cache[i,480];used+=a['tokens'];tokens+=cost(a)
        rows.append((i,a['answer'],tokens,action=='probe',retry))
    assert used<=len(g)*b
    return rows

def evaluate(data,groups,cache,model,run,dest):
    pred=fit(data,cache);report=[]
    for name,ids in groups.items():
        for b in [160,256]:
            for policy in ['direct','m4','route2','all']+(['uniform'] if b==256 else []):
                rows=[]
                for start in range(0,len(ids),20):
                    rows.extend(allocate(ids[start:start+20],start//20+1,pred,cache,b,policy))
                c=sum(ans==data[i]['answer'] for i,ans,*_ in rows)
                t,p,r=map(sum,zip(*(row[2:] for row in rows)))
                if policy=='direct': base=c,t
                report.append(dict(model=model,run=run,dataset=name,budget=b,policy=policy,n=len(ids),correct=c,
                                   accuracy=round(100*c/len(ids),3),tokens=t,probes=p,retries=r,calls=len(ids)+r,
                                   extra_correct_vs_direct=c-base[0],extra_tokens_vs_direct=t-base[1]))
    with dest.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=report[0]);w.writeheader();w.writerows(report)
    print(dest, len(report),'rows')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('db',type=Path);ap.add_argument('--run');ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();data,groups=load()
    if args.out.suffix!='.csv':ap.error('--out must be a CSV path')
    evaluate(data,groups,*read_cache(args.db,data,args.run),args.out)
