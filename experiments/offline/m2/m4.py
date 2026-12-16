"""M4 pilot: is the option to inspect a short answer worth its cost? Offline only."""
import csv, json, random, sqlite3
from statistics import mean
from collections import Counter
from study import D,F,R,U,app,out,batches,ci
import mixed as m

def cost(a):return a['inputTokens']+a['tokens']
def parsed(a):return app.first_state(a)=='parsed'

def fit(ids):
    # Only development answers and new question text may enter this function.
    assert not set(m.dev)&set(ids)
    x={i:m.qx(i) for i in m.dev+ids}
    sd=[m.st.pstdev(c) or 1 for c in zip(*(x[i] for i in m.dev))]
    stats={}
    for j in m.dev:
        f,r,y=F[j],R[j],D[j]['answer']
        stats[j]=(int(f['answer']==y),cost(f),int(r['answer']==y),cost(r),
                  int((f if parsed(f) else r)['answer']==y),
                  cost(f) if parsed(f) else cost(r),0 if parsed(f) else cost(f),r['tokens']-f['tokens'])
    pred={}
    for i in ids:
        def dist(j):return sum(((a-b)/s)**2 for a,b,s in zip(x[i],x[j],sd))
        nn=sorted(m.dev,key=dist)[:30]
        pred[i]=tuple(map(mean,zip(*(stats[j] for j in nn))))
    return pred

def run(g,idx,pred,policy,b,credit=0,price=1):
    # price = expected correct answers traded for 1000 total tokens.
    # credit is hypothetical; never reduce the real output cap or measured token count.
    order=sorted(g);random.Random(f'4:{idx}').shuffle(order)
    def rank(i):
        ps,cs,pl,cl,pp,cp,waste,delta=pred[i]
        return (pl-ps)/max(delta,1/30)
    order.sort(key=rank,reverse=True)
    used=0;trace=[]
    for j,i in enumerate(order):
        ps,cs,pl,cl,pp,cp,waste,_=pred[i]
        short=ps-price*cs/1000;long=pl-price*cl/1000
        voi=pp-price*(cp+(1-credit)*waste)/1000-max(short,long)
        room=len(g)*b-used-96*(len(g)-1-j)
        if policy=='uniform':action='uniform'
        elif policy=='all':action='probe'
        elif policy=='m4' and voi>1e-10 and room>=576:action='probe'
        elif room>=480 and (long>short if policy in ('direct','m4') else pl>ps):action='long'
        else:action='short'
        retry=False
        if action=='uniform':a=U[i,256]
        elif action=='long':a=R[i]
        else:
            a=F[i]
            if action=='probe' and not parsed(a) and room-a['tokens']>=480:
                retry=True;a=R[i]
        extra=cost(F[i]) if retry else 0
        used+=a['tokens']+(F[i]['tokens'] if retry else 0)
        assert used<=b*len(g)
        trace.append(dict(id=i,action=action,retry=int(retry),tokens=cost(a)+extra,overhead=extra,
                          correct=int(a['answer']==D[i]['answer']),voi=round(voi,6),room=room))
    return trace

def main():
    work=out/'runs'
    hard,gsm=[list(map(json.loads,(work/file).read_text().splitlines())) for file in ('hard200.jsonl','holdout1000.jsonl')]
    groups={'hard':[a['id'] for a in hard],'gsm':[a['id'] for a in gsm]}
    ids=groups['hard']+groups['gsm'];assert len(set(ids))==len(ids)==1200 and not set(ids)&set(D)
    D.update({a['id']:a for a in hard+gsm})
    pred=fit(ids)
    with sqlite3.connect((work/'extension.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        for i,k,r in db.execute('select q,cap,response from calls where sample=0 and response is not null'):
            if k==96:F[i]=json.loads(r)
            if k==480:R[i]=json.loads(r)
            if k==256:U[i,256]=json.loads(r)
    mix=groups['hard']+groups['gsm'][:200];random.Random(7608).shuffle(mix);groups['mix']=mix
    rows=[];demo={};details=[]
    for name,items in groups.items():
        for b in [160,256]:
            for price in [1,0.5,2]:
                variants=[('direct',0),('m4',0)]
                if price==1:variants+=([('uniform',0)] if b==256 else [])+[('route2',0),('all',0),('m4',.5),('m4',1)]
                for policy,credit in variants:
                    z=[run(g,j,pred,policy,b,credit,price) for j,g in enumerate(batches(items),1)]
                    if policy=='direct':base=z
                    flat=sum(z,[]);n=len(flat);counts=Counter(a['action'] for a in flat)
                    def correct(g):return sum(a['correct'] for a in g)
                    diff=[(correct(g)-correct(h),len(g)) for g,h in zip(z,base)]
                    lo,hi=ci(diff)
                    row=dict(dataset=name,budget=b,price=price,policy=policy,credit=credit,n=n,correct=correct(flat),
                             tokens=sum(a['tokens'] for a in flat),probes=counts['probe'],retries=sum(a['retry'] for a in flat),
                             short=counts['short'],long=counts['long'],overhead=sum(a['overhead'] for a in flat),lo=lo,hi=hi)
                    rows.append(row)
                    if price==1:
                        demo.setdefault(name+str(b),{})[policy+str(credit)]=dict(row,trace=flat)
                        if credit==0 and policy=='m4':details.extend(dict(dataset=name,budget=b,**a) for a in flat)
    for file,data in [('m4_results',rows),('m4_trace',details)]:
        with (out/(file+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=data[0]);w.writeheader();w.writerows(data)
    for name,items in groups.items():
        done=[i for i in items if parsed(F[i])];retry=[i for i in items if not parsed(F[i])]
        print(name,'parsed',len(done),'right',sum(F[i]['answer']==D[i]['answer'] for i in done),'savings',sum(cost(R[i])-cost(F[i]) for i in done),'overhead',sum(cost(F[i]) for i in retry),'net answers',sum(int(F[i]['answer']==D[i]['answer'])-int(R[i]['answer']==D[i]['answer']) for i in done))
    with (out/'followup.csv').open() as f:
        demo['paired']={}
        for r in csv.DictReader(f):
            if r['policy'].endswith('_k'):demo['paired'].setdefault(r['dataset'],{})[r['policy']]=int(r['correct'])
    template=out/'m4_template.html'
    (out/'M4_demo.html').write_text(template.read_text().replace('/*DATA*/',json.dumps(demo,separators=(',',':'))))

if __name__=='__main__':main()
