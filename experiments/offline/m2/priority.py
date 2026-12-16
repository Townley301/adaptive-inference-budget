"""Cached DeepSeek comparisons. Damani-inspired binary routing, not a reproduction.
Matched mode uses uniform's realized batch total (input + output) retrospectively.
"""
import mixed as m
from study import D,F,R,U,S,sets,train,ci,batches,out,random,csv,app,st

def predict_binary(dev,ids):
    # Estimate P(correct | question, cap) for each of two actions on development data.
    features={i:m.qx(i) for i in dev+ids}
    sd=[st.pstdev(col) or 1 for col in zip(*(features[i] for i in dev))]
    gain={};route={}
    for i in ids:
        def distance(j):
            return sum(((x-y)/s)**2 for x,y,s in zip(features[i],features[j],sd))
        near=sorted(dev,key=distance)[:30]
        gain[i]=sum(int(R[j]['answer']==D[j]['answer'])-int(F[j]['answer']==D[j]['answer']) for j in near)/len(near)
        route[i]=round(gain[i]*30)/max(1,sum(R[j]['tokens']-F[j]['tokens'] for j in near))
    return {'gain2':gain,'route2':route}

def predict(dev,ids):
    binary=predict_binary(dev,ids)
    return {**binary,'route':binary['route2'],
            'short':{i:-(D[i]['features'][0] if 'features' in D[i] else len(D[i]['question'])) for i in ids},'m2':train(dev,ids,False)[0]['m2']}

def replay(g,idx,b,mode,p,scores,fetch=m.get):
    inputs=sum(F[i]['inputTokens'] for i in g)
    uniform=sum(U[i,b]['tokens'] for i in g)
    pool=uniform if mode=='matched' else b*len(g)
    order=sorted(g);random.Random(f'4:{idx}').shuffle(order)
    if p!='uniform':order.sort(key=scores[p].get,reverse=True)
    used=extra=count=correct=0
    if p=='m2':used=sum(F[i]['tokens'] for i in g)
    for j,i in enumerate(order):
        if p=='m2':
            cost=F[i]['inputTokens'] if mode=='matched' else 0
            retry=R[i] if pool-used>=480+cost else None
            if retry:
                used+=retry['tokens']+cost;extra+=retry['inputTokens'];count+=1
            correct+=app.outcome(F[i],retry,D[i]['answer'])['correct']
        else:
            room=pool-used-96*(len(g)-j-1)
            if p=='uniform':cap=b
            elif p in ('gain2','route2'):cap=480 if room>=480 and scores[p][i]>0 else 96
            else:cap=next(k for k in [480,384,256,160,96] if k<=room)
            a=fetch(i,cap);used+=a['tokens'];correct+=a['answer']==D[i]['answer']
    assert used<=pool
    return correct,inputs+used+(extra if mode=='fixed' else 0),len(g)+count

def main():
    ids=m.test.copy();random.Random(20261214).shuffle(ids)
    reports=[]
    for name,part in {**sets,'mixed':{'dev':m.dev,'test':batches(ids)}}.items():
        test=sum(part['test'],[])
        assert not set(test)&set(part['dev'])
        assert all(m.get(i,k)['inputTokens']==F[i]['inputTokens'] for i in test for k in [160,256,384,480])
        scores=predict(part['dev'],test)
        for b in [160,256,384]:
            for mode in ['fixed','matched']:
                groups=[(j,g) for j,g in enumerate(part['test'],1) if mode=='fixed' or sum(U[i,b]['tokens'] for i in g)>=96*len(g)]
                n=sum(len(g) for _,g in groups)
                if not n:continue
                for p in ['uniform',*scores]:
                    rows=[replay(g,j,b,mode,p,scores) for j,g in groups]
                    if p=='uniform':base=rows
                    c,t,r=map(sum,zip(*rows))
                    diffs=[(a[0]-u[0],len(g)) for a,u,(_,g) in zip(rows,base,groups)]
                    lo,hi=ci(diffs)
                    reports.append(dict(dataset=name,budget=b,mode=mode,policy=p,n=n,excluded=len(test)-n,correct=c,accuracy=round(100*c/n,2),total_tokens=t,calls=r,delta_pp=round(100*sum(d for d,_ in diffs)/n,2),lo=round(lo,2),hi=round(hi,2)))
    with (out/'priority.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=reports[0]);w.writeheader();w.writerows(reports)

if __name__=='__main__':main()
