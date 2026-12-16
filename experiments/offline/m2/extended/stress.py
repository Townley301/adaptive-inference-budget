"""No network. Launch with the Python environment containing sklearn. See notes.md."""
import sys, random, csv, statistics as st
from pathlib import Path
from collections import Counter,defaultdict
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
import mixed as m
from study import D,F,R,S,U,Y,batches,ci,sets,app
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error
models={'ridge':Ridge(alpha=10),'knn':KNeighborsRegressor(n_neighbors=30,algorithm='kd_tree'),'forest':RandomForestRegressor(n_estimators=200,min_samples_leaf=8,max_features=.8,random_state=4,n_jobs=1),'gbdt':GradientBoostingRegressor(n_estimators=100,max_depth=2,learning_rate=.05,min_samples_leaf=8,random_state=4)}
try:
    from xgboost import XGBRegressor
    models['xgb']=XGBRegressor(n_estimators=100,max_depth=2,learning_rate=.05,random_state=4,n_jobs=1)
except ImportError:pass
tables=defaultdict(list)
def log(k,**row):
    tables[k].append({x:round(y,5) if isinstance(y,float) else y for x,y in row.items()})
def save():
    for k,rows in tables.items():
        with (out/(k+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
ids=m.test.copy();random.Random(20261214).shuffle(ids)
gs=batches(ids);m.setup(ids)
pred={}
for full in (False,True):
    x=[m.vector(i,full) for i in m.dev];t=[m.vector(i,full) for i in ids]
    for name,model in models.items():
        est=make_pipeline(StandardScaler(),model)
        est.fit(x,[Y[i] for i in m.dev])
        if name=='ridge':
            reg=est[-1]
            y=[float(reg.intercept_)+sum(float(a)*float(b) for a,b in zip(reg.coef_,row)) for row in est[0].transform(t)]
        else:y=est.predict(t)
        assert all(-2<v<2 for v in y)
        if name=='ridge':assert max(abs(v-m.scores['first' if full else 'question'][i]) for i,v in zip(ids,y))<1e-7
        pred[name,full]=dict(zip(ids,y))
        log('prediction',model=name,features='full' if full else 'question',mse=mean_squared_error([Y[i] for i in ids],y))
def retry(groups,b,score,fixed=False,details=False):
    rows=[]
    for j,g in enumerate(groups,1):
        order=sorted(g);random.Random(f'4:{j}').shuffle(order)
        order.sort(key=score.get,reverse=True)
        used=sum(F[i]['tokens'] for i in g)
        limit=len(g)*b
        selected=set()
        for i in order[:(limit-used)//480 if fixed else len(g)]:
            if limit-used<480:break
            used+=R[i]['tokens'];selected.add(i)
        assert used<=limit
        batch={}
        for i in g:
            a=F[i];r=R[i] if i in selected else None
            z=app.outcome(a,r,D[i]['answer'])
            batch[i]=(int(z['correct']),z['tokens'],z['inputTokens'],1+int(r is not None),int(z['change']=='救回'),int(z['change']=='改错'))
            if details:
                label=('fix' if Y[i]==1 else 'regression' if Y[i]==-1 else 'already_correct' if a['answer']==D[i]['answer'] else 'still_wrong') if r else ('missed_fix' if Y[i]>0 else 'not_chosen')
                log('trace',id=i,source=m.source[i],batch=j,category=label,first_state=S[i],first=a['answer'],retry=r['answer'] if r else None,gold=D[i]['answer'],retry_tokens=r['tokens'] if r else 0,retry_finish=r['finish'] if r else '',score=float(score[i]))
        rows.append(batch)
    return rows
def totals(z):
    c,t,u,n,f,l,*_=map(sum,zip(*(x for g in z for x in g.values())))
    return dict(correct=c,accuracy=100*c/len(ids),generated=t,inputs=u,total=t+u,calls=n,fix=f,loss=l)
def contrast(z,r):
    dif=[(sum(g[i][0]-h[i][0] for i in g),len(g)) for g,h in zip(z,r)]
    lo,hi=ci(dif)
    return dict(pp=100*sum(x for x,n in dif)/len(ids),lo=lo,hi=hi)
for b in (160,256,384):
    for fixed in (False,True):
        base=retry(gs,b,pred['ridge',True],fixed)
        for name in models:
            q=retry(gs,b,pred[name,False],fixed)
            z=retry(gs,b,pred[name,True],fixed,not fixed and b==256 and name=='ridge')
            if fixed:assert totals(q)['calls']==totals(z)['calls']==totals(base)['calls']
            log('models',budget=b,mode='equal_count' if fixed else 'shared_cap',model=name,q_accuracy=totals(q)['accuracy'],**totals(z),**contrast(z,q))
            log('vs_ridge',budget=b,fixed=fixed,model=name,**contrast(z,base))
for b in [96,112,128,144,160,192,224,256,320,384]:
    for p in ['length','route','hybrid','direct','trunc','random',*models]:
        z=retry(gs,b,pred[p,True]) if p in models else m.run(gs,b,p,b)
        log('curve',budget=b,policy=p,**totals(z))
    if b in [96,160,256,384]:
        a=[m.get(i,b) for i in ids]
        u=sum(x['inputTokens'] for x in a);t=sum(x['tokens'] for x in a);c=sum(x['answer']==D[i]['answer'] for i,x in zip(ids,a))
        log('curve',budget=b,policy='uniform',correct=c,accuracy=100*c/len(ids),generated=t,inputs=u,total=t+u,calls=len(ids),fix=0,loss=0)
for x in tables['curve']:
    x['pareto']=not any(y['total']<=x['total'] and y['correct']>=x['correct'] and (y['total']<x['total'] or y['correct']>x['correct']) for y in tables['curve'])
save()
print('Curves finished',flush=True)
pools={'source':([i for i in ids if m.source[i]=='GSM8K'],[i for i in ids if m.source[i]=='MATH311']),
       'level':([i for i in ids if D[i].get('level',9)<=2],[i for i in ids if D[i].get('level',0)>=4])}
for axis,(low,high) in pools.items():
    for pct in range(0,101,10):
        vals=defaultdict(list);counts=defaultdict(list)
        for seed in range(100):
            rng=random.Random(1000+seed);n=80*pct//100
            sample=rng.sample(low,80-n)+rng.sample(high,n);rng.shuffle(sample)
            groups=batches(sample)
            for p in ['uniform','route','length','hybrid','trunc',*models]:
                z=retry(groups,256,pred[p,True]) if p in models else m.run(groups,256,p,256)
                vals[p].append(m.acc(z)*100/80)
                counts[p].append(sum(x[1]+x[2] for g in z for x in g.values())/80)
        for p,v in vals.items():
            log('shift',axis=axis,percent=pct,policy=p,accuracy=st.mean(v),sd=st.stdev(v),tokens_per_item=st.mean(counts[p]),wins_vs_length=sum(a>b for a,b in zip(v,vals['length'])),wins_vs_uniform=sum(a>b for a,b in zip(v,vals['uniform'])))
save()
