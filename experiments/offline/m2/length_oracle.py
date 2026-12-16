"""Two-action length control and hindsight upper bound. No API calls."""
import csv,json,random,sqlite3,statistics
from study import D,F,R,out,batches,ci
import mixed as m
from priority import predict_binary

def upper(order,b):
    # For each attainable score retain minimum output spent. A cheaper prefix
    # always admits every suffix available to a more expensive prefix.
    states={0:0}
    for pos,i in enumerate(order):
        nxt={};limit=b*len(order)-96*(len(order)-pos-1)
        for c,spent in states.items():
            for cap,a in [(96,F[i]),(480,R[i])]:
                if spent+cap>limit:continue
                score=c+int(a['answer']==D[i]['answer'])
                nxt[score]=min(nxt.get(score,limit+1),spent+a['tokens'])
        states=nxt
    return max(states)

def run(g,j,b,score,policy):
    order=sorted(g);random.Random(f'4:{j}').shuffle(order)
    if policy in ('route2','oracle'):order.sort(key=score.get,reverse=True)
    if policy=='oracle':return upper(order,b)
    if policy in ('short','long'):order.sort(key=lambda i:D[i]['features'][0] if 'features' in D[i] else len(D[i]['question']),reverse=policy=='long')
    spent=correct=0
    for pos,i in enumerate(order):
        room=b*len(g)-spent-96*(len(g)-pos-1)
        a=R[i] if room>=480 and score[i]>0 else F[i]
        spent+=a['tokens'];correct+=a['answer']==D[i]['answer']
    assert spent<=b*len(g)
    return correct

def main():
    work=out/'runs';reports=[]
    with sqlite3.connect((work/'extension.sqlite3').as_uri()+'?mode=ro',uri=True) as db:
        for i,k,r in db.execute('select q,cap,response from calls where sample=0 and cap in (96,480) and response is not null'):
            (F if k==96 else R)[i]=json.loads(r)
    for name in ('hard200','holdout1000'):
        items=list(map(json.loads,(work/(name+'.jsonl')).read_text().splitlines()))
        ids=[a['id'] for a in items];D.update({a['id']:a for a in items})
        groups=batches(ids);score=predict_binary(m.dev,ids)['route2']
        lengths=[D[i]['features'][0] if 'features' in D[i] else len(D[i]['question']) for i in ids];costs=[R[i]['tokens'] for i in ids]
        x,y=map(statistics.mean,(lengths,costs))
        corr=statistics.mean((a-x)*(b-y) for a,b in zip(lengths,costs))/(statistics.pstdev(lengths)*statistics.pstdev(costs))
        for b in (160,256):
            z={p:[run(g,j,b,score,p) for j,g in enumerate(groups,1)] for p in ('route2','short','long','shuffle','oracle')}
            assert all(a>=b0 for a,b0 in zip(z['oracle'],z['route2']))
            for p,counts in z.items():
                lo,hi=ci([(a-r,len(g)) for a,r,g in zip(counts,z['route2'],groups)])
                reports.append(dict(dataset=name,budget=b,policy=p,correct=sum(counts),n=len(ids),accuracy=100*sum(counts)/len(ids),
                                    delta_vs_route2=100*(sum(counts)-sum(z['route2']))/len(ids),lo=lo,hi=hi,length_cost_r=round(corr,3)))
    with (out/'length_oracle.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=reports[0]);writer.writeheader();writer.writerows(reports)
    print((out/'length_oracle.csv').read_text())

if __name__=='__main__':main()
