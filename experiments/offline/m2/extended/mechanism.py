import sys,random,csv
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent))
import mixed as m
from study import batches,ci
ids=m.test.copy();random.Random(20261214).shuffle(ids)
gs=batches(ids);m.setup(ids)
rows=[]
for b in [96,112,128,144,160,192,224,256,320,384]:
    z={p:m.run(gs,b,p,b) for p in ['route','length','hybrid','direct']}
    for p,r in [('route','length'),('hybrid','route'),('hybrid','direct')]:
        dif=[[x[i][0]-y[i][0] for i in x] for x,y in zip(z[p],z[r])]
        lo,hi=ci([(sum(d),len(d)) for d in dif])
        rows.append(dict(budget=b,left=p,right=r,wins=sum(d.count(1) for d in dif),losses=sum(d.count(-1) for d in dif),delta_pp=round(100*(m.acc(z[p])-m.acc(z[r]))/511,3),lo=round(lo,3),hi=round(hi,3)))
with (base/'mechanism.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
