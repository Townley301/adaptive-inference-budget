"""Optional paired descriptive charts. Requires matplotlib."""
from pathlib import Path
import csv
import matplotlib.pyplot as plt
here=Path(__file__).resolve().parent
def read(p):
    with p.open() as f:return list(csv.DictReader(f))
for folder in (here/'results').glob('*/*'):
    if not (folder/'summary.csv').exists():continue
    q=read(folder/'summary.csv')
    name=q[0]['dataset']
    d=[r for r in read(here/'deepseek_reference.csv') if r['dataset']==name and r['budget'] in {a['budget'] for a in q}]
    fig,axs=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for col,(rows,title) in enumerate([(d,'DeepSeek Flash'),(q,'Qwen4-Max')]):
        axs[0,col].set_title(title+' / '+name)
        for policy in ['uniform','truncated','m1_net','m2','ridge_q','ridge_first','length','route']:
            group=sorted([r for r in rows if r['policy']==policy],key=lambda r:int(r['budget']))
            if not group:continue
            for j,y in enumerate([[100*float(r['accuracy']) for r in group],[(int(r['inputs'])+int(r['generated']))/int(r['n']) for r in group]]):
                ax=axs[j,col]
                ax.plot([int(r['budget']) for r in group],y,'o-',label=policy)
                ax.set_ylabel(['Accuracy (%)','Input + output tokens / question'][j])
                ax.set_xticks(sorted({int(r['budget']) for r in rows}))
                ax.set_xlabel('Generation budget per question')
        axs[0,col].set_ylim(0,101)
        axs[1,col].legend(fontsize=7,ncol=2)
    fig.savefig(folder/'comparison.png',dpi=170)
    plt.close(fig)
