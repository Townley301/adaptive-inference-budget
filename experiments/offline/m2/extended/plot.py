import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
p=Path(__file__).resolve().parent
data=list(csv.DictReader((p/'curve.csv').open()))
fig,axes=plt.subplots(1,2,figsize=(12,4.9))
fig.subplots_adjust(left=.075,right=.98,bottom=.21,top=.75,wspace=.22)
fig.text(.075,.905,'Budget allocation on 511 mixed math problems',fontsize=18,fontweight='bold',color='#182b40')
fig.text(.075,.835,'One cached sample per question and cap   /   200 GSM8K + 311 MATH integer questions',color='#475569')
for ax in axes:
 ax.grid(axis='y',alpha=.23);ax.spines[['top','right']].set_visible(False);ax.set_ylim(32,86)
for n,label,c in [('length','Shortest first','#ea8a40'),('route','Routing','#00796b'),('hybrid','Hybrid','#7664ba'),('ridge','Ridge retry','#345f98'),('uniform','Uniform','#343434')]:
 d=[r for r in data if r['policy']==n]
 for j,ax in enumerate(axes):
    ax.plot([int(r['budget']) if j==0 else int(r['total'])/1000 for r in d],[float(r['accuracy']) for r in d],marker='o',ms=4,ls='none' if n=='uniform' else '-',label=label,color=c)
front=sorted(set((int(r['total'])/1000,float(r['accuracy'])) for r in data if r['pareto']=='True'))
axes[1].plot(*zip(*front),ls='--',lw=1.4,color='#182b40',label='Pareto frontier')
axes[0].set_ylabel('Accuracy (%)');axes[0].set_xlabel('Generation cap per question, pooled by batch')
axes[1].set_xlabel('Actual input + output tokens (thousands)')
fig.legend(*axes[1].get_legend_handles_labels(),loc='lower center',ncol=6,frameon=False)
fig.savefig(p/'frontier.png',dpi=165)
