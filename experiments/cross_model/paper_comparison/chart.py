"""Build an English paired-interval figure with Python standard library."""
import csv
from pathlib import Path
from html import escape

def render(root):
    with (root/'results/token/paired.csv').open() as f:
        data={(r['model'],r['policy'],r['reference'],r['budget']):r for r in csv.DictReader(f) if r['dataset']=='math'}
    ink='#162d42'
    muted='#466073'
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="934" viewBox="0 0 1260 934" role="img" aria-label="Paired differences in accuracy for the 311 MATH integer problems">','<rect width="1260" height="934" fill="white"/>']
    def txt(x,y,t,size=17,col=ink,b=400,anchor='start'):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" text-anchor="{anchor}" font-weight="{b}" font-family="Arial, sans-serif">{escape(t)}</text>')
    def line(x1,y1,x2,y2,c,weight=1):
        s.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{c}" stroke-width="{weight}" stroke-linecap="round"/>')
    txt(38,40,'COMP7608     /     QWEN4      •      MATH-500 INTEGER SUBSET      /      311 QUESTIONS',15,'#227069',700)
    txt(38,88,'How much accuracy does the project gain?',35,ink,700)
    txt(38,123,'Project minus adapted baseline, in percentage points. Positive values favor the project. Bars show 95% paired intervals.',19,muted)
    models=[('qwen4-max','Qwen4-Max','#116D67'),('qwen4-35b-a3b','Qwen4-35B-A3B','#395AA2')]
    sections=[('route','d_grid','01    Routing vs. Damani preference ranking','Same five caps and budget recycling'),
              ('m2','z_elim','02    M2 vs. Zuo–Zhu ELIM','Up to two draws for both methods'),
              ('m2','z_elim3','03    M2 vs. Zuo–Zhu ELIM with one extra draw','Up to three draws for ELIM when affordable')]
    pos=lambda v:438+(v+6)*(470/27)
    for v in [-5,0,5,10,15,20]:
        txt(pos(v),162,f'{v:+}' if v else '0',16,muted,600,'middle')
    txt(40,162,'Model',16,muted,600)
    txt(318,162,'Budget',16,muted,600,'middle')
    txt(1100,162,'Difference  [95% CI]',16,muted,600,'middle')
    for k,(p,q,label,desc) in enumerate(sections):
        y=177+220*k
        s.append(f'<rect x="27" y="{y}" width="1206" height="38" rx="5" fill="#e9f0f4"/>')
        txt(40,y+26,label,19,ink,700)
        txt(1217,y+25,desc,16,muted,400,'end')
        for v in [-5,0,5,10,15,20]:
            line(pos(v),y+42,pos(v),y+205, '#768DA1' if v==0 else '#E2E8EF', 1.7 if v==0 else 1)
        for j,(model,title,c) in enumerate(models):
            txt(40,y+86+83*j,title,18,c,700)
            if j:line(40,y+124,1215,y+124,'#DCE5EB')
            for t,b in enumerate(['160','256','384']):
                cy=y+55+j*83+t*27
                r=data[model,p,q,b]
                d,l,h=[float(r[key]) for key in ('delta_pp','lo_pp','hi_pp')]
                txt(318,cy+6,b,17,muted,500,'middle')
                line(pos(l),cy,pos(h),cy,c,3)
                for v in (l,h):line(pos(v),cy-4,pos(v),cy+4,c,1.6)
                s.append(f'<circle cx="{pos(d)}" cy="{cy}" r="5.8" fill="{c}" stroke="white" stroke-width="1"/>')
                txt(1043,cy+6,f'{d:+.2f}' if d else '0.00',17,c,700,'end')
                txt(1064,cy+6,f'[{l:.2f}, {h:.2f}]',17,muted)
    line(38,842,1220,842,'#C4D2DB')
    txt(38,872,'Budgets are batch output caps per question. Actual inputs, outputs and calls differ. The papers are adapted to cached Qwen answers.',16,muted)
    txt(38,900,'Intervals resample 16 paired batches 2,000 times. They exclude generation variability and are unadjusted for multiple comparisons.',16,muted)
    s.append('</svg>')
    (root/'results/paired_math.svg').write_text('\n'.join(s))
if __name__=='__main__':render(Path(__file__).resolve().parent)
