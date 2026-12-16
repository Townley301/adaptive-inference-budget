"""Rebuild the two inline TikZ appendices from the archived CSVs. No API calls."""
import csv
from collections import defaultdict
from pathlib import Path

here = Path(__file__).resolve().parent
offline = here.parent / 'experiments/offline/m2'
branch = here
models = ['deepseek-flash', 'qwen4-35b-a3b', 'qwen4-max']
names = ['Flash', '35B', 'Max']
budgets = ['160', '256', '384']
policies = dict(zip('uniform random truncated m1_rescue m1_net m2 m2_plus length route ridge_q ridge_first ridge_q_fixed ridge_first_fixed'.split(),
                    ['M0-Uniform', 'M0-Random', 'M0-Truncated', 'M1-Rescue', 'M1-Net', 'M2', 'M2+', 'Shortest First', 'Routing', 'Ridge Q', 'Ridge Q+F', 'Ridge Q (fixed)', 'Ridge Q+F (fixed)']))


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def verified_scores():
    # Recount each policy from the per-question replay, independently of the summary.
    results = here.parent / 'experiments/cross_model/results'
    scores = {}
    for model in models:
        folder = results if model == 'qwen4-max' else results / model
        for dataset, count in [('gsm', 200), ('math', 311)]:
            groups = defaultdict(dict)
            for r in read(folder / dataset / 'full/predictions.csv'):
                group = groups[r['budget'], r['policy']]
                assert r['dataset'] == dataset and r['id'] not in group
                assert r['correct'] in ('0', '1')
                group[r['id']] = int(r['correct'])
            ids = groups['256', 'uniform'].keys()
            assert len(ids) == count
            for b in budgets:
                for policy in policies:
                    group = groups[b, policy]
                    assert group.keys() == ids
                    scores[dataset, model, b, policy] = sum(group.values())
    summary = read(branch / 'All_models_new_DS.csv')
    assert len(summary) == len(scores) == 234
    assert scores == {(r['dataset'], r['model'], r['budget'], r['policy']): int(r['correct'])
                      for r in summary}
    return scores


scores = verified_scores()


def comparisons():
    ridge = read(here / 'ridge_check.csv')
    rows = [(i, b, (int(r['first_correct'])-int(r['q_correct']))*100/311, r['lo'], r['hi']) for i, m in enumerate(models)
            for b in budgets for r in ridge if r['model'] == m and r['B'] == b]
    yield 'Fixed retries: Ridge Q+F vs. Ridge Q', '固定重试次数：加入首答 vs. 仅题干', 'MATH / 311', rows
    task = read(offline / 'hybrid.csv')
    rows = []
    for r in read(offline / 'hybrid_checks.csv'):
        if r['reference'] != 'uniform' or r['dataset'] != 'MATH311':
            continue
        group = [v for v in task if v['dataset'] == r['dataset'] and v['budget'] == r['budget']]
        a = next(int(v['correct']) for v in group if v['selected'] == 'True')
        b = next(int(v['correct']) for v in group if v['policy'] == 'uniform')
        rows.append((0, r['budget'], (a-b)*100/311, r['lo'], r['hi']))
    yield 'Task-level M3 vs. M0-Uniform', '任务级 M3 vs. M0-Uniform', 'MATH / 311', rows
    rows = [(0, r['budget'], r['delta'], r['batch_lo'], r['batch_hi'])
            for r in read(offline / 'mixed_checks.csv') if (r['mode'], r['left'], r['right']) == ('fixed','hybrid','route')]
    yield 'Item-level M3 vs. Routing', '逐题 M3 vs. Routing', 'GSM8K + MATH / 511', rows
    rows = [(models.index(r['model']), '256', r['delta_pp'], r['lo'], r['hi'])
            for r in read(here / 'penalty.csv') if r['policy'] == 'm4' and r['penalty'] == '1']
    yield 'M4-Continue vs. Direct', 'M4-Continue vs. Direct', '100 + 100 / 5 draws', rows
    rows = [(models.index(r['model']), '480', (int(r['continue_only'])-int(r['restart_only']))*100/int(r['eligible']), r['lo'], r['hi'])
            for r in read(here / 'mechanism.csv') if r['group'] == 'all']
    yield 'Continue vs. restart on incomplete answers', '首答未完成时：续写 vs. 重答', '1,859 pairs', rows


def generate(cn):
    def tr(en, zh): return zh if cn else en
    lines = []
    add = lines.append
    def text(x,y,s,anchor='west',style='',color='ink'):
        add(r'\node[anchor=%s,text=%s] at (%.3f,%.3f){%s%s};' % (anchor,color,x,y,style,s))
    def rect(x,y,w,h,c):
        add(r'\fill[%s] (%.3f,%.3f) rectangle ++(%.3f,%.3f);' % (c,x,y,w,h))
    bold = r'\bfseries '
    def start(letter,title,subtitle):
        add(r'\clearpage')
        if letter == 'A':
            add(r'\appendix')
            add(r'\renewcommand{\thesection}{'+tr('Appendix ', '附录 ')+r'\Alph{section}}')
        add(r'\section{'+title+'}')
        add(subtitle+r'\par')
        if letter == 'A':
            repo = 'https://github.com/Townley301/adaptive-inference-budget'
            add(tr('Repository: ', '项目仓库：')+r'\href{'+repo+'}{'+repo+r'}\par')
        add(r'\begin{panel}')
        add(r'\definecolor{gainblue}{HTML}{175C91}\definecolor{neg}{HTML}{AB4520}\definecolor{zero}{HTML}{F4F6F8}\definecolor{band}{HTML}{E5EFF3}\definecolor{violet}{HTML}{655297}')
        add(r'\begin{tikzpicture}[x=1mm,y=-1mm,inner sep=0pt,outer sep=0pt,font=\footnotesize]')
    def finish(caption):
        add(r'\end{tikzpicture}\captionof{figure}{'+caption+r'}\end{panel}')

    start('A',tr('Accuracy gains over M0-Uniform','相对 M0-Uniform 的准确率增益'),
          tr('The first row gives accuracy. All other cells show the change in percentage points.', '各组首行是准确率，其余数字是相对同列首行的变化，单位为百分点。'))
    text(0,27,tr('Lower accuracy','准确率下降'),color='neg',style=bold)
    text(158,27,tr('Higher accuracy','准确率上升'),'east',bold,'gainblue')
    for j in range(100):
        rect(32+j*.94,24,1.12,3.2,('gainblue' if j>=50 else 'neg')+'!'+str(round(abs(j-49.5)*2))+'!zero')
    for j,v in enumerate(['$-25$','$-12.5$','0','+12.5','+25']):text(32+j*23.5,30.5,v,'center',color='slate')
    for n,(d,count) in enumerate([('gsm',200),('math',311)]):
        y=35+n*86
        rect(0,y,158,.35,'ink')
        text(0,y+4,'GSM8K' if not n else 'MATH-500',style=r'\small\bfseries ')
        text(0,y+9,str(count)+tr(' questions',' 道题'),color='slate')
        for j,model in enumerate(['DeepSeek Flash','Qwen4-35B-A3B','Qwen4-Max']):
            text(51+j*43,y+4,model,'center',bold)
            for k,b in enumerate(budgets): text(37+j*43+k*14,y+9,'B = '+b,'center',color='slate')
        y+=12
        for i,(key,label) in enumerate(policies.items()):
            if i in (1,3,5,7,9,11): y+=.85
            if not i:rect(0,y,158,4.95,'band')
            text(1,y+2.5,label,style=bold if i in (0,4,5,6,8,10,12) else '')
            for j,m in enumerate(models):
                for k,b in enumerate(budgets):
                    base = scores[d,m,b,'uniform']
                    delta = (scores[d,m,b,key]-base)*100/count
                    x=37+j*43+k*14
                    if not i:
                        text(x,y+2.5,fr'{100*base/count:.2f}\%','center',bold)
                    else:
                        level=min(100,round(abs(delta)*4))
                        rect(x-6.86,y,13.72,4.95,('gainblue' if delta>=0 else 'neg')+f'!{level}!zero')
                        text(x,y+2.5,'$'+(f'{delta:+.2f}' if delta else '0.00')+'$','center',color='white' if level>=65 else 'ink')
            y+=5.22
    finish(tr(r'All 234 results from the main replay. $B$ is the mean output allowance per question. Q uses the question alone; Q+F adds the first response. The two fixed rows match retry counts within each batch. On MATH at $B=160$, Routing leads on all three models. At $B=384$, Shortest First matches it on all three.',
              r'主实验的 234 组结果。$B$ 为每题平均输出预算。Q 只看题干，Q+F 加入首答。两行 fixed 在每批内固定相同的重试次数。MATH 上，$B=160$ 时 Routing 在三个模型上均领先；$B=384$ 时 Shortest First 在三个模型上都与它打平。'))
    start('B',tr('Which decisions improve accuracy?','哪些决策提高了准确率？'),
          tr(r'First method minus second, in percentage points. Whiskers show paired 95\% bootstrap intervals.',r'前一种方法减去后一种，单位为百分点。横线表示配对自助法的 95\% 区间。'))
    text(1,26,tr('Model','模型'),style=bold);text(27,26,tr('Cap','上限'),'center',bold)
    text(157,26,tr(r'Gain [95\% CI]',r'增益 [95\% 区间]'),'east',bold)
    def axis(v):return 75+float(v)*1.86
    for v in range(-20,21,10):text(axis(v),26,'$'+(f'{v:+}' if v else '0')+'$','center',bold,'slate')
    y=30
    for k,(en,zh,detail,rows) in enumerate(comparisons()):
        assert len(rows)==(9 if k==0 else 3)
        rect(0,y,158,7,'band');text(1.3,y+3.55,f'0{k+1}   '+tr(en,zh),style=r'\small\bfseries ')
        text(156.5,y+3.55,detail.replace('5 draws','五轮').replace('pairs','组配对') if cn else detail,'east',color='slate')
        y+=7.6
        for v in range(-20,21,10):rect(axis(v),y,.24 if v==0 else .12,6.15*len(rows),'slate!75' if v==0 else 'slate!25')
        for ix,(mi,cap,d,lo,hi) in enumerate(rows):
            d,lo,hi=map(float,(d,lo,hi));assert -20<=lo<=d<=hi<=20
            c=['sea','gainblue','violet'][mi];cy=y+3.07
            if ix and ix%3==0:rect(0,y,158,.12,'slate!25')
            if k>=3 or ix%3==1:text(1,cy,names[mi],style=bold,color=c)
            text(27,cy,cap,'center',color='slate')
            add(r'\draw[%s,line width=.85pt] (%.3f,%.3f)--(%.3f,%.3f);'%(c,axis(lo),cy,axis(hi),cy))
            for bound in [lo,hi]:rect(axis(bound)-.1,cy-.85,.2,1.7,c)
            add(r'\node[circle,fill=%s,draw=white,line width=.3pt,minimum size=1.8mm] at (%.3f,%.3f) {};'%(c,axis(d),cy))
            text(129,cy,('$'+(f'{d:+.2f}' if d else '0.00')+'$'),'east','',c)
            text(157.5,cy,f'$[{lo:.2f}, {hi:.2f}]$','east',color='slate')
            y+=6.15
        y+=1.5
    finish(tr(r'Rows 01--04 use mean output budgets and resample batches. M3 uses earlier Flash draws; task-level M3 calibrates a separate Routing allowance. Row 04 uses $\lambda=1$. Row 05 fixes the second call at 480 new tokens and resamples questions, including all eligible draws. Each interval uses 4,000 resamples without adjustment for multiple comparisons. Conditional gains in 05 do not measure the benefit of paying for a probe in 04.',
              r'第 01 至 04 组按批次重采样，上限是每题平均输出预算。M3 使用较早的 Flash 样本，任务级 M3 为 Routing 另行校准预算。第 04 组取 $\lambda=1$。第 05 组第二次调用上限为 480 个新 Token，按题目重采样，保留同题所有符合条件的记录。每个区间使用 4,000 次重采样，未作多重比较校正。第 05 组的条件收益不能视为第 04 组主动试答的整体收益。'))
    return '\n'.join(lines)


if __name__ == '__main__':
    folder = here / 'generated'
    folder.mkdir(exist_ok=True)
    for cn in (False, True):
        (folder / ('appendix_CN.tex' if cn else 'appendix.tex')).write_text(generate(cn),encoding='utf8')
