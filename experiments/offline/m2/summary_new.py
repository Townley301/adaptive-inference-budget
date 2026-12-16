"""Build the human-readable follow-up report from completed runs only."""
from pathlib import Path
import csv,json,sqlite3,statistics as st
base=Path(__file__).resolve().parent
def read(name):
    with (base/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def group(rows,field,value):return [r for r in rows if r[field]==value]
def vals(rows,k):return [float(r[k]) for r in rows]
def total(rows,k):return int(sum(vals(rows,k)))
db=sqlite3.connect((base/'runs/extension.sqlite3').as_uri()+'?mode=ro',uri=True)
attempts=[json.loads(a) if a else None for a, in db.execute('select response from calls')]
good=[a for a in attempts if a]
lines=['# COMP7608 新题与横向对比','',f'DeepSeek Flash，关闭思考。本轮登记 {len(attempts)} 次请求，成功缓存 {len(good)} 次，成功请求输入 {total(good,"inputTokens"):,}、输出 {total(good,"tokens"):,} tokens。策略共享缓存，不累加各行作为账单。',
'','MATH-lighteval test 去除旧题、图形题及不符合单一整数答案规则的题后，按种子 7608 抽 200 题。GSM8K 使用预留的 1,000 题。预测器均用原混合开发集。20 题一批，平均输出上限 256；表中用量含输入。区间按批重抽 4,000 次，未校正多重比较。',
'','gain2 是受 Damani 等启发的两档收益预测，route2 按收益/成本排序，同样只用 96 和 480 两档。route 可使用五档。first、question 是含首答信息和仅题目的 Ridge 重试排序；_k 固定每批重试次数。length 为短题优先。']
def table(head,rows):
    lines.extend(['',' | '.join(head.split()),' | '.join(['---']*len(head.split()))])
    lines.extend(' | '.join(map(str,row)) for row in rows)
data=read('followup')
for ds,title in [('hard','困难数学题'),('gsm','GSM8K')]:
    z=group(data,'dataset',ds);assert len(z)==12
    lines.extend(['','## '+title])
    table('方法 正确数 准确率% 总tokens 调用 参照 差值pp 95%区间',[(r['policy'],r['correct'],r['accuracy'],r['tokens'],r['calls'],r['ref'],r['delta'],f"[{r['lo']},{r['hi']}]") for r in z])
    table('配对比较 变化pp 95%区间',[(r['policy']+' − '+r['ref'],r['delta'],f"[{r['lo']},{r['hi']}]") for r in group(read('paired'),'dataset',ds)])
    lines.extend(['','事后限制每批总 tokens 不超过均分实际用量；不足以预留每题 96 的批次整体排除。'])
    table('策略 纳入 排除 准确率% 总tokens 对均分下界pp 上界pp',[[r[k] for k in ['policy','n','excluded','accuracy','tokens','lo','hi']] for r in group(read('matched_new'),'dataset',ds)])
lines.extend(['','## 前 40 道困难题：5 次单独请求（含主实验第 1 次）'])
z=group(data,'dataset','repeat');assert len(z)==60
rows=[]
for p in dict.fromkeys(r['policy'] for r in z):
    a=vals(group(z,'policy',p),'accuracy');rows.append([p,','.join(map(str,a)),round(st.mean(a),2),round(st.stdev(a),2)])
table('方法 五次准确率% 均值% 样本标准差pp',rows)
lines.extend(['','## 前 100 道困难题：Zuo & Zhu §3.3 投票淘汰适配','每次上限 256，每批最多 60 次调用。每轮每题采样 2 次，某一有效答案占所有采样过半则退出，未解析计入分母，平票取最早。覆盖为至少一条正确，仅事后计分。非原文奖励模型版。'])
rows=[]
for p in ['one','fixed3','eliminate']:
    z=group(read('bandit'),'policy',p);assert len(z)==5
    rows.append([p]+[total(z,k) for k in ('correct','coverage','calls','tokens')])
table('方法 正确 覆盖 请求 总tokens',rows)
lines.extend(['','相同 100 题的单次分配对照（平均上限 256，不等同于三次采样预算）。'])
table('方法 正确 请求 总tokens',[[r[k] for k in ['policy','correct','calls','tokens']] for r in read('subset100') if r['policy'] in ['route','length','gain2','route2']])
lines.extend(['','## 端到端实测','困难题第 101–160 题分成三个批次，串行、轮换策略执行顺序。包含在线决策及本地缓存写入，不包括历史开发数据加载。'])
rows=[]
for p in ['uniform','route','first']:
    z=group(read('wall'),'policy',p);assert len(z)==3
    t=vals(z,'seconds');rows.append([p,round(st.mean(t),2),round(min(t),2),round(max(t),2),total(z,'calls'),total(z,'correct')])
table('策略 平均秒/批 最短 最长 请求 正确/60',rows)
report='\n'.join(lines)+'\n';(base/'followup.md').write_text(report);print(report)
