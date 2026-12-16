"""Portable classroom chart and experiment tables. No third-party dependencies."""
from pathlib import Path
import csv,html

base=Path(__file__).resolve().parent
def read(name,**filters):
    with (base/('pilot_'+name+'.csv')).open() as f:
        return [r for r in csv.DictReader(f) if all(r[k]==v for k,v in filters.items())]

def chart(groups,caps,title):
    result=['<svg viewBox="0 0 820 320" role="img"><title>'+title+'</title>']
    def x(j):return 60+j*710/(len(caps)-1)
    def y(a):return 252-2.1*a
    for a in range(0,101,20):
        result.append(f'<path d="M50 {y(a)}H790" stroke="#34454f"/><text x="6" y="{y(a)+5}">{a}%</text>')
    for j,k in enumerate(caps):result.append(f'<text x="{x(j)}" y="277" text-anchor="middle">{k}</text>')
    for t,(name,label) in enumerate(groups):
        color=['#6ae6bc','#fbb868'][t]
        rows=read('curve',dataset=name);assert list(map(int,[r['cap'] for r in rows]))==caps
        pts=[(x(j),y(float(r['accuracy']))) for j,r in enumerate(rows)]
        points=' '.join(f'{a},{b}' for a,b in pts)
        result.append(f'<polyline fill="none" stroke="{color}" stroke-width="3" points="{points}"/><text style="fill:{color}" x="{55+t*195}" y="21">● {label}</text>')
        for r,(a,b) in zip(rows,pts):
            v=float(r['accuracy']);dy=-10 if t==0 else 19
            result.append(f'<circle cx="{a}" cy="{b}" r="4" fill="{color}"/><text x="{a}" y="{b+dy}" text-anchor="middle" style="fill:{color}">{v:.1f}</text>')
    return ''.join(result)+'<text x="410" y="311" text-anchor="middle">每次生成上限 / Token</text></svg>'

def table(rows,fields,labels):
    def cell(v):return html.escape(f'{float(v):,.2f}'.rstrip('0').rstrip('.') if '.' in v else v)
    return '<div><table><tr>'+''.join('<th>'+s+'</th>' for s in labels.split())+'</tr>'+''.join('<tr>'+''.join('<td>'+cell(r[k])+'</td>' for k in fields.split())+'</tr>' for r in rows)+'</table></div>'

doc=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>M4 · 什么时候值得先试答？</title>
<style>body{font:16px/1.65 system-ui;margin:auto;max-width:950px;padding:4vw;background:#10191f;color:#e4ecf0}h2,b{color:#6ae6bc}h2{margin-top:2em}p{color:#bfd0db}svg,div{background:#1a2932;border-radius:12px;margin:12px 0}text{font:13px system-ui;fill:#c7d7de}div{overflow:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}th,td{padding:7px 12px;border-bottom:1px solid #34454f}th:first-child,td:first-child{text-align:left}th{color:#fbb868}</style>
<b>COMP7608 / M4 · DEEPSEEK FLASH</b><h1>什么时候值得先试答？</h1>
<p>真实请求，关闭思考。固定种子 7608，从已有题库重抽 GSM8K 和困难数学各 100 题，每题每档 5 次。图中为直接作答的平均准确率（%），不是逐题最优成绩。</p>''']
doc.append(chart([('gsm','GSM8K'),('hard','MATH Level 4–5')],[64,96,128,160,256,384,512,768,1024],'不同预算的准确率'))
doc.append('<h2>01　试答长度 · 200 题混合批次</h2><p>另抽 200 道开发题拟合 30 近邻。每批 20 题共享 5,120 个输出 Token；各档上限同时用作直接短答、试答和后续题的最低预留。长答 480。direct 关闭试答，m4 仅净值为正且有足够余额时试答，all 全部先试答。试答不能解析才考虑重做。差值和逐批配对区间均相对同档 direct；次数及成本按每轮 200 题平均。</p>')
cols='k policy mode accuracy mean_probes mean_retries mean_tokens delta_vs_direct lo hi'
labels='短答 策略 重做方式 正确率% 试答 重做 总Token 差值pp 下界 上界'
doc.append(table(read('allocation',dataset='repeat'),cols,labels))
if not read('allocation',dataset='repeat',k='32'):
    doc.append('<p>32 和 48 档仅完成首轮，另列如下。</p>')
    doc.append(table([r for r in read('allocation',dataset='mixed') if r['k'] in ('32','48')],cols,labels))
doc.append('<h2>02　同一条失败首答，接着算还是重来？</h2><p>仅比较 96 档未解析样本的第二次请求（两组上限均 480），不计两边相同的首答。continue 重新发送题目和部分推理文本，并非底层 KV 缓存复用。</p>')
doc.append(table(read('resume'),'dataset mode pairs correct generated inputs total exclusive','题库 方法 配对数 答对 输出 输入 合计 仅此法答对'))
rounds=read('curve',dataset='2024')[0]['samples']
doc.append(f'<h2>03　AIME · 每年 30 题，各档 {rounds} 次</h2><p>HuggingFaceH4/aime_2024 与 opencompass/AIME2025。仅计完整轮次，本次仅观察预算响应。</p>')
doc.append(chart([('2024','AIME 2024'),('2025','AIME 2025')],[96,256,480,1024,2048],'AIME 预算响应'))
doc.append('<h2>04　题目长度压力测试</h2><p>每组使用相同题目配对。original 是原题；ranking_only 只对排序器改写，复用原回答。'+('padded_half 为随机打乱后隔题添加前缀，未向模型请求改写题。' if read('rewrite',variant='padded_half') else 'real 向模型发送改写题。compact / verbose 经数字校验和同模型语义复核，可能仍有误差。padded 为统一添加无关前缀。')+'只在同一组内比较。</p>')
doc.append(table(read('rewrite'),'variant condition policy n mean_chars accuracy changed_actions tokens','版本 条件 方法 题数 字符 正确率% 动作变化 总Token'))
doc.append('<h2>05　同一总 Token 上限下，续写还值得吗？</h2><p>输入与输出等权，每批 20 题共享额度。原题输入长度在各档各轮一致；续写额外预留原题输入长度 + 96 + 64，均核验未超额。5 轮 × 200 题。差值对照为同档关闭试答（direct），区间按 10 批配对重采样，不校正多重比较。相同上限不代表实际用量相同，也不等同于账单。</p>')
doc.append(table(read('cost'),'limit policy mode accuracy mean_tokens probes retries delta lo hi','每题额度 策略 后续方式 正确率% 实耗/轮 试答 追问 差值pp 下界 上界'))
doc.append('<h2>06　实际采集用量</h2><p>同一回答可供多种策略回放。此表按实际请求统计；失败行包括未完成请求。价格及缓存优惠以账户为准。</p>')
doc.append(table(read('usage'),'stage success failed inputs outputs','阶段 成功 未完成 输入 输出'))
(base/'M4_pilot.html').write_text(''.join(doc)+'</html>',encoding='utf8')
