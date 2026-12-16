#!/usr/bin/env python3
"""Build a standalone Chinese five-draw M4 viewer from policy CSVs, offline.

Usage: python -B view.py --runs DIR --out report.html
Only pilot_allocation.csv and (if present) pilot_cost.csv are read from
DIR/results/5draw/MODEL, falling back to DIR/MODEL_5draw per model.
No JavaScript or external resources are required.
"""
import argparse
import csv
import math
from html import escape
from pathlib import Path

MODELS = {"qwen4-max": "Qwen4-Max", "qwen4-35b-a3b": "Qwen4-35B-A3B"}
N, SAMPLES = 200, 5
LIMITS = (256, 320, 360, 400)
NAMES = {
    "direct": "Direct", "m4_continue": "M4-Continue", "m4_restart": "M4-Restart",
    "all_continue": "All-Continue", "m4_hybrid": "M4-Hybrid",
    "all_restart": "All-Restart", "all_hybrid": "All-Hybrid",
    "route2": "Route 2", "length": "Length",
}
COST_KEYS = ("direct", "m4_continue", "m4_restart", "all_continue")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def results_dir(runs, slug):
    """Use one folder per model to keep the two policy tables paired."""
    preferred = Path(runs) / "results" / "5draw" / slug
    if (preferred / "pilot_allocation.csv").is_file():
        return preferred
    return Path(runs) / (slug + "_5draw")


def read_model(folder):
    """Filter repeated draws, verify the paired baseline and preserve budget gaps."""
    buckets = {256: {}}
    files = [(True, folder/"pilot_allocation.csv"), (False, folder/"pilot_cost.csv")]
    for main, path in files:
        if not main and not path.exists():
            continue
        for row in read_csv(path):
            if main and (row["dataset"] != "repeat" or int(row["k"]) != 96):
                continue
            if main and (int(row["samples"]) != SAMPLES or int(row["n"]) != N):
                raise ValueError(f"Expected 5 draws of 200 questions in {path}")
            b = 256 if main else int(row["limit"])
            if not main and b not in LIMITS[1:]:
                raise ValueError(f"Unexpected total budget {b} in {path}")
            policy, mode = row["policy"], row["mode"]
            key = policy+"_"+mode if policy in ("m4","all") else policy
            if key not in (NAMES if main else COST_KEYS):
                raise ValueError(f"Unexpected policy {key} in {path}")
            values = {
                "acc": float(row["accuracy"]), "total": float(row["mean_tokens"]),
                "gain": float(row["delta_vs_direct" if main else "delta"]),
                "low": float(row["lo"]), "high": float(row["hi"]),
                "probes": float(row["mean_probes" if main else "probes"]),
                "retries": float(row["mean_retries" if main else "retries"]),
            }
            if main:
                values["out"] = float(row["mean_generated"])
                values["in"] = values["total"] - values["out"]
                values["sd"] = float(row["sd"])
            if (not all(math.isfinite(v) for v in values.values())
                    or not 0 <= values["acc"] <= 100 or values["low"] > values["high"]
                    or not 0 <= values["retries"] <= values["probes"] <= N
                    or not 0 <= values.get("out",values["total"]) <= N*b
                    or values["total"] < values.get("out",0)):
                raise ValueError(f"Invalid totals for {key}, B={b} in {path}")
            bucket = buckets.setdefault(b,{})
            if key in bucket:
                # Direct appears in restart / continue / hybrid with identical results.
                if key != "direct" or bucket[key] != values:
                    raise ValueError(f"Unexpected duplicate {key}, B={b} in {path}")
            bucket[key] = values
    for b, bucket in buckets.items():
        missing = set(NAMES if b==256 else COST_KEYS)-set(bucket)
        if missing:
            raise ValueError(f"Missing policies at {folder.name} B={b}: {sorted(missing)}")
        for key, item in bucket.items():
            if not math.isclose(item["acc"]-bucket["direct"]["acc"],item["gain"],abs_tol=0.0002):
                raise ValueError(f"Paired baseline mismatch for {folder.name} B={b}: {key}")
    return buckets


def signed(v):
    return f"{v:+.1f}".replace("-","−") if v else "0.0"


def tone(v):
    return "up" if v>0 else "down" if v<0 else "even"


def interval(r):
    return f'[{signed(r["low"])}, {signed(r["high"])}]'


def amount(value):
    """The stored values are already means of 200-question totals across draws."""
    return (f'<span class="question">{value/N:,.2f}</span>'
            f'<span class="round">{value:,.1f}</span>')


def condition(b):
    return ("输出 " if b==256 else "总量 ")+str(b)


def heading(b):
    return "仅计输出" if b==256 else "输入和输出合计"


def overview(name, bucket, scale):
    if bucket is None:
        return f'<article class="unavailable"><h3>{name}</h3><p>本档没有记录，未纳入对照。</p></article>'
    base, m4 = bucket["direct"], bucket["m4_continue"]
    gain = m4["gain"]
    lo, hi, dot = [50+50*m4[k]/scale for k in ("low","high","gain")]
    delta = m4["total"]-base["total"]
    diff = ("增加" if delta>0 else "减少" if delta<0 else "相同") + (
        " "+amount(abs(delta)) if delta else "")
    return f'''
    <article>
      <div class="cardheader"><h3>{name}</h3><strong class="pill {tone(gain)}">{signed(gain)} 个百分点</strong></div>
      <div class="scores">
        <div><label>Direct</label><b>{base["acc"]:.1f}%</b></div>
        <span aria-hidden="true">→</span>
        <div><label>M4-Continue</label><b>{m4["acc"]:.1f}%</b></div>
      </div>
      <div class="ci"><span>增益的 95% 区间</span><b>{interval(m4)}</b></div>
      <div class="rail {tone(gain)}" aria-hidden="true">
        <span class="band" style="left:{lo:.6f}%;width:{hi-lo:.6f}%"></span>
        <span class="dot" style="left:{dot:.6f}%"></span>
      </div>
      <div class="ticks" aria-hidden="true"><span>−{scale:g}</span><span>0</span><span>+{scale:g}</span></div>
      <div class="costline"><b>总用量</b><span>{amount(base['total'])} → {amount(m4['total'])}</span></div>
      <div class="tiny">输入与输出合计<span class="question">每题</span><span class="round">每轮</span>{diff}
       <span class="sep">·</span> 平均每轮续答 {m4["retries"]:.1f} 题</div>
    </article>'''


def policy_table(model, bucket, b):
    main = b == 256
    title = f'<h3>{model}</h3>'
    headers = ["策略","准确率","增益","95% 区间"]
    if main:
        headers += ["输入","输出"]
    headers += ["总量","试答题数","再答题数"]
    rows=[]
    for key in NAMES if main else COST_KEYS:
        v = bucket[key]
        direct = key=="direct"
        cells = [f'{v["acc"]:.1f}%',
                 "基准" if direct else f'<b class="{tone(v["gain"])}">{signed(v["gain"])}</b>',
                 "—" if direct else interval(v)]
        if main:
            cells.extend([amount(v["in"]),amount(v["out"])])
        cells.extend([amount(v["total"]), f'{v["probes"]:.1f}',f'{v["retries"]:.1f}'])
        tds = ''.join(f'<td data-title="{h}">{value}</td>' for h,value in zip(headers[1:],cells))
        css = "base" if direct else "main" if key=="m4_continue" else ""
        rows.append(f'<tr class="{css}"><th scope="row">{NAMES[key]}</th>{tds}</tr>')
    thead = ''.join(f'<th scope="col">{h}</th>' for h in headers)
    return (f'<div class="strategy">{title}<table aria-label="{model} {condition(b)}">'
            f'<thead><tr>{thead}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')


def section(data, b, scale):
    cols = ''.join(overview(name,budgets.get(b),scale) for name,budgets in data.items())
    tables = ''.join(policy_table(name,budgets[b],b) for name,budgets in data.items() if b in budgets)
    note = ("只约束输出，输入另计。输入量由总量减去输出量得到。" if b==256 else
            "约束输入与输出的总和。成本表未单列输入和输出，因此只展示总量。")
    return f'''
    <section class="panel panel{b}">
      <div class="section-head"><h2>Direct 与 M4-Continue</h2><p>{heading(b)} · 每题预算 {b} tokens</p></div>
      <div class="cards">{cols}</div>
      <p class="hint">点为 M4-Continue 相对 Direct 的准确率增益，横线为 95% 配对区间，单位为百分点。中线代表两种策略准确率相同，各档共用刻度。</p>
      <div class="section-head"><h2>策略明细</h2><p>每批 20 题 · 批次上限 {20*b:,} tokens</p></div>
      <p class="hint">本档{note}增益与区间以同模型、同预算的 Direct 为基准。试答与再答题数均为每轮 200 题的平均计数。</p>
      {tables}
    </section>'''


STYLE = """
:root{--ink:#132f46;--muted:#4a6377;--line:#d5e0e6;--wash:#f1f5f7;--teal:#006b60;--tealbg:#e5f5f0;--rust:#9d410c}
*{box-sizing:border-box}
body{margin:0;background:#f2f5f7;color:var(--ink);font:16px/1.65 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",Arial,sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;background:white;padding:30px 48px 42px;max-width:1180px;border-top:6px solid var(--teal)}
header,.section-head,.cardheader,.costline,.ci,.ticks,.toolbar,footer{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px}
header,footer{font-size:13px;color:var(--muted)}
header{padding-bottom:16px;border-bottom:1px solid var(--line)}
header b{color:var(--teal);letter-spacing:1px}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(26px,3vw,37px);line-height:1.35;letter-spacing:-.035em;margin:26px 0 9px}
.intro{max-width:985px;color:var(--muted)}
.toolbar{background:var(--wash);border-radius:10px;margin:24px 0 8px;padding:15px 19px;gap:14px}
.toolbar p{font-size:13px;font-weight:600;color:var(--muted);margin-bottom:5px}
.switch{display:flex;gap:2px;background:white;padding:3px;border:1px solid #c7d5dd;border-radius:8px}
.switch label{cursor:pointer;padding:7px 17px;font-size:14px;font-weight:600;border-radius:5px;text-align:center;white-space:nowrap;flex:auto}
.switch label:hover{background:var(--wash)}
input{position:absolute;clip:rect(0,0,0,0);width:1px;height:1px;overflow:hidden}
.panel,.round{display:none}
#draw:checked~.panel .round{display:inline}
#draw:checked~.panel .question{display:none}
.section-head{margin:28px 0 10px}
.section-head p,.hint,.tiny{color:var(--muted);font-size:14px}
h2{font-size:22px;letter-spacing:-.02em}
.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
article{border:1px solid #c7d6df;border-radius:12px;padding:18px 23px}
h3{font-size:19px}
.pill{border-radius:6px;padding:3px 9px;font-size:15px;background:var(--wash)}
.up{color:var(--teal)}.down{color:var(--rust)}.even{color:var(--muted)}
.pill.up{background:var(--tealbg)}.pill.down{background:#fff0e6}
.scores{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:16px;margin:17px 0 13px}
.scores div:last-child{text-align:right;color:var(--teal)}
.scores label{display:block;color:var(--muted);font-weight:550;font-size:14px}
.scores b{font-size:clamp(29px,3.5vw,40px);line-height:1.18;letter-spacing:-1px}
.scores>span{color:#678295;font-size:26px}
.ci{font-size:14px;margin-top:20px}.ci>span{color:var(--muted)}
.rail{height:3px;margin:19px 6px 12px;position:relative;background:#dbe5e9}
.rail:after{position:absolute;left:50%;top:-12px;height:27px;border-left:1px dashed #627989;content:""}
.band{position:absolute;height:5px;top:-1px;background:currentColor;z-index:1}
.band:before,.band:after{position:absolute;content:"";top:-4px;height:13px;width:2px;background:currentColor}
.band:before{left:-1px}.band:after{right:-1px}
.dot{position:absolute;z-index:2;top:-6px;width:15px;height:15px;margin-left:-7.5px;background:currentColor;border-radius:50%;border:2px solid white}
.ticks{font-size:12px;color:var(--muted);position:relative}
.ticks span:nth-child(2){position:absolute;left:50%;transform:translateX(-50%)}
.costline{border-top:1px solid var(--line);padding-top:13px;margin-top:13px;font-size:15px}
.costline>span{font-weight:650}
.tiny{font-size:13px;margin-top:4px}
.sep{padding:0 3px}
.unavailable{background:var(--wash);color:var(--muted)}
.unavailable p{margin-top:14px}
.hint{margin-top:10px}
.strategy{margin-top:20px}
.strategy h3{margin-bottom:7px;font-size:17px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
td,th{text-align:right;padding:8px 9px;border-bottom:1px solid var(--line)}
th:first-child{text-align:left}
thead th{color:var(--muted);font-size:13px;background:var(--wash);font-weight:650}
tbody th{font-weight:550}
tbody tr.main{background:var(--tealbg)}
tbody tr.main th{box-shadow:inset 4px 0 0 var(--teal);font-weight:700}
tbody tr.base th{box-shadow:inset 4px 0 0 #7995aa}
tbody tr:hover:not(.main){background:#f6f8fa}
tbody td:nth-child(4){color:var(--muted);font-size:13px}
details,.notes,footer{border-top:1px solid var(--line);margin-top:25px;padding-top:16px}
summary{cursor:pointer;font-weight:600}
summary:focus-visible{outline:3px solid #bb6311}
dl{display:grid;grid-template-columns:172px 1fr}
dt,dd{padding:7px 0;margin:0;font-size:14px;border-bottom:1px solid var(--line)}
dt{font-weight:650}dd{color:var(--muted)}
.notes ul{padding-left:18px;font-size:14px;color:var(--muted)}
.notes li+li{margin-top:6px}
@media(max-width:950px){
 main{padding:23px}
 article{padding:16px}.switch label{padding:7px 12px}
 td,th{padding:8px 5px;font-size:13px}
}
@media(max-width:800px){
 main{padding:17px 15px 28px}.intro{font-size:14px}
 .cards{grid-template-columns:1fr;gap:12px}
 .toolbar{padding:12px;flex-direction:column;align-items:stretch}
 .switch label{padding:8px 3px;font-size:13px}
 .cardheader h3{font-size:17px}.pill{font-size:13px;padding:3px 6px}
 h2{font-size:20px}.section-head{gap:2px;margin-top:22px}
 .section-head p,.hint{font-size:13px}
 table,tbody{display:block}
 thead{position:absolute;clip:rect(0,0,0,0);width:1px;height:1px;overflow:hidden}
 tbody tr{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));margin-bottom:9px;border:1px solid var(--line);border-radius:7px;overflow:hidden}
 tbody td,tbody th{display:block;white-space:normal;text-align:left;border:0;padding:6px 9px;grid-column:span 2;font-size:14px}
 tbody th{grid-column:1/-1;background:var(--wash)}
 tbody tr.main th{background:#d8eee9}
 tbody td:before{display:block;content:attr(data-title);font-size:12px;color:var(--muted)}
 tbody td:nth-child(4){font-size:13px;color:var(--ink)}
 tbody td:nth-child(2),tbody td:nth-child(3){grid-column:span 1}
 tbody td:nth-child(4){grid-column:span 4}
 .panel256 tbody td:nth-child(n+8){grid-column:span 3}
 dl{display:block}dt{border:0;padding-bottom:0}dd{padding-top:0}
}
@media(max-width:640px){
 tbody tr{grid-template-columns:repeat(12,minmax(0,1fr))}
 tbody td{grid-column:span 4}
 tbody td:nth-child(2),tbody td:nth-child(3){grid-column:span 3}
 tbody td:nth-child(4){grid-column:span 6}
 .panel256 tbody td:nth-child(n+8){grid-column:span 6}
}
@media(max-width:380px){
 .switch label{font-size:12px;padding:7px 1px}
 .toolbar{padding:8px}tbody td{padding:6px 4px;font-size:13px}
 .costline>span{font-size:13px}.tiny{font-size:12px}
}
@media print{
 @page{size:A4;margin:10mm}
 main{padding:0}body{background:white}
 .toolbar,input,details{display:none}
 .panel{display:block;break-before:page}.panel256{break-before:auto}
 .cards{grid-template-columns:repeat(2,minmax(0,1fr))}
 .strategy,article{break-inside:avoid}
}
"""


def render(runs, output):
    data = {label:read_model(results_dir(runs, slug)) for slug,label in MODELS.items()}
    available = [b for b in LIMITS if any(b in record for record in data.values())]
    peak = max(abs(rows["m4_continue"][key]) for record in data.values()
               for rows in record.values() for key in ("gain","low","high"))
    scale = max(1,math.ceil(peak*1.05))
    selectors = [("b"+str(b),condition(b)) for b in available]
    units = [("one","每题平均"),("draw","平均每轮合计")]
    css, radios = [], []
    for group, btns in (("limit",selectors), ("unit",units)):
        for i, (k, label) in enumerate(btns):
            checked = " checked" if i==0 else ""
            radios.append(f'<input type="radio" id="{k}" name="{group}" aria-label="{escape(label)}"{checked}>')
            css.append(f'#{k}:checked~.toolbar label[for="{k}"]{{background:var(--ink);color:white}}')
            css.append(f'#{k}:focus-visible~.toolbar label[for="{k}"]{{outline:3px solid #d87f24;outline-offset:2px}}')
            if group=="limit":
                css.append(f'#{k}:checked~.panel{k[1:]}{{display:block}}')
    def buttons(btns):
        return ''.join(f'<label for="{k}">{escape(label)}</label>' for k,label in btns)
    panels = ''.join(section(data,b,scale) for b in available)
    gaps = []
    for b in LIMITS[1:]:
        missing = [name for name,record in data.items() if b not in record]
        if missing:
            gaps.append(f'总量 {b}（{"、".join(missing)}）')
    skipped = "无对应结果的档位为"+"、".join(gaps)+"，未填充为零。" if gaps else "两个模型的三个总量档都有记录。"
    page = f'''<!doctype html>
<html lang="zh-Hans">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none';style-src 'unsafe-inline';base-uri 'none';form-action 'none'">
<title>M4-Continue 五轮对照 · COMP7608</title>
<style>{STYLE}{"".join(css)}</style>
</head>
<body><main>
<header><b>COMP7608 &nbsp; / &nbsp; M4-CONTINUE</b><span>两款 Qwen &nbsp; · &nbsp; 200 道测试题 &nbsp; · &nbsp; 5 轮采样</span></header>
<h1>短答后选择性续写，准确率有何变化？</h1>
<p class="intro">Direct 直接选择短答或长答。M4-Continue 还可以先试答，遇到截断或无法解析的答案时，在预算允许下带着已有步骤继续作答。</p>
{"".join(radios)}
<div class="toolbar">
  <div><p>每题平均预算（tokens）</p><div class="switch">{buttons(selectors)}</div></div>
  <div><p>用量显示单位（tokens）</p><div class="switch">{buttons(units)}</div></div>
</div>
{panels}
<details><summary>各策略如何作答？</summary><dl>
<dt>Direct</dt><dd>用开发集中最相近的 30 道题估计收益与用量，在短答（上限 96 tokens）和长答（上限 480 tokens）之间选择。每题只答一次。</dd>
<dt>M4</dt><dd>在直接作答之外加入试答选项。根据开发集估计，试答更划算且能为二次作答预留预算时才试答。</dd>
<dt>All</dt><dd>每题都先做短答。只有短答被截断或无法解析且预算足够时才再次请求。</dd>
<dt>Continue / Restart</dt><dd>Continue 在二次请求中附上之前的作答，Restart 只提供原题并从头作答。</dd>
<dt>Hybrid</dt><dd>依据开发集估计的收益和成本，为每题选择续答或从头作答。</dd>
<dt>Route 2 / Length</dt><dd>Route 2 在预计长答能提高正确率且预算充足时选择长答。Length 优先为题干短的题分配长答。</dd>
</dl></details>
<section class="notes"><h3>怎样读这组结果</h3>
<ul>
<li>开发集和混合测试集各 200 题。测试集含 100 道 GSM8K 和 100 道较难数学题。五轮使用同一套题，每轮 10 批，并没有增加独立题目数。</li>
<li>主表只使用五轮汇总行。每轮用量为 200 题的整轮合计，按五轮取平均。每题平均用量再除以 200。试答与再答题数也按五轮取平均，因此可以有小数。</li>
<li>输出档只约束生成量，总量档同时约束输入与输出。若任一批的基础输入加每题 96 tokens 的预留超过预算，脚本跳过该档。{skipped}</li>
<li>在同一个批次内先对五轮配对差值取平均，再对 10 批有放回抽样 4,000 次。区间仅表示同一模型内部相对 Direct 的差值，不能直接解读为模型间的差异。</li>
<li>各策略复用候选回答，策略用量不能相加估算 API 账单。计量单位是 token，不同模型的分词和单价可能不同。</li>
</ul></section>
<footer><span>Adaptive Inference Budget Allocation</span><span>五轮配对回放 · 本地离线报告</span></footer>
</main></body></html>'''
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Make an offline Chinese M4 comparison report.")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(args.runs, args.out)
