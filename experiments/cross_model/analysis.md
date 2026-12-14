# Qwen4 跨模型预算分配实验

**COMP7608 · A 组 · 2026 年 12 月 14 日 · 版本 [5b935b6](https://github.com/Townley301/adaptive-inference-budget/tree/5b935b64aef045f7a3909dde74400a89db7328f9)**

**Qwen4-Max 和 Qwen4-35B-A3B 在 MATH 上都受益于动态分配预算。** 平均每题 256 个输出 token 时，M2 相对均分让 Max 多答对 41 题（+13.18 个百分点），让 35B 多答对 37 题（+11.90 个百分点）。同一批 311 题上，两者使用 M2 的最终准确率分别为 91.00% 和 63.34%。简单的短题优先每题只调用一次，准确率分别达到 92.60% 和 70.74%。

本次在 GSM8K 和 MATH-500 整数答案子集上分别比较 160、256、384 三档预算和 13 种策略。下文简称两款模型为 Max 和 35B。DeepSeek Flash 数据来自仓库的[参考汇总](deepseek_reference.csv)，作为同一套策略下的历史对照。

[三模型汇总](results/comparison/combined.csv) · [增益热力图](results/comparison/gains.svg) · [两款 Qwen 的配对比较](results/comparison/paired_qwen.csv) · [采样记录汇总](results/comparison/sampling.csv)

| 模型 | GSM8K · 200 题 | MATH · 311 题 |
| --- | --- | --- |
| Qwen4-Max | [结果](results/gsm/full/summary.csv) · [图表](results/gsm/full/comparison.png) | [结果](results/math/full/summary.csv) · [图表](results/math/full/comparison.png) |
| Qwen4-35B-A3B | [结果](results/qwen4-35b-a3b/gsm/full/summary.csv) · [图表](results/qwen4-35b-a3b/gsm/full/comparison.png) | [结果](results/qwen4-35b-a3b/math/full/summary.csv) · [图表](results/qwen4-35b-a3b/math/full/comparison.png) |

## 主要发现

### 1. 哪些情况下值得看首答？

GSM8K 在 256 档的预算足以让两款模型在两种非固定次数的 Ridge 策略下重答全部 200 题，排序因而没有影响。把重试次数固定为 70 次后，加入首答信息让 Max 多答对 10 题，35B 多答对 23 题。MATH 的预算更紧，首答版相比只看题干的版本，Max 多答对 31 题、35B 多答对 35 题。即使固定次数，仍分别多答对 26 和 29 题。与截断优先相比，Max 的增益区间下界为零，35B 的增益更明确。

下表比较 256 档。首答版为 `ridge_first`，题干版为 `ridge_q`。两者都先作答，再选择重试对象。固定版让每批两种方法的重试次数相等。差值均为百分点，方括号内为按批配对的 95% bootstrap 区间。

| 题库 | 模型 | 首答版 − 题干版 | 首答版 − 截断优先 | 固定重试总数 | 固定后首答版 − 题干版 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K | Max | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 70 | +5.00 [2.50, 8.00] |
| GSM8K | 35B | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 70 | +11.50 [8.00, 14.50] |
| MATH | Max | +9.97 [5.94, 14.47] | +2.89 [0.00, 6.11] | 104 | +8.36 [5.14, 11.58] |
| MATH | 35B | +11.25 [7.19, 14.79] | +9.97 [5.63, 14.79] | 99 | +9.32 [6.11, 12.22] |

### 2. 换模型后，预算分配的收益有多大？

DeepSeek 的增益并非在所有设置下都更大。GSM8K 的 160 档，DeepSeek 用 Routing 提高 13.00 个百分点，高于 Max 的 5.00 和 35B 的 8.00。到 384 档，三者相应增益仅为 −0.50、0.00 和 +1.50 个百分点，均分已接近各自本轮的最高正确率。

MATH 的 160 档，三个模型的 M1 Net 都低于均分，而 Routing 在 Max 上提高了 24.12 个百分点。到 256 档，Routing 增益以 DeepSeek 最大（+20.26），其次是 35B（+17.68）和 Max（+14.79）。M2 的三者差距较小，35B 减 Max 的增益差为 −1.29 个百分点，配对区间为 [−7.40, 4.69]。到 384 档，M2 与 Routing 在各自模型上的正确题数相同。

**256 档的测试准确率**

| 题库 | 模型 | 均分 | 随机 | 截断优先 | M1 Net | M2 | M2+ | 短题优先 | Routing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | DeepSeek Flash | 93.00% | 95.00% | 95.00% | 95.00% | 95.00% | 95.50% | 94.50% | 94.50% |
| GSM8K | Max | 96.50% | 97.50% | 97.50% | 97.50% | 97.50% | 97.50% | 97.50% | 97.50% |
| GSM8K | 35B | 93.50% | 96.50% | 96.50% | 96.50% | 96.50% | 96.50% | 96.50% | 96.50% |
| MATH | DeepSeek Flash | 49.52% | 50.16% | 51.77% | 51.77% | 62.06% | 63.34% | 68.49% | 69.77% |
| MATH | Max | 77.81% | 82.96% | 87.46% | 87.46% | 91.00% | 92.28% | 92.60% | 92.60% |
| MATH | 35B | 51.45% | 50.80% | 52.09% | 52.09% | 63.34% | 64.31% | 70.74% | 69.13% |

**各档准确率之差（百分点）**

每格依次列出 160、256、384 档的结果。前三组差值以各模型同档均分为基准，后两组分别衡量学习排序和利用剩余预算的额外收益。

| 题库 | 模型 | M1 Net − 均分 | M2 − 均分 | Routing − 均分 | Routing − 短题优先 | M2+ − M2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | DeepSeek Flash | +8.00 / +2.00 / 0.00 | +8.00 / +2.00 / 0.00 | +13.00 / +1.50 / -0.50 | 0.00 / 0.00 / 0.00 | +4.50 / +0.50 / +0.50 |
| GSM8K | Max | +5.00 / +1.00 / 0.00 | +5.00 / +1.00 / 0.00 | +5.00 / +1.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| GSM8K | 35B | +4.50 / +3.00 / +1.50 | +7.50 / +3.00 / +1.50 | +8.00 / +3.00 / +1.50 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 |
| MATH | DeepSeek Flash | -5.79 / +2.25 / +6.75 | +2.25 / +12.54 / +7.72 | +13.83 / +20.26 / +7.72 | +1.93 / +1.29 / 0.00 | +3.86 / +1.29 / -0.32 |
| MATH | Max | -2.25 / +9.65 / +3.86 | +0.64 / +13.18 / +3.86 | +24.12 / +14.79 / +3.86 | +2.89 / 0.00 / 0.00 | +7.07 / +1.29 / 0.00 |
| MATH | 35B | -2.25 / +0.64 / +5.47 | +5.79 / +11.90 / +6.43 | +12.54 / +17.68 / +6.43 | +1.61 / -1.61 / 0.00 | +4.50 / +0.96 / 0.00 |

**256 档的配对比较**

| 题库 | 模型 | M2 − 均分 | Routing − 均分 | Routing − 短题优先 | M2+ − M2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K | Max | +1.00 [0.00, 2.50] | +1.00 [0.00, 2.50] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| GSM8K | 35B | +3.00 [0.00, 6.50] | +3.00 [0.00, 6.50] | 0.00 [0.00, 0.00] | 0.00 [-1.50, 1.50] |
| MATH | Max | +13.18 [8.75, 18.31] | +14.79 [10.60, 19.54] | 0.00 [0.00, 0.00] | +1.29 [0.31, 2.39] |
| MATH | 35B | +11.90 [8.12, 15.43] | +17.68 [13.44, 21.86] | -1.61 [-4.82, 1.66] | +0.96 [0.00, 1.99] |

![各模型的均分准确率及另外 12 种策略相对均分的增益](results/comparison/gains.svg)

### 3. 学习排序能否胜过短题优先？剩余预算值得用吗？

GSM8K 的六个 Qwen 配置中，Routing 与短题优先正确题数全部相同。MATH 的 160 档，Routing 相比短题优先，Max 多答对 9 题（+2.89 个百分点，95% 区间 [0.62, 5.94]），35B 多答对 5 题（+1.61 个百分点，区间 [−1.99, 5.79]）。35B 的区间包含零，无法确认其优势。到 256 档，Max 两种方法都给全部 311 题分配了 480 的上限，实际只生成 55,393 个 token，因此结果完全一致。35B 的 Routing 少答对 5 题，配对区间包含零。到 384 档，两款模型都再次打平。

在 MATH 的 256 档，35B 的均分截断率为 48.2%，Max 为 21.2%。提高部分题目的上限能减少截断，但同一批上限并不保证实际用量相同。相对均分，35B 的短题优先多答对 60 题，输入量和调用次数相同，输出增加 19,341 个 token。

[M2+ 相对 M2 的收益](results/comparison/m2_plus_vs_m2.csv)也随预算变化。MATH 的 160 档，两款模型均增加了 25 次短重试，Max 多答对 22 题，35B 多答对 14 题。到 256 档，Max 采用 M2+ 比 M2 多答对 4 题，同时少用 29 次调用、1,985 个输入和 1,251 个输出 token。35B 多答对 3 题，却多用 12 次调用、1,725 个输入和 2,916 个输出 token。到 384 档，两款模型均未再提高正确率。

**[测试集截断题数与比例](results/comparison/truncation.csv)**

96 是重试组首答，160、256 和 384 为均分样本，480 为独立长答。各列均覆盖相同的整套测试题。即使能解析出整数，结束原因为 `length` 时仍计作截断。

| 题库 | 模型 | 96 | 160 | 256 | 384 | 480 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | Max | 38/200 (19.0%) | 12/200 (6.0%) | 1/200 (0.5%) | 1/200 (0.5%) | 0/200 (0.0%) |
| GSM8K | 35B | 70/200 (35.0%) | 20/200 (10.0%) | 8/200 (4.0%) | 5/200 (2.5%) | 3/200 (1.5%) |
| MATH | Max | 201/311 (64.6%) | 125/311 (40.2%) | 66/311 (21.2%) | 28/311 (9.0%) | 20/311 (6.4%) |
| MATH | 35B | 245/311 (78.8%) | 198/311 (63.7%) | 150/311 (48.2%) | 103/311 (33.1%) | 80/311 (25.7%) |

**256 档的策略开销**

下表分别估计只部署某一种策略时的用量。输入和输出单位均为 token。策略之间复用当轮的单次作答，行与行不能相加作为实际账单。M2+ 需要 384、256 或 160 的短重试时复用同题同上限的均分记录。

| 题库 | 模型 | 策略 | 正确题数 | 输入 | 输出 | 调用次数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSM8K | Max | 均分 | 193 | 22,934 | 15,778 | 200 |
| GSM8K | Max | 短题优先 | 195 | 22,934 | 15,607 | 200 |
| GSM8K | Max | Routing | 195 | 22,934 | 15,607 | 200 |
| GSM8K | Max | M2 | 195 | 45,868 | 29,527 | 400 |
| GSM8K | Max | M2+ | 195 | 28,917 | 19,547 | 249 |
| GSM8K | 35B | 均分 | 187 | 22,934 | 19,761 | 200 |
| GSM8K | 35B | 短题优先 | 193 | 22,934 | 20,488 | 200 |
| GSM8K | 35B | Routing | 193 | 22,934 | 20,488 | 200 |
| GSM8K | 35B | M2 | 193 | 45,868 | 36,057 | 400 |
| GSM8K | 35B | M2+ | 193 | 36,055 | 29,554 | 307 |
| MATH | Max | 均分 | 242 | 36,928 | 45,831 | 311 |
| MATH | Max | 短题优先 | 288 | 36,928 | 55,393 | 311 |
| MATH | Max | Routing | 288 | 36,928 | 55,393 | 311 |
| MATH | Max | M2 | 283 | 64,529 | 73,167 | 538 |
| MATH | Max | M2+ | 287 | 62,544 | 71,916 | 509 |
| MATH | 35B | 均分 | 160 | 36,928 | 58,361 | 311 |
| MATH | 35B | 短题优先 | 220 | 36,928 | 77,702 | 311 |
| MATH | 35B | Routing | 215 | 36,928 | 77,673 | 311 |
| MATH | 35B | M2 | 197 | 54,466 | 75,333 | 481 |
| MATH | 35B | M2+ | 200 | 56,191 | 78,249 | 493 |

## Results

We tested 200 GSM8K questions and 311 integer-answer MATH problems. At a budget of 256 output tokens per question, M2 improved MATH accuracy over uniform allocation by 13.18 percentage points for Qwen4-Max (95% paired batch bootstrap interval 8.75 to 18.31) and 11.90 points for Qwen4-35B-A3B (8.12 to 15.43). The DeepSeek Flash reference gained 12.54 points. Max generated 73,167 tokens with M2 versus 45,831 with uniform allocation. On GSM8K, both Qwen models could retry every question. Restricting both ridge variants to 70 retries revealed gains of 5.00 and 11.50 points from first-response features. These intervals capture batch variation in a single run and omit variation across independent generations.

## 采样、费用与局限

- 百炼北京的 OpenAI 兼容接口 `dashscope.aliyuncs.com/compatible-mode/v1/chat/completions`。两款模型均显式设置 `enable_thinking=false` 和 `stream=false`，使用 `max_completion_tokens` 设限。其余采样参数沿用服务默认值。仅发送题干和项目原始系统提示。成功请求均通过模型 ID、思考内容、用量和结束原因检查。服务返回的是模型 ID，未提供可核实的固定快照号。
- GSM8K 开发 400 题、测试 200 题。MATH-500 整数答案子集对应开发 255 题、测试 311 题。分模型、分题库拟合，校准集不参与。按原文件顺序用种子 4 洗牌。每批最多 20 题，GSM8K 共 10 批，MATH 共 16 批，尾批 11 题。预算是每批实际题数乘以 B 的生成上限。重试组首答上限 96，通常为择优重答预留 480，只用能解析的重答覆盖首答。Routing 与短题优先均每题调用一次。
- 每款模型独立新采样，共 2 × (655 + 511) + 3 × 511 = 3,865 条成功记录，含 20 次试跑。两套 256 档核心实验各含 10 种策略。补齐低、高档后，每档 13 种策略。复用了本轮试跑和核心实验记录，未从旧版五策略实验取样。全量三模型共 [234 行汇总](results/comparison/combined.csv)，其中 DeepSeek Flash 的 78 行来自同版本仓库的 `deepseek_reference.csv`，本次没有调用 DeepSeek。
- 适配脚本使用项目原版 `qwen.request` 与 `replay_qwen.evaluate`，按模型隔离缓存标识和输出目录。试跑沿用并发 3，正式采样用单进程、两个模型合计最多 40 个并发请求。耗时从发起请求计至读取完整响应。表中的中位数和 P95 基于成功请求，策略汇总表中的 `ms` 是该策略所选请求耗时之和。并发程度和网络波动会影响耗时，不能将其视为在线端到端延迟。
- 对每项比较按原批次联合有放回抽样 2,000 次，随机种子 42，按抽中题数计算差值。区间只描述本轮样本的批次变动，不涵盖多次调用的采样波动，也未校正多重比较。两款 Qwen 的配对差值方向为 35B 减 Max。与 DeepSeek 的差异只作描述。分词、模型版本和服务默认值可能不同，不宜把相对增益直接归因于模型参数量。

| 模型 ID | 累计请求 | 失败 | 输入 | 命中缓存的输入 | 输出 | 耗时中位数 ms | P95 ms | 原价估算 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| qwen4-max | 3,867 | 2 | 447,188 | 21,248 | 416,546 | 2,090 | 4,236 | ¥16.9683 |
| qwen4-35b-a3b | 3,865 | 0 | 447,188 | 29,440 | 540,651 | 1,168 | 3,772 | ¥1.4764 |

两款模型分别使用运行标识 `taskA-5b935b6-20261214-max` 和 `taskA-5b935b6-20261214-35b`。Max 的两次 480 档请求超时，按原参数重发后成功。35B 无失败。未遇到 HTTP 429，无缺失项，均未达到每款 3,950 次的上限。按未舍入用量计算，两款合计约 **¥18.44**，不含此前的旧版实验。

按北京标准输入和输出单价估算，每百万 token 分别为 [Qwen4-Max](https://help.aliyun.com/zh/model-studio/qwen4-max) 10 元和 30 元，[Qwen4-35B-A3B](https://help.aliyun.com/zh/model-studio/qwen4-35b-a3b) 0.4 元和 2.4 元。已命中缓存的输入包含在输入总量中。[按输出上限拆分的统计](results/comparison/by_cap.csv)列出了各档的实际用量和耗时。估算只计成功请求，未扣除缓存优惠、赠送额度或折扣，无法从接口返回值核实实际账单。

## Reproduction

采样和评分使用 Python 3.12.16，仓库版本为 `5b935b6`。两款模型使用相同的系统提示、题目划分、解析器和策略回放函数。35B 沿用 `qwen.py` 的请求逻辑，模型 ID、运行标识和结果目录独立配置。每个实验目录的 `config.json` 记录请求参数、数据集哈希和用量。英文图表基于 `figures.py` 和 Matplotlib 3.9.4，35B 的图表调整了目录和模型标题。

- Max 结果位于 `results/{gsm,math}`，35B 结果位于 `results/qwen4-35b-a3b/{gsm,math}`。`core` 记录 256 档的 10 种策略，`full` 覆盖三档全部 13 种策略。两者有重叠，做分析时只统计 `full`。
- `predictions.csv` 记录每题的答案与计分，`batches.csv` 记录每批预算，`development.csv` 记录开发集各状态的统计。`comparisons.csv` 和 `transfer.csv` 分别记录模型内策略差异与跨模型增益差。准确率以 0 到 1 的比例存储，差值以百分点存储。
- 下面的命令从仓库根目录执行，只需标准库。第一步用模拟数据测试回放逻辑，随后用已提交的逐题结果核对总分、用量、批次预算和三模型汇总。完整重拟合还需要原始首答特征，采样缓存只保存在本机。以下检查不会调用模型。

```sh
cd experiments/cross_model
python3 -B test_offline.py
python3 -B - <<'PYTHON'
import csv
from collections import defaultdict
from pathlib import Path

def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

root = Path("results")
expected = [dict(model="deepseek-flash", **r) for r in read(Path("deepseek_reference.csv"))]
for model, folder in [("qwen4-max", root), ("qwen4-35b-a3b", root / "qwen4-35b-a3b")]:
    for dataset, n in [("gsm", 200), ("math", 311)]:
        path = folder / dataset / "full"
        groups = defaultdict(list)
        used = defaultdict(int)
        for r in read(path / "predictions.csv"):
            key = r["budget"], r["policy"]
            groups[key].append(r)
            used[key, r["batch"]] += int(r["generated"])
        summary = read(path / "summary.csv")
        assert len(groups) == len(summary) == 39
        for s in summary:
            rows = groups[s["budget"], s["policy"]]
            assert len(rows) == len({r["id"] for r in rows}) == int(s["n"]) == n
            for field in ("correct", "retried", "inputs", "generated", "ms"):
                assert sum(int(r[field]) for r in rows) == int(s[field])
            assert int(s["correct"]) / n == float(s["accuracy"])
            expected.append(dict(model=model, **s))
        for b in read(path / "batches.csv"):
            value = used.pop(((b["budget"], b["policy"]), b["batch"]))
            assert value == int(b["used"]) <= int(b["limit"]) == int(b["n"]) * int(b["budget"])
        assert not used

assert len(expected) == 234
assert expected == read(root / "comparison" / "combined.csv")
print("Verified 234 summary rows and all Qwen batch budgets.")
PYTHON
```
