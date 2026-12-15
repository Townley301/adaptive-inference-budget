# COMP7608 · Qwen4 与两篇自适应推理论文的对照

本实验使用 Qwen4-Max 与 Qwen4-35B-A3B 的两轮历史记录，对比项目策略与两篇论文的适配版本。2026 年 12 月 15 日完成离线评估。

**[阅读分析与置信区间](analysis.md)** · [查看配对差值图](results/paired_math.svg) · [原跨模型实验](../analysis.md)

如需交互筛选题库、模型和预算，请将 [report.html](report.html) 下载到本地，用浏览器打开。

| 实验 | 结果 | 统计对照 |
| --- | --- | --- |
| 固定批次生成预算 | [三档预算与开销](results/token/summary.csv) | [456 个配对区间](results/token/paired.csv) |
| 同上限重复采样 | [准确率与覆盖率](results/same_cap/summary.csv) | [配对差值](results/same_cap/paired.csv) |
| 固定 Max 调用份额 | [双模型路由](results/mix/summary.csv) | [路由比较](results/mix/comparisons.csv) |

## 一条命令复核

从仓库根目录执行下列命令，建议 Python 3.12.16，标准库即可。全程离线，不需要密钥、模型权重或原始回答。程序检查文件清单，在临时目录重新生成所有 CSV 和 SVG 并逐字节校验，不会覆盖结果。不同 Python 版本的数学函数可能影响浮点数字符串。

```sh
cd experiments/cross_model/paper_comparison
python3 -B reproduce.py
```

也可以在本实验目录单独运行以下命令。前四条会重写对应的结果文件，最后一条核对原项目的逐题预测。

```sh
python3 -B token_compare.py .
python3 -B same_cap.py .
python3 -B mix.py .
python3 -B chart.py
python3 -B audit_token.py ../results
```

## 数据和实现

- 题库、评分和项目基线取自 [COMP7608 项目](https://github.com/Townley301/adaptive-inference-budget/tree/2a021da38aa64af59a8d2336127afd2dbdebe605)。题目来源为 [GSM8K](https://github.com/openai/grade-school-math)、[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) 和 [PRM800K](https://github.com/openai/prm800k)。直接读取仓库的[题库](../../../data/)、[评分定义](../../../src/app.py)、[策略回放](../replay_qwen.py)和[基线结果](../results/)。
- data 中的 new 来自 13 策略实验，old 来自早前的 5 策略实验。每个模型各有 3,865 组 (题号, 上限) 配对。开发题只有 96、480，测试题另有 160、256、384。未提交原始模型文本、环境变量或完整 API 响应。整数答案空白表示未解析。新版字符数、换行数、等号数足够计算 M2 的文本特征。旧版缺失这些统计，故不交换两轮顺序。这些数据无法复查原始文本的解析过程。
- 首次评估时，8 种原项目策略在两模型、两题库、三档上的 24,528 条输出已逐条与原始预测核对。复核命令会对照上级目录的原始汇总和逐题预测，检查准确率、选题、生成量和调用次数。
- 全部结果为测试集回放。准确率和覆盖率是 0 到 1 的比例，带 pp 的差值和区间以百分点计。CI 方向总是 policy 减 reference。输入 token、生成量和调用数仅计当前策略选中的请求，不含开发训练成本。不同方法复用相同候选，不能逐行累加作为 API 总费。

## 主实验 results/token

每批的输出预算为实际题数乘以 B。使用候选前预留其上限，完成后按实际输出扣减。所有方法均用种子 4 确定顺序和打破并列。测试答案在拟合前从题库剥离。题干特征为字符数、数字组数、运算符个数的 log1p。统计量均基于本题库开发题。

| policy | 实现 |
| --- | --- |
| uniform / length / route | 原版均分、短题优先、按开发集 30 近邻估算每单位额外输出的收益。后两者先为剩余题目各留 96，再从 480、384、256、160、96 选可负担的最大上限。 |
| random / truncated / m1_net / m2 / m2_plus | 项目原版短答重试。M2 用同状态近邻预测重答净收益除以预期输出。M2+ 跳过非正收益，余额不足 480 时依次尝试 384、256、160。可解析时覆盖首答。 |
| d_quota / d_random | [Damani 等 §3–4](https://arxiv.org/html/2410.04707v1) 的二档偏好路由适配及其随机对照。两轮开发集分别以 sigmoid(480 正确指示 − 96 正确指示) 为目标，再对每道题取均值。用题干三特征标准化岭回归，截距不罚，α=10。每批排序前 floor(n × (B−96) / 384) 题得 480，其余 96。固定名额不再分配。 |
| d_recycle / d_grid | 保留同一偏好排序，回收提前停止留下的 token。前者只选 480、96，后者完全沿用项目五档调度，主报告用后者隔离排序差异。 |
| z_elim / z_elim3 | [Zuo & Zhu 算法 1 及 §3.3](https://proceedings.iclr.cc/paper_files/paper/2026/file/d8d2c5f79c53a2a685dbdf93f78c5695-Paper-Conference.pdf#page=5) 的 token 受限适配。K=1，每轮按固定随机顺序遍历未淘汰题，依次取 new 96、new 480。三轮版可再取 old 480。每次保留严格最高分，达到 0.97 退出。无法预留下次上限就停止。 |
| z_noelim / m2_reward | 依次为两轮 ELIM 不淘汰，和保留 ELIM 所有规则但按 M2 顺序重答。两者均共用估分器。 |
| z_sc / sc_round_robin | 采用相同三轮候选顺序，依已解析整数多数投票，同票取最早出现的答案。前者至少两票相同且占所有已采样回答过半才淘汰，后者从不淘汰。未解析不投票，但计入分母。 |

本地结果评分器按模型、题库和单次上限分别拟合。无解析整数得 0 分。其余按停止原因匹配，使用题干三特征、log1p 输出长度、log1p 整数位数和负号标志，按开发集标准差归一化。每个开发题取距离最近的已解析作答，距离相同则平均，最多取 30 道近邻的平均正确率。空状态退回所有已解析开发样本。该分数只能近似判断答案质量，不具备过程奖励模型的逐步验证能力。

summary.csv 为 216 个条件，predictions.csv 记录所选答案与用量，batches.csv 对账，paired.csv 提供 456 个批次配对区间。threshold_reached 也含末轮才达标的题，不等于节省的调用数。settings.csv 检查用一轮或两轮开发数据以及不同淘汰阈值的影响。order_sensitivity.csv 固定采样结果和批次，只改变顺序及同分打破种子 0–31。

## 补充实验

- results/same_cap 单次固定 96 或 480，每题最多两份，第一次 new，第二次 old。Ada-BoK 用开发题两轮正确率作为软标签做逻辑回归，交叉熵之和加 0.5 倍斜率平方和，首份预测收益 λ，第二份 λ(1−λ)。ada_bok 保证每题一次，ada_free 允许 0 次并将两层边际收益合并排序。M2 按相同上限的开发样本重新拟合。ELIM 达阈值可少用额度。所有方法选最终答案时使用同一评分器。covered 只在事后判断至少一份已选样本是否正确。
- results/mix 固定单次 480，按批给 Max 分配 25%、50%、75% 的名额，其余题交给 35B。偏好路由用两模型正确性差的 sigmoid 做岭回归。项目近邻版用开发集 30 近邻预测正确率差，每次升级均占 1 个名额。随机基线用每题被选中概率 k/n 精确求期望，因此期望正确数可为小数。
