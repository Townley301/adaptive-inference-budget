# A 组 · Qwen4-Max 跨模型实验

目标是检验预算分配策略换到 Qwen 后是否仍然有效。优先完成两套题的 256 档，额度允许再补全三档。所有命令从本目录执行，Python 3.9+，除画图外只需标准库。无需手写算法或重复购买相同输出。

## 先取得代码

已克隆仓库的同学在仓库根目录运行以下命令。若已有 cross-model 分支，用 git switch cross-model 和 git merge origin/main 更新。请先保存自己的修改。

```sh
git fetch origin
git switch -c cross-model origin/main
cd experiments/cross_model
python3 -B test_offline.py
python3 -B qwen.py plan
```

## 操作顺序

1. 核实账号可用模型为 qwen4-max。参考[官方参数](https://help.aliyun.com/zh/model-studio/qwen4-max)。脚本使用 OpenAI 兼容 Chat Completions，默认北京百炼地址。使用账号对应的可信 HTTPS 接口，在终端环境中设置 DASHSCOPE_API_KEY。如需改区域，用 QWEN_BASE_URL 指向对应的兼容接口根地址，结尾到 /v1。不要把密钥写进代码或聊天。
2. 请求显式发送 enable_thinking=false，max_completion_tokens 为当次上限，其他采样参数采用提供方默认值。若调用方不支持、返回思考内容、usage 异常或截断不符合预期，请停止核对。不能静默改模型。DeepSeek 采用非思考模式，两家默认采样参数和分词方式可能不同。
3. 下表是同一个 QWEN_RUN_ID 下从空缓存起算的累计逻辑请求量。每次执行先去掉 --live 预览。生成上限不含输入或失败重发，按账号实际价格估算并确认费用后再运行。示例没有预留失败额度。失败时可续跑，只有操作者同意才调高累计上限。

| 阶段 | 新增内容 | 累计请求上限示例 |
|---|---|---:|
| Pilot | 每套题各 5 道开发题，短答和长答各一次 | 20 |
| GSM core | GSM8K 开发 400、测试 200，均分 256 | 1,410 |
| MATH core | MATH-500 整数子集开发 255、测试 311，均分 256 | 2,843 |
| Full | 两套题补齐均分 160 和 384，回放全部策略 | 3,865 |

先运行以下两条。确认 20 次请求的模型 ID、答案、finish、输入和输出用量。短答截断出现空答案属正常现象，核查至少一个完整答案，并检查输出没有超过请求上限。试跑也会计费。

```sh
python3 -B qwen.py pilot --dataset gsm --live --max-calls 10
python3 -B qwen.py pilot --dataset math --live --max-calls 20
```

确认试跑通过后按顺序执行，每条执行结束检查 results。只有前两阶段的额度时，交两份 core 即可。

```sh
python3 -B qwen.py core --dataset gsm --live --max-calls 1410
python3 -B qwen.py core --dataset math --live --max-calls 2843
python3 -B qwen.py full --live --max-calls 3865
```

完整一轮最多 1,080,416 个生成 tokens，输入另计。每题独立首答 96 和从头重答 480，测试题另做均分。计算式为 2 × (655 + 511) + 3 × 511。默认并发 3，限流可加 --workers 1。所有请求尝试计入上限。不要同时启动多个进程。重跑相同命令从 runs/qwen.sqlite3 恢复。保持模型、地址、提示及 QWEN_RUN_ID 不变，换快照或采样配置应另起运行并重新确认额度。整轮完成后可用 python3 -B qwen.py replay 离线重算。

## 要报告的实验

| 问题 | 运行及比较方法 |
|---|---|
| 换模型后策略还有用吗 | Uniform、Random、Truncated 优先、M1 Rescue、M1 Net、M2。先算各模型内部相对 Uniform 的增益，再比较两种增益 |
| 观察首答是否有用 | 同一 Ridge 预测器的 ridge_first 对 ridge_q。再看带 _fixed 的两组，固定每批重试次数 |
| 学习算法能否胜过简单规则 | full 的 route 对 length。两者都只看题干、每题一次，区别是 KNN 排序或短题优先 |
| 剩余预算能否利用得更好 | full 的 m2_plus 对 m2。核对正确率、实际生成量、输入量及调用次数，注明短重试复用了同上限的均分记录 |
| 低、中、高预算结论是否一致 | full 对比 160、256、384 三档，报告饱和、无改善和失效情况 |

core 自动生成 10 组，full 为 13 组。只跑 core 时缺少更短或更长的答案，不能伪造 Routing 或 M2+。本次不要求重跑混合 M3、额外模型、重复采样或队友 B/C 的任务。

## 统一实验口径

- 仓库 data 原始划分。每套题分开用 Qwen 开发集拟合各方法，测试集不调参，校准集不参与。按文件顺序取 test，Random(4) 洗牌，每 20 题一批，尾批按实际大小。只发送题干及统一系统提示，答案按 src/app.py 的 extract_answer 解析。
- 每批生成上限为 B × 实际题数。重试组先扣短答用量，按分数排序，每次预留 480，生成后按实际扣减，最多重试一次。可解析才覆盖。Truncated 先挑截断题，有余额继续其他题。M1 按状态救回率或净增益排序，空状态回退到总体。
- M2 取同状态最近 30 个开发样本，以预计净增益除以预计重试生成量。M2+ 跳过非正收益，按余额依次尝试 480、384、256、160。Ridge 正则化系数 10，输入为题长、数字组和运算符数量，首答版再加首答长度、截断和可解析标志。固定次数为每批首答后可以保证的完整重试数。
- Routing 按开发集近邻估计长答相对短答的收益与增量成本，每题预留最低 96，按排序从 480、384、256、160、96 选择可承担的最大上限。length 使用同一规则，短题在前。这里比较相同生成上限，实际开销可能不同。
- deepseek_reference.csv 是原 deepseek-flash 缓存按同一脚本回放的 78 行汇总。不是 Qwen 实测。模型之间不可将同 token 数视为同费用，不能把差异归因于参数量。

## 提交

结果在 results/gsm 和 results/math 下。summary.csv 中 accuracy 为 0 到 1，ms 为缓存调用耗时之和，不代表在线端到端时间。transfer.csv 提供 Qwen 策略增益、按批配对 bootstrap 的 95% 区间、DeepSeek 增益及两者之差，单位均为百分点。区间只针对 Qwen 内部差值。另有 config.json、predictions.csv、batches.csv、development.csv 和 comparisons.csv。累计请求数看最后一次运行的日志，不要跨文件累加。输入输出实际用量只计成功记录，账单需另外核对。

有 matplotlib 时运行 python3 -B figures.py 生成英文图。复制 analysis_template.md 为 analysis.md 并填写。仅提交 results 和 analysis.md，保留本地 runs 缓存，不提交密钥、原始响应、请求头或环境文件。检查暂存区后执行以下步骤，在 GitHub 提交 cross-model 到 main 的 PR，由组长审核。

```sh
git add results analysis.md
git diff --cached --stat
git commit -m "Evaluate Qwen4-Max budget allocation"
git push -u origin cross-model
```
