# Qwen4 上的 M4-Continue 对照

[五轮分析](analysis.md) · [与旧版 M2 和论文策略的同题对照](previous_vs_m4.md) · [预算切换图表](comparison.html) · [五轮对照表](results/5draw/compare/allocation_compare.csv) · [采集计数](results/ledger.csv)

本目录是 `experiments/cross_model` 下单独的 M4 实验。测试题和预算定义与之前的 13 策略实验有区别。原附件的运行说明保存在 [protocol.md](protocol.md)。附件里的 DeepSeek 参考表没有参与这次两款 Qwen 的训练、回放或评分。

## 本地复核

在本目录使用 Python 3.12 和标准库运行下方命令。全程离线，无需密钥、数据库或原始回答。

```sh
python3 -B reproduce.py
python3 -B previous_vs_m4.py
python3 -B view.py --runs . --out comparison.html
```

第一条命令读取 `questions.json`、`results/observations/` 和 `results/ledger.csv`，在临时目录按附件原算法重建首轮和五轮结果，逐表核对。第二条命令调用同仓库的 `paper_comparison` 和 `replay_qwen.py`，使用 `results/short_features.csv` 中的三项计数复算 [34 行同题对照](results/previous_vs_m4.csv)。第三条命令重新生成图表，可下载到本地离线查看。数值记录保留解析结果、题号、轮次、阶段、结束原因、token 量和延迟。原始文本在本机导出前已核验，数值记录无法重新解析文本。请求失败次数由采集台账单独保存。

- `results/{1draw,5draw}/模型名/` 是附件的策略表和总预算表。首轮已包含在五轮中。
- `results/5draw/compare/` 下的 `allocation_compare.csv`、`cost_compare.csv`、`subgroup.csv`、`continue_vs_restart.csv` 和 `paired_batches.csv` 分别给出输出预算、输入加输出预算、题型、续写对重答和分批配对结果。准确率用百分数，差值用百分点。gap 的方向为 Max 减 35B，gain 为相对本模型 Direct 的变化。计数和 token 均为每轮合计的五轮均值。
- `results/gates.csv` 记录开发集拟合后、预算筛选前的偏好。`draws.csv` 记录每轮动作、得分和模拟开销。`followups.csv` 在各模型自己的同一批首答失败样本上比较两种第二次回答，不涉及批预算筛选或重新采样。
- `results/usage.csv` 按新增成功请求计量采集量，和单个策略的部署开销分开。估价未扣减缓存优惠或免费额度。

## 采集与复现边界

使用附件中的 run.py、analysis.py、provider.py、app.py、prompt.py 和原题文件。acquire.py 针对本仓库的旧开发集缓存检查请求摘要、模型、提示词、解析结果等，每款复用 400 条。新请求用北京百炼地址、关闭思考、服务端默认采样参数，两款并行，各自累计限制 3,200 次，每次发送前写入 SQLite。试跑来自第一轮的 6 道测试题，成功记录复用。历史调用上限只适用于本次采集。附件中的联网命令会发起付费请求，复核已提交结果只需上面的离线命令。

本机已有完整私有缓存时可运行下面的离线命令重建附件格式归档，再导出数值表。它们会重写本目录的派生输出。只有保留原始 SQLite 台账时才能完整执行。切勿将原始回答、缓存或密钥加入版本控制。

```sh
export QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
for model in qwen4-max qwen4-35b-a3b; do
  for n in 1 5; do
    python3 -B run.py --model "$model" --draws "$n" --replay
  done
done
python3 -B reproduce.py --export
```
