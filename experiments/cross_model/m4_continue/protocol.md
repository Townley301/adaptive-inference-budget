> 下文保留附件的原始操作说明。复核本仓库的结果请使用 [README 中的离线命令](README.md#本地复核)。联网采集会产生费用，包含回答原文的 ZIP 仅在本地保存。

# COMP7608 · Qwen M4-Continue 跨模型验证

解压后在包含 run.py 的目录打开终端。Python 3.9+，只用标准库，无需原仓库。先用 `python3 run.py` 查看计划，不联网。Windows 可把 python3 换成 py。

## 运行

沿用上次 DashScope 的环境变量 `DASHSCOPE_API_KEY`。未设置时，Mac/Linux 可在终端执行以下两行，按提示输入自己的 Key：

```sh
export DASHSCOPE_API_KEY="$(python3 -c 'import getpass;print(getpass.getpass("DashScope Key: "))')"
python3 run.py --model qwen4-35b-a3b --live
```

第二个模型单独执行：

```sh
python3 run.py --model qwen4-max --live
```

默认中国内地端点；其他地域按上次配置设置 QWEN_BASE_URL（到 /compatible-mode/v1）。关闭 thinking，其他采样参数用服务端默认值。每个模型首轮 800–1200 次请求，最多 422400 个生成 token，输入另计。遇到限流改用 `--workers 1` 重跑原命令；保留 sqlite3 缓存，成功请求会跳过。不要同时启动同模型的两个进程。失败也计入尝试上限；如确需增加，可追加 `--max-calls 1250`（单模型累计）。

**回传终端最后 `Send back:` 指向的结果 ZIP 即可**，含逐题回答 records.jsonl、策略表 pilot_allocation.csv 和可行总预算表 pilot_cost.csv。不要发送密钥。将 `--live` 换为 `--replay` 可离线复算。

可选：若额度充足，在对应命令加 `--draws 5`，复用第一轮及开发集，五轮合计每模型 2400–3600 次请求。只需回传最终的 5draw.zip。单轮用于初步验证，五轮才与 DeepSeek 重复采样表对齐。

## 实验口径

与 DeepSeek pilot 相同的 200 开发题、200 混合测试题（100 GSM8K + 100 较难数学题），固定打乱，每批 20 题。每题短答 96、独立长答 480；短答截断或无法解析时，带部分推理文本再请求最多 480 token。只发送题干及必要的上文。开发集拟合 30 近邻；测试集回放 direct、M4-Restart、M4-Continue、hybrid、all 等策略，共享候选。无须再跑旧包。

主表每题平均输出预算 256，比较 mode=continue、policy=m4 与 direct 的 accuracy、delta_vs_direct（百分点）、mean_tokens（每轮整批输入+输出）。总成本表另按输入+输出 320/360/400 回放，基础输入加短答预留不足时跳过该档。区间按题批配对重抽样。deepseek_*.csv 为本地参考，mixed 是第一轮，repeat 是五轮均值。不同模型的 token 单价与分词不同。
