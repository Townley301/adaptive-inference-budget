# Qwen4-Max cross-model results

记录运行日期、模型返回 ID、提供方与区域、请求参数、完成范围。记下最终累计请求次数、失败数、账单实际费用及币种。注明是否存在模型更新、限流或缓存复用。

## 三条中文结论

1. 在各题库的 256 档，ridge_first 相对 ridge_q 和 truncated 分别变化多少个百分点？固定重试次数时结论如何？
2. Qwen 上 M1 Net、M2 和 Routing 相对 Uniform 的增益与 DeepSeek 有何不同？报告 160、256、384 档的异同及未完成项。
3. Routing 是否胜过短题优先？指出一处无提升或成本较高的情况。对照输入和输出用量以及截断比例，区分相同上限与实际花费。

## Results

Write about 120 words in English. Report sample sizes, policy gains in percentage points, paired intervals, token use, and one limitation. Avoid causal claims about model size.

## Reproduction

列出不包含密钥的命令、Python 版本、提交号、缺失项和异常处理。附 comparison.png 或标明未绘制原因。
