# M0 / M1 实验

`experiment.py` 是正式实验入口，原先的 `app.py` 继续负责六题演示。需要 Python 3.9+，使用同目录的 `.deepseek-key` 或 `DEEPSEEK_API_KEY` 环境变量。正式实验结果写进指定目录。

## 先校准，再跑独立测试

从本目录执行。默认批大小 20，首答上限 96，长重试上限 480。预设的 160、256、384 是每个档位的**平均每题预算**，整批上限分别等于该值乘以实际批内题数。先看校准集，再定正式参数。

```sh
python3 -B experiment.py --dataset data/gsm8k.jsonl --output runs/calibration --plan
python3 -B experiment.py --dataset data/gsm8k.jsonl --output runs/calibration \
  --eval-split calibration --cache runs/shared.sqlite3
```

校准后保留所选设置，换输出目录和评估集。下面用默认设置示例。

```sh
python3 -B experiment.py --dataset data/gsm8k.jsonl --output runs/test \
  --eval-split test --cache runs/shared.sqlite3 --budget-per-question 160 256 384
```

`--plan` 只检查题库并打印请求数和生成 token 的保守上界。缩小试跑可以加 `--dev-limit 4 --eval-limit 8 --batch-size 4`。同一个缓存可重用答案和续跑，改 `--sample-id` 会生成一批新的模型输出。结果清单记录实际跑过的题号、分批及参数。开发标注用的调用和缓存实际消耗另外记录。`--precompute-retries` 并行生成逐题长答供配对回放，策略的预算账本只计算该策略选中的重试。

## 实验口径

- **M0 比较整个策略。** 同一批题、同一总生成上限。均分按当前档位逐题重新调用。随机重试、截断优先复用首答，重试前预留本次上限，调用后扣实际生成量。主实验每道题最多重试一次，整批重试次数由余额决定。
- **M1 比较挑题规则。** 在开发题上按首答状态估计救回率、改错率。M1-1 按救回率排序，M1-2 按救回率减改错率排序。两组在主实验采用和 M0 一样的预算规则，另跑一次固定重试次数对照。若某批余额无法为指定次数预留足额 token，就用两组共同能保证的次数；没有可保证的重试时，该批不进入固定次数对照。
- **配对比较。** 各策略使用同样的测试分批、短答和被选中题的长重试结果。选题只用事前可见信号，标准答案用于开发集估计概率和测试结束后评分。输入 token 单独记录。置信区间按同一批题的策略差值做配对 bootstrap，只有一批时留空；少量批次的区间仅供试跑检查。

## 数据和结果

`data/gsm8k.jsonl` 来自 [GSM8K 官方题库](https://github.com/openai/grade-school-math)。开发集和校准集来自官方训练文件中的不同题目，测试集来自官方测试文件。转换保留可精确评分的整数题，固定种子抽取 400 道开发题、100 道校准题、200 道测试题。需要重建时，把官方 `train.jsonl`、`test.jsonl` 放到一个目录，再运行 `python3 -B prepare_gsm8k.py --source-dir 路径 --output data/gsm8k.jsonl`。自定义题库每行须含 `id`、`question`、`answer` 和 `split`，不同集之间题号和题干不得重复。

### 双题库设计

| 数据 | 开发 | 校准 | 测试 | 用途 |
|---|---:|---:|---:|---|
| GSM8K | 400 | 100 | 200 | 复用现有正式结果，检验基础数学题上的效果 |
| MATH-500 | 400 | 100 | 500 | 检验方法在竞赛数学题上能否复现 |
| MATH-500 整数子集 | 255 | 60 | 311 | 使用现有整数判分器试跑 |

完整 MATH-500 数据见 `data/math500.jsonl`。测试保留官方 500 题。开发和校准题从 PRM800K 文件中的原始 MATH 训练集抽取，按题型和难度轮流取样，排除重复题号和规范化后相同的题干。保留原始题号、题型、难度及标准答案。重建命令见 `python3 -B prepare_math500.py --help`，源文件与输出文件的校验值见 `data/math500_manifest.json`。 [官方训练数据来源](https://github.com/openai/prm800k/tree/main/prm800k/math_splits) · [MATH-500 数据集](https://huggingface.co/datasets/HuggingFaceH4/MATH-500)

整数子集见 `data/math500_integer_pilot.jsonl`，可传给当前实验脚本。完整数据含分数、根式、表达式等答案，正式运行前须接入数学等价判分，并在校准集确认其口径。汇报时明确标出测试的是完整 500 题还是 311 题整数子集。

正式报告将两套题库分别列出。在各题库自己的开发集估计 M1 参数，在校准集定好设置后才评测测试集。两套题使用同样的策略和平均每题预算档位。MATH-500 可按难度复查结果，判断低预算收益集中在哪类题。

- `summary.csv` 按档位和策略列出正确率、实际输入与生成用量，及救回、改错数。
- `comparisons.csv` 提供配对正确率差、生成 token 差和 95% 置信区间。
- `questions.csv` 记录每题首答状态、选题结果和最终分数。
- `results.json` 保存参数、开发集估计、批次选择顺序和总表。原始 API 输出缓存在 SQLite 中。

### 补充对照

- **按实际成本约束重试。** `followup.py cost` 用同一批均分作答的实际生成 token 给重试组设硬上限，重试前仍须预留整次上限。只读已有答案；输出会列出因首轮成本已超限而无法配对的批次。这里用的是回溯预算，用来检验重试在均分实际成本以内的表现。
- **三次短答投票。** `followup.py vote` 复用正式测试的题和分批，在平均每题 256 token 的档位做三次独立作答，每次最多 85 token。有效答案按票数排序，平票取较早出现的并列答案，三次均无法解析则判错。调用开销包含三次回答。
- **带首答续做。** `continuation.py` 在相同批次内按截断优先选出同一批题，事前为两组都预留足量生成预算。一组复用从头重做记录，另一组把截断的首答文字和原题一并发给模型。每次生成上限相同。输出同时报告整批成绩和选中题的第二次作答成本，包括输入 token。

从本目录运行以下示例。MATH 整数子集分别使用 `data/math500_integer_pilot.jsonl`、`runs/math-integer-test`、`runs/math-integer.sqlite3` 和 `runs/followup-math`。

```sh
python3 -B followup.py cost --dataset data/gsm8k.jsonl --source runs/test \
  --cache runs/shared.sqlite3 --output runs/followup-gsm8k
python3 -B followup.py vote --dataset data/gsm8k.jsonl --source runs/test \
  --output runs/followup-gsm8k --vote-budget 256
```
