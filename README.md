# Adaptive Inference Budget Allocation for LLM Agents

HKU COMP7608 · [Submitted report](COMP7608Report_Updated.pdf) · [DeepSeek and Qwen results](https://github.com/Townley301/adaptive-inference-budget/tree/778b4a444562dd12db89b38ebaad21c802aa302e/experiments/cross_model/results) · [M4 continuation results](https://github.com/Townley301/adaptive-inference-budget/tree/41806930d42d55a5a23d63ef489157fcc6f6d8cf/experiments/cross_model/m4_continue)

Under a shared token budget, which questions should get another attempt? We compare uniform caps, retry rules, learned ranking, direct routing and selective probing. We separate using an existing first answer from paying for a new probe.

## Experiment guide

| Study | Entry points |
| --- | --- |
| Baselines and continuation | [Protocol](src/EXPERIMENT.md), [baseline results](experiments/baseline/), [continuation results](experiments/continuation/) |
| ARC-Challenge and budget sweeps | [B/C harness](experiments/bc/), [policy definitions](experiments/bc/harness/policies.py) |
| M2 and M2+ | [Ranking](experiments/offline/m2/study.py), [extensions](experiments/offline/m2/plus.py), [model checks](experiments/offline/m2/extended/) |
| Mixed pools and routing | [Mixed study](experiments/offline/m2/mixed.py), [holdout](experiments/offline/m2/holdout_report.py), [follow-up](experiments/offline/m2/followup.py) |
| M4 selective probing | [Allocation and demo builder](experiments/offline/m2/m4.py), [restart](experiments/cross_model/m4/), [continuation](experiments/cross_model/m4_continue/) |
| DeepSeek Flash, Qwen4-35B-A3B and Qwen4-Max | [Cross-model code](experiments/cross_model/), [paper comparisons](experiments/cross_model/paper_comparison/) |
| Report generation | [Paired outcomes and sensitivity](report/supplement.py), [TikZ appendices](report/appendix_figures.py) |

The main comparison uses 200 GSM8K questions and 311 integer-answer MATH-500 questions. Each model has 13 policies at three average generation caps (160, 256 and 384) per dataset. Compare policies within matched runs. A common ceiling does not guarantee equal spending.

## Start here

Use Python 3.9+ from the repository root. These commands require no credentials or model calls.

```sh
python3 src/experiment.py --dataset data/gsm8k.jsonl --output runs/check --plan
python3 experiments/bc/tests/test_harness.py
python3 experiments/cross_model/test_offline.py
python3 experiments/cross_model/test_deepseek_offline.py
```

The B/C implementation here ranks M1 by development-set rates only. The original experiment code consulted test correctness during ranking. The regression test checks that the order is independent of those labels. Replaying B/C on original samples requires separate caches.

## Check the team results

The linked branch snapshots preserve the original team outputs. In a clean local copy, use the [DS branch snapshot](https://github.com/Townley301/adaptive-inference-budget/tree/778b4a444562dd12db89b38ebaad21c802aa302e/experiments/cross_model) for the complete `results/` and `paper_comparison/` directories under `experiments/cross_model/`. Then run

```sh
python3 tools/check_results.py
python3 tools/verify_qwen_restart.py
```

The first check validates suite checksums, labels, batch ceilings and 59,787 policy predictions. It writes `report/All_models_new_DS.csv` after matching the digest of 234 summary rows. The second check reconstructs four Qwen restart tables.

## Additional offline replay inputs

The full study requires the team's separate local replay kit. The numeric snapshots, holdout tables, response caches and generated demos are not included in this code release. The kit mirrors this directory layout and includes the cross-model files. Run the two checks above in the kit first. In a fresh kit, run

```sh
python3 tools/prepare.py
python3 experiments/offline/replay.py
python3 experiments/offline/m2/study.py
python3 experiments/offline/m2/plus.py
python3 experiments/offline/m2/holdout_report.py
python3 experiments/offline/m2/followup.py
python3 experiments/offline/m2/m4.py
python3 experiments/offline/m2/pilot_report.py --finish-repeats
python3 report/supplement.py
python3 report/appendix_figures.py
```

Preparation runs once. The replay uses parsed answers, stop reasons, token counts and saved features. It cannot reparse original responses or reproduce rewrite calls. Open `experiments/offline/m2/M4_demo.html` locally after generation. Supplementary model and plotting scripts use scikit-learn and Matplotlib.

Live acquisition can incur charges. Keep API keys in the environment. Use a separate branch for changes and submit a pull request with the model, sample sizes, settings, actual usage and offline checks.

Data sources include [GSM8K](https://github.com/openai/grade-school-math), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), [PRM800K](https://github.com/openai/prm800k), [ARC](https://huggingface.co/datasets/allenai/ai2_arc) and [MATH-lighteval](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval).
