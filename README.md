# Adaptive Inference Budget Allocation for LLM Agents

Compare uniform generation with four retry policies under a shared batch budget. The original evaluation includes 200 GSM8K questions and 311 integer-answer MATH-500 questions.

## Reproduce the plan

Use Python 3.9+ from the repository root. This command makes no model requests.

    python3 src/experiment.py --dataset data/gsm8k.jsonl --output runs/check --plan

Use data/math500_integer_pilot.jsonl for MATH. See src/EXPERIMENT.md for the original protocol. Prefix script filenames in its examples with src/ and run from the root. Live runs require a local DEEPSEEK_API_KEY and incur charges. Never commit credentials or raw caches.

## Team workflow

| Branch | Directory | Task |
| --- | --- | --- |
| cross-model | experiments/cross_model | Compare a second model |
| cross-task | experiments/cross_task | Evaluate ARC-Challenge |
| budget | experiments/budget | Vary budget and retry cap |

Create your branch from main. Read PROMPT.txt in your folder. Use the shared implementation in src/ and import its extract_answer from app.py instead of math_parser.txt. Shared inputs live in data/ and original summaries in experiments/baseline/ (test for GSM8K, math-integer-test for MATH). Continuation comparisons are separate.

Submit a pull request with code, sanitized config, results, figures, analysis.md and reproduction instructions in your folder. Record model version, sample size and actual usage. Keep test labels out of allocation. Distinguish generation caps from realized cost.

Data sources: [GSM8K](https://github.com/openai/grade-school-math), [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), [PRM800K](https://github.com/openai/prm800k).
