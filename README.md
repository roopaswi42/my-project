# Dynamic Agent Scheduling for Multi-Agent LLM Workflows

## Overview

This project investigates whether rule-based stopping can reduce unnecessary computation in multi-agent LLM workflows while maintaining or improving accuracy.

## Methods

- Full multi-agent workflow
- First agent only
- Reproduced LLM-as-Scheduler (LAS)
- Rule-based dynamic scheduling
- Experimental logistic regression controller

The proposed rules use visible code tests, agent agreement, and program-based mathematical verification.

## Benchmarks

| Dataset | Test tasks |
|---|---:|
| MBPP | 257 |
| HumanEval | 164 |
| GSM8K | 400 |
| MBPP+ | 224 |
| HumanEval+ | 164 |

## Setup

```bash
pip install -r requirements.txt
```

The experiments use Ollama with Qwen2.5:7B agents and a Qwen2.5:14B LAS scheduler.

Reconstruct the trained DistilBERT checkpoint:

```bash
cat artifacts/gate/qwen7b_gate_train257.part-* > artifacts/gate/qwen7b_gate_train257.pt
```

## Reproduce Experiments

### LAS

```bash
python -m las_mbpp.cli.run_from_config configs/mbpp_las_final.yaml --seed 1
python -m las_mbpp.cli.run_from_config configs/mbpp_las_final.yaml --seed 2
```

### Multi-Agent Policies

```bash
python scripts/live_all.py run --seeds 1 2
```

This script reuses completed runs when available.

### Main Results

Recalculate results from saved experiments:

```bash
python scripts/live_all.py table --seeds 1 2
```

### LAS Comparison

```bash
python scripts/compare_runs.py --a results/20261215_190942_las7_test_train257_t0145_s1 results/20261215_192652_las7_test_train257_t0145_s2 --b results/*live_gate_code_s* --name_a LAS --name_b Rules
```

### EvalPlus Results

```bash
python scripts/frozen_controller.py test --scorer artifacts/skip/frozen.json --traces results/plus_c7_code_test_s1 results/plus_c7_humaneval_test_s1
```

## Results

Mean accuracy and total tokens per task across two seeds:

| Method | MBPP | HumanEval | GSM8K |
|---|---|---|---|
| LAS | 69.84% / 1729 | - | - |
| Full workflow | 68.29% / 2916 | 79.88% / 6662 | 91.00% / 4827 |
| First agent | 63.42% / 199 | 80.49% / 423 | 89.75% / 344 |
| Our rules | 71.60% / 1050 | 84.45% / 1359 | 93.12% / 1073 |

EvalPlus regrading (one seed):

| Benchmark | Full workflow | First agent | Our rules |
|---|---:|---:|---:|
| MBPP+ | 64.73% | 60.71% | 67.41% |
| HumanEval+ | 75.00% | 75.61% | 78.05% |

## Repository Structure

- `las_mbpp/workflows/` - Baselines, LAS, and dynamic scheduling
- `las_mbpp/domains/` - Dataset-specific evaluation
- `las_mbpp/skip/` - Rules, features, controllers, and program verification
- `configs/` - Experiment configurations
- `scripts/` - Training, evaluation, and result analysis
- `artifacts/` - Model checkpoints and analysis outputs
- `results/` - Experimental results and execution traces
- `tests/` - Unit tests

## Limitations

The proposed compact six-feature controller has not been fully evaluated.
Visible tests, agent agreement, and generated programs may produce incorrect decisions.
Transfer across different model families remains future work.

Execute generated code only in an appropriately isolated environment.

## DistilBERT Training

- Training tasks: 257
- Validation tasks: 64
- Test tasks: 257
- Epochs: 10
- Best epoch: 7
- Validation AUROC: 0.6830
- Gate threshold: 0.145

## LAS Efficiency Comparison

| Metric | LAS | Our rules |
|---|---:|---:|
| Accuracy | 69.84% | 71.60% |
| Tokens/task | 1728.70 | 1050.24 |
| LLM calls/task | 5.63 | 3.55 |
| Seconds/task | 3.00 | 2.52 |

Accuracy difference is not statistically significant (p = 0.122).

## Retrain DistilBERT

    python scripts/train_gate.py train \
      --runs results/*las7_fixed_train_s1 results/20261215_184639_las7_extra_train201_s1 \
      --split train \
      --val_frac 0.2 \
      --epochs 10 \
      --batch_size 16 \
      --lr 2e-5 \
      --seed 1 \
      --out artifacts/gate/qwen7b_gate_train257_retrained.pt

The training and validation task IDs are recorded in
artifacts/gate/train257_split.json.
