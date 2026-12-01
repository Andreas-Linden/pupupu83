# DISB Paper 1 on Kaggle T4

The first T4 runs two matched static FT fits per dataset, 14 total, all at seed 0. The historical arm uses the original normalized endpoint reference cost. The `exact_step_matched` arm replaces that cost with the learned final-step conditional cost. News uses the exact archived model class and the original planned **10 × 2,500 updates per direction = 50,000**. The old run saved 45,000 updates by cycle 9. The other models keep their released shapes and the same fitting process as News. Batch 1,024, block cap 4,096, deterministic FP32 with math attention, Adam, ramped EMA, and normalized endpoint KL with CPU FP64 Sinkhorn remain in use.

The exact arm observes the original stochastic rollout in both directions. For each candidate endpoint, it uses squared error from the learned final Euler mean divided by twice the step variance, plus the negative log probability of each candidate category under the full learned transition. The two arms use the same max scaling, CPU FP64 Sinkhorn, and assignment maximizing plan mass. This compares a conditional terminal cost under the sampled penultimate state.

| Order | Dataset | Canonical TRAIN rows |
|---:|---|---:|
| 1 | News | 35,679 |
| 2 | Diabetes | 61,059 |
| 3 | Beijing | 37,581 |
| 4 | Adult | 32,561 |
| 5 | Default | 27,000 |
| 6 | Magic | 17,117 |
| 7 | Shoppers | 11,097 |

Use the [Kaggle handoff notebook](../DISB_Paper1_Paper2_Dual_T4_Seed0.ipynb) to run this folder and the Paper 2 folder together. Each cycle saves the two decoded draw01 readouts and the historical TRAIN marginal diagnostics. Use the existing manual `score.py` entry point to compute the full pinned benchmark in its separate evaluation environment if needed. Each arm writes to `training/<dataset>/seed0/<law>/`. Pass that directory to `score.py --run` for the chosen law. Cycle 10 is the terminal benchmark. [B300 parent model and checkpoint rationale](MODEL_DESCRIPTION.md) · [Historical evidence](MODEL_EVIDENCE.json)
