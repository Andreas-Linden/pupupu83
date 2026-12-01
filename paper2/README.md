# DISB Paper 2 on Kaggle T4

The second T4 runs all 23 variants from the selected Paper 2 release at seed 0. WindowAxial uses ten cycles of 2,500 updates per direction. SeqFT uses ten cycles of 5,000 forward updates. Both schedules yield **50,000 main updates**. Each fresh portable SeqFT variant retains its original separate 20,000-update Day‑0 schedule. Rossmann SeqFT retains the original frozen lag-7 calendar-conditioned initializer and performs zero new Day‑0 updates.

| Order | Dataset | Canonical TRAIN rows | Fits |
|---:|---|---:|---:|
| 1 | Rossmann | 54,412 | 3 |
| 2 | Airbnb | 154,655 | 4 |
| 3 | Metro | 38,556 | 4 |
| 4 | Energy | 15,788 | 4 |
| 5 | ETTh1 | 13,936 | 4 |
| 6 | Bike | 576 | 4 |

For each model with training recoupling, the historical arm runs first and `exact_step_matched` runs next. At Rossmann, the unconditional WindowAxial pair runs before the single frozen SeqFT fit. In the other datasets, a WindowAxial pair and a SeqFT pair run on each dataset. The native Rossmann precision path and portable FP32 path follow the B300 parent recipe. Dataset-specific lags, capacity settings, batch and block caps, and decoded per-cycle evaluation stay in use. The per-fit directories preserve both readouts and distinguish terminal results from convergence cycles. [B300 parent model and checkpoint rationale](MODEL_DESCRIPTION.md) · [Historical evidence](MODEL_EVIDENCE.json)
