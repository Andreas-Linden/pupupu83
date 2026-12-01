# DISB Paper 1 static FT model selection

The anchor is News static FT from [the same Kaggle execution as the selected Rossmann models, version 375939771](https://www.kaggle.com/code/perperper/disb-rossmann-news-seed-0?scriptVersionId=375939771). It models a complete static row with a token for each numerical feature and categorical state, including auxiliary numerical-atom gates. Per-field Fourier embeddings, column embeddings, a summary token and bridge-time modulation feed four Transformer blocks. The forward and backward networks use separate weights and emit numeric drift and categorical endpoint heads. Each News direction has **1,486,061 trainable parameters**, width 128, four heads, and FFN width 512.

The historical News model ran on 35,679 canonical TRAIN rows, with 46 numeric columns and two native categorical columns. Its codec fits quantiles on the TRAIN non-atom population and selects up to three atoms per numeric field under a strict greater-than-5% rule. It fitted 56 atom values in 26 additional categorical gates. Inverse decoding restores categorical labels, original units, atom values and the original integer grid. The historical Paper 1 source and the shared engine are checksum-pinned in [PLAN.json](PLAN.json).

## Why this recipe

The saved forward and backward checkpoints carry 22,500 updates each at cycle 9. Replaying the original decoded draw banks reproduced their marginal KS and TV. The original held-out utility receipt uses the full 3,965-row TEST cohort. The fit planned ten cycles and committed nine, so these results are historical convergence evidence.

| Historical cycle-9 readout | Mean numeric KS ↓ | Mean categorical TV ↓ | LR detector AUC → 0.5 | XGB detector AUC → 0.5 | XGB utility RMSE ↓ |
|---|---:|---:|---:|---:|---:|
| Continuous mean, sampled categories | 0.01422 | 0.01371 | 0.51220 | 0.77510 | 0.81826 |
| Noise on | 0.01406 | 0.01371 | 0.51410 | 0.78850 | 0.85453 |

Both readouts give close univariate marginals on the original seed. XGBoost still distinguishes synthetic from real rows. This run supplies the exact selected model, operator and fitted-codec provenance and a measured historical reference for the B300 campaign. The earlier released B300 Paper 1 recipe changed the News width/depth, quantile-atom policy, precision, minibatch, block cap, warmup and EMA. Those changes prevent its use as a replay of the requested historical recipe. [Executed notebook, exact checkpoint hashes and decoded metric receipts](MODEL_EVIDENCE.json).

## What changes in the B300 release

News uses the original network class and historical fitting engine. The configured budget increases from 2,500 to 5,000 optimizer updates per direction per cycle, over the same ten cycles. Batch 1,024, block cap 4,096, 16 bridge steps, σ = 0.1, α = 1, Adam learning rate 0.0003, 200-update directional warmup, weight decay 0.0001, and clipping at norm 1 remain common. The archived EMA decay is min(0.999, (1 + n)/(10 + n)) after directional cumulative update n. The historical normalized endpoint cost uses the endpoint continuous and categorical reference-transition cost with domain normalization, the original CPU FP64 Sinkhorn, and assignment by plan mass. This is the archived Paper 1 operator. The B300 campaign trains fresh seeds 0–4 and moves to B300 hardware. The archived T4 continuation checkpoint remains evidence for the original run.

| Dataset | Width / FFN / blocks | Heads | Trainable parameters per direction |
|---|---|---:|---:|
| News | 128 / 512 / 4 | 4 | 1,486,061 |
| Adult | 128 / 512 / 4 | 4 | 1,304,538 |
| Beijing | 128 / 512 / 4 | 4 | 1,300,042 |
| Default | 128 / 512 / 4 | 4 | 1,341,147 |
| Diabetes | 144 / 576 / 6 | 4 | 3,023,656 |
| Magic | 96 / 384 / 4 | 4 | 738,796 |
| Shoppers | 128 / 512 / 4 | 4 | 1,317,510 |

Adult, Beijing, Default and Shoppers keep the News trunk and adjust only the dataset-token and output shapes. The smaller Magic table and higher-cardinality Diabetes table retain their existing narrower and larger architecture tiers, respectively. All other process settings follow News, including the original TRAIN codec rules and operator. The listed sizes were instantiated on the canonical TRAIN schemas. These are architecture choices for new fits. Their performance remains to be measured. [Configuration and launch instructions](README.md).
