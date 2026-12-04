# Paper 2 · failed seed-0 Kaggle fits

The three archived sessions cumulatively reported four failed exact-step fits. Each failed in the recoupling computation with a candidate receiving zero terminal probability. The succeeding Rossmann fit is excluded. No previously failed Energy, ETTh1 or Bike fit was recorded in these sessions.

| Index | Archived index | Dataset and architecture | Last committed raw phases | Pilot ends after | Updates through pilot |
|---:|---:|---|---:|---|---:|
| 0 | 4 | Airbnb, maximum 50 actions, WindowAxial | 0 | Cycle 1 forward refresh | 2,500 |
| 1 | 6 | Airbnb, lag-2 SeqFT | 0 | Day-0 cycle 1 forward refresh | 1,000 |
| 2 | 8 | Metro W24, WindowAxial | 0 | Cycle 1 forward refresh | 2,500 |
| 3 | 10 | Metro W24, SeqFT | 4 | Day-0 cycle 3 forward refresh | 5,000 |

Each rerun starts from seed 0. WindowAxial uses the final support-smoothed law at all forward and backward refreshes. SeqFT uses the same law at both Day-0 refresh directions and follows the original paired main-stage learner. The archived T4 matrix and source receipts bind the data, model, batch, block, lag, FP32 settings, optimizer, split and schedule. Each full fit has ten main cycles totaling 50,000 updates. SeqFT additionally trains its own 20,000-update Day-0 model. No raw-weight checkpoint is used to initialize the new law.

## Running

Set P2 to this directory. Attach the original portable Kaggle archive to a private job and set PORTABLE_ZIP to its path. prepare.py accepts the original zip or its expanded, manifest-bound mount. Set WS to a new source workspace and WORK to a separate persistent output root. The top-level notebook handles a base64-encoded mount when needed.

```bash
python -B "$P2/prepare.py" --portable-input "$PORTABLE_ZIP" --workspace "$WS"
python -B "$P2/launch.py" list
CUDA_VISIBLE_DEVICES=0 python -B "$P2/launch.py" run --index 0 --workspace "$WS" --work "$WORK" --probe
```

Select indices 0 through 3 in turn. On a two-T4 notebook reserve the assigned single visible GPU per subprocess. The pilot runs the full archived geometry to the identified milestone, writes an immutable checkpoint and numerical receipt, verifies them, then stops. For the optional full run, omit --probe and add --resume to continue the same fit. A compatible interrupted pilot can likewise use --probe --resume. A wall-time cutoff uses the original committed-checkpoint continuation behavior; use the same compatible software environment. The original Kaggle package versions are recorded in PRIOR_FAILURES.json.

## Interpreting receipts

Each projection writes recoupling_numerics.jsonl with the phase, direction, expected non-singleton fiber blocks, observed block IDs, selected raw zero probabilities and term counts, minimum smoothed selected probability, cost range, original Sinkhorn iterations, diagnostic marginal residuals and assignment bijectivity. The plan is normalized to unit total solely for checking row and column sums against 1/n. The relative residual threshold is 1e-8. A completed singleton-only projection supplies no nontrivial block evidence. Interrupted attempts stay visible alongside retries.

PILOT_CHECK.json binds the completed target refresh to PILOT_CHECKPOINT.pt. A passed_zero_support verdict means the production-sized target phase actually encountered and smoothed a raw zero. A passed_finite_only verdict establishes finite completion and balanced projections there. Rerunning with the new coupling can change which zeros are encountered. Run the independent forced-zero challenge from the top-level audit folder for an additional controlled test.

```bash
python -B "$P2/verify.py" --run "$RUN" --require pilot
python -B "$P2/verify.py" --run "$RUN" --require full
```

Full verification checks source identity, original production geometry, both stage budgets, complete projection audit coverage, committed checkpoints, and one saved draw per readout at every cycle. Inspect individual metric results in the cycle receipts. Run verify.py without --require to inspect partial progress. The shortened --cpu-check exercises one optimizer update per phase, one main cycle, one initializer cycle for SeqFT, two to four sampled test paths according to the fixture and no production quality estimates. CPU validation does not establish a T4 pilot pass.
