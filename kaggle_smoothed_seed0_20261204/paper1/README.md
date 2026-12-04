# Paper 1 Kaggle seed-0 recovery

Diabetes is the only Paper 1 dataset with a recorded failed seed-0 raw exact-step training attempt through Kaggle session 03. News, Beijing and Adult completed that law. Default, MAGIC and Shoppers remained pending in the last combined queue. Both Diabetes laws failed during the categorical teacher loss on a 14.56 GiB T4. In the exact-step attempt, PyTorch requested 1.85 GiB for a dense per-example transition matrix while 1.24 GiB was free. The first directional fit had no completed-cycle checkpoint. This failure preceded the first learned recoupling sweep.

The recovery runs from initialization with the final Paper 1 support-smoothed exact-step operator at ε = 0.001. The recovered Kaggle recipe uses seed 0, the full 61,059-row Diabetes TRAIN split, the original TRAIN-fitted codec, a width-144 depth-6 StaticFT with 3,023,656 trainable parameters per direction, batch 1,024, block 4,096 and 16 transitions. Ten cycles of 2,500 updates in each direction give 50,000 total updates. The source architecture label in the preserved paper options is a legacy dispatch name. The actual dimensions and parameter count come from the failed run’s request.

## Launch and probe

Supply the sealed Paper 1 workspace accepted by the final two-arm release. Its prior-HF restore script reconstructs all 611 files. Assign one visible Tesla T4 to this worker. On a two-GPU notebook set `CUDA_VISIBLE_DEVICES` per worker. Only device-local index 0 is visible inside this process. Training dependencies are listed in `requirements_train.txt`; see the captured prior Kaggle runtime in `FAILURE_AND_CPU_VALIDATION.json`.

```bash
python paper1/launch.py run --index 0 --workspace "$WS" --work "$WORK" --probe
python paper1/launch.py run --index 0 --workspace "$WS" --work "$WORK"
```

The optional probe uses the production training schedule. It records the first completed full-batch Adam/EMA update, all 2,500 updates of the first forward fit, and the complete first recoupling sweep over TRAIN before stopping. Inspect `$WORK/probe/diabetes/seed0/support_smoothed_exact_step/PROBE.json` for progress, pass/fail, CUDA allocation and reservation peaks, and row coverage. The probe produces no completed fit. The full command starts its own run under `$WORK/training`. An interrupted full run can resume from its own completed-cycle state using `--resume`. The two terminal readouts use the shared native path and categorical draws. Each cycle emits its decoded banks. No imputation experiment is part of this recovery.

## GPU memory change

For a uniform categorical kernel the off-diagonal entries share one scalar per example. Writing the kernel as an off-diagonal value times the all-ones matrix plus a diagonal correction allows direct row/column lookup and kernel–vector multiplication. The Kaggle adapter applies this identity for heads with more than 32 categories. The largest Diabetes heads have 670, 695 and 716 states. This removes the batch-by-states-by-states tensors in bridge-marginal sampling and teacher loss. The resulting operations retain one native multinomial draw per row and head and the original full-batch gradient objective. Floating-point reduction order changes for the kernel–vector product. The frozen B300 source retains its dense teacher implementation.

## Validation

```bash
python paper1/validate_ctmc.py --workspace "$WS"
python paper1/launch.py run --index 0 --workspace "$WS" --work "$WORK" --cpu-check
python paper1/launch.py run --index 0 --workspace "$WS" --work "$WORK" --cpu-check --probe
```

The CPU tests compared the new and native losses, gradients, sampled states and RNG state. A guard rejected any high-cardinality dense-kernel call during the batch-1,024 stress test. The reduced real-data run exercised both fits, both projections and both decoded readouts. Production T4 memory, throughput, stabilization and final quality require the actual GPU run. A support-smoothing quality gain cannot be inferred from repairing a teacher-memory failure.
