# DISB seed-0 Kaggle check before B300

Use [DISB_Seed0_Smoothed_Replay.ipynb](DISB_Seed0_Smoothed_Replay.ipynb). The GPU queue runs five smoothed exact-step retries on **two NVIDIA T4s**, one fit per GPU at a time. Every fit uses seed 0. The temporal tests retain the previous Kaggle windows and models so that their results speak to the four observed zero-probability failures. The Diabetes test checks the separate teacher-memory repair and the first smoothed projection.

| Notebook job | Earlier failure | What a successful GPU probe has completed |
|---|---|---|
| `diabetes_static` | Diabetes StaticFT ran out of CUDA memory in the categorical teacher before recoupling | Optimizer and EMA update 1, all 2,500 first forward updates at batch 1,024, then the complete smoothed forward projection at block cap 4,096 |
| `airbnb_axial` | Airbnb WindowAxial, first forward refresh | Cycle 1 forward phase, including its length-grouped projection and committed training state |
| `airbnb_seq` | Airbnb SeqFT, first forward refresh of the freshly trained Day-0 initializer | Day-0 cycle 1 forward phase and committed training state |
| `metro_axial` | Metro W24 WindowAxial, first forward refresh | Cycle 1 forward phase and committed training state |
| `metro_seq` | Metro W24 SeqFT, fifth Day-0 refresh | Day-0 cycle 3 forward phase and committed training state. The first four directional phases run on their original schedule. |

Smoothing uses ε = 0.001 on the admissible terminal categorical law inside the recoupling cost. The SeqFT main model uses its original paired training after Day-0. The Diabetes adapter also evaluates the large-state categorical teacher with row-wise kernel operations and preserves batch size. Its CPU loss, gradient and sampling checks are in the [Paper 1 receipt](paper1/FAILURE_AND_CPU_VALIDATION.json). The released B300 Diabetes teacher still uses its original dense implementation. Metro W24 is the diagnostic input here. Metro W96 is the B300 benchmark.

## 1. Import the notebook and attach the earlier Kaggle inputs

1. Download this folder from GitHub. From the repository page, **Code → Download ZIP** includes the folder. Import this folder's notebook into a new **private** Kaggle notebook using **File → Import Notebook**. The notebook embeds the training source, so no separate source upload is needed.
2. In **Add Input**, attach the same private input dataset used in the previous dual-T4 sessions. It can have any Kaggle dataset name. The notebook needs only the two files below. The operator must have read access to that dataset.
3. If setting up a new private input mount, upload the two original `.b64` files from the previous authorized handoff as individual files, keeping their names. The verified binary archives also work without the `.b64` suffix. The older combined mount may include a Rossmann archive; this replay reads the two listed inputs.

| Private input | SHA-256 of decoded archive |
|---|---|
| `paper1-b300-tabpc-scaled-authorized-inputs.tar.gz.b64` | `cfca79cc6b68b267e99220cce90d5e7732ee0035e5932c7d1f34c70f8e554be7` |
| `disb_seed0_cycle_inputs.zip.b64` | `453247f836c47f1b8c6977da9df5061ec754fd9c25dce8a108c92b20ed21e8cc` |

## 2. Verify, then run the probes

1. Leave `MODE = "verify"` and the default five `JOBS`. Run all cells. This checks the embedded code, restores the input workspaces, verifies the source and data files, and prints each exact job command. Look for `Verified input bytes and launch commands`. This step can use CPU.
2. Select **Settings → Accelerator → GPU T4 ×2**. Set `MODE = "probe"`, keep all five jobs, and select **Save Version → Save & Run All**. For Diabetes, the notebook uses the kernel's CUDA PyTorch and checks pinned scientific Python packages. Enable Kaggle Internet if they need installation. For offline execution, attach compatible wheels, set `WHEELHOUSE` to their directory and `ALLOW_PIP_INTERNET = False`.
3. Both GPUs draw from the five-job queue. A freed GPU takes the next job. A failed fit keeps its log and allows the other selected fits to finish. The notebook raises an error at the end if any selected fit or receipt verification failed.
4. Save the complete `/kaggle/working/disb_smoothed_seed0/probe/` directory, including each `JOB.json`, `train.log`, nested receipts, and `QUEUE_*.json`. A hard session cutoff may leave a running marker and no final queue file. Record that case as incomplete. To retry it, select only that job and use a fresh output directory.

## 3. Read the result before moving to B300

- **Four time-series probes.** Check each job's `numerical_result.pilot_status` in the queue JSON. `passed_zero_support` means the target phase completed with actual selected raw zeros, finite smoothed costs, a bijective assignment, and relative Sinkhorn marginal residual at most 1e-8. `passed_finite_only` means the phase passed those numerical checks but encountered no selected zero. Inspect the nested `PILOT_CHECK.json` and `recoupling_numerics.jsonl` for counts and block-level diagnostics.
- **Diabetes.** Require `passed_teacher_memory_and_forward_projection` and the nested `PROBE.json` with T4 peak memory, optimizer/EMA milestones and complete row coverage. This result measures the Kaggle row-wise teacher implementation.
- **Scope.** Five verified GPU receipts establish that these seed-0 recipes cleared their known failure points. The CPU forced-zero challenge supplies separate evidence when a GPU trajectory encounters no zero. Full-budget stability, other seeds, W96 transfer and final sample quality require their own runs. [Archived failure evidence](audit/previous_failures.json) · [Numerical audit](audit/NUMERICAL_REVIEW.md)
- **Optional full rerun.** Set `MODE = "full"` with the same five jobs and use a fresh Kaggle version. This trains the smoothed recipes from seed 0 over ten cycles, with 50,000 main updates per fit plus each SeqFT initializer. Outputs go under `full/`. Probes and full fits have separate identities and directories. Running the five probes is the first decision before allocating full-fit or B300 time.
