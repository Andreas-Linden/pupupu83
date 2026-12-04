# Seed-0 Kaggle failure audit

The nine previously attempted raw exact-step jobs include four successful 10-cycle fits, four terminal zero-probability errors and one CUDA memory error. The JSON receipt binds each verdict to the job status, traceback and session execution log. Historical and exact-step data-folder names alone are insufficient to establish a failure.

| Task | First failing operation | Prior elapsed time |
|---|---|---|
| Airbnb WindowAxial | Cycle 1 forward refresh | 381.3 s (session 1), 382.6 s (session 2 retry) |
| Airbnb SeqFT | Cycle 1 Day-0 forward refresh | 96.7 s |
| Metro W24 WindowAxial | Cycle 1 forward refresh | 342.2 s |
| Metro W24 SeqFT | Cycle 3 Day-0 forward refresh, after four committed phases | 694.6 s |
| Diabetes StaticFT | Categorical teacher loss, before projected samples enter the recoupling operator | 15.9 s |

The Diabetes teacher materialized a batch of cardinality-by-cardinality reference kernels. One 1.85 GiB allocation exceeded the device's remaining 1.24 GiB. Smoothing the terminal matching distribution addresses a different operation. Previous successful raw exact-step jobs were News, Beijing and Adult StaticFT and Rossmann W61 WindowAxial.

## Numerical acceptance

Verify the roster, dataset, seed, architecture, split/field schema, stage, run budget, actual block shapes and smoothed training-law identity from the executed process. Index each numerical receipt by phase and block. Count genuine smoothed projection invocations, including all applicable length/fiber groups, and verify that the expected blocks were covered. SeqFT's paired main phases do not use endpoint projection. A full reference-phase replay is stronger evidence than a reduced fixture. A changed coupling changes the subsequent learned path, so a new fit may encounter a different raw probability distribution.

At every recoupling block, check that the source terminal head is finite, nonnegative, normalized within its recorded floating-point allowance, and that target labels and masks are admissible. For epsilon 0.001 and cardinality K, an allowed raw zero must produce probability epsilon/K and categorical cost log(K/epsilon) per affected entry. Count raw selected zeros before applying smoothing. Preserve excluded position/fiber rules. Verify the continuous term independently, the pre-rescaling cost finiteness, and the original normalization and assignment policy. Zero raw-selected counts mean the run establishes execution; a deterministic forced-zero test or replay of the actual failing probabilities is independent evidence of the support fix.

Both native projectors return a globally rescaled matrix exp(log P - max(log P)). For each native plan, check finite/nonnegative entries and finite positive total, then renormalize by its total only for diagnostics. With n candidates, record max absolute row and column marginal errors against 1/n and the corresponding relative errors n times those values. Use the actual immutable native solver parameters and separately declare the tolerance applied to the residual. A reasonable float64 cross-check is relative residual <= 1e-8 for the native dual stopping tolerance 1e-9. Check each local permutation is a bijection of the eligible candidate indices, each assigned original cost is finite, and every projection, trained update and model tensor required by the claimed stage is finite. A finite loss alone cannot validate a projection. Deadline, OOM, exception, missing phase, absent or malformed diagnostic, and numerical failures remain separate outcomes. No production training or benchmark scoring was performed for this retrospective audit.
# Local numerical replays

From the extracted release, run `OMP_NUM_THREADS=1 python audit/challenge_terminal.py`. This uses the bundled, hash-checked copy of the archived Paper 2 Sinkhorn solver and the staged training-law and audit modules. A constructed full 256-candidate W50 projection produced 1,104,384 selected zeros among 3,276,800 categorical terms. Raw exact-step raised the original exception. Smoothing assigned each unreachable label probability 1/3000. The independent summed-cost reference agreed within 1.20e-12 nats and the maximum relative marginal error was 3.91e-14. See `forced_zero_cpu.json` for hashes.

The Paper 1 CPU command `python paper1/validate_ctmc.py --workspace /path/to/prepared/paper1` was independently run against the sealed original source. On heads of cardinality 1, 4, 670, 695 and 716, three trials including initial and final times produced a maximum loss difference of 7.46e-9 and maximum logit-gradient difference of 4.06e-8. Bridge samples and final RNG states matched bit for bit. Batch 1,024 completed the categorical-operator stress test with zero high-cardinality dense-kernel calls and finite gradients. Peak CUDA usage still requires the separate T4 pilot.
