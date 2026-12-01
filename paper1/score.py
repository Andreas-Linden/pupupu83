"""Evaluate a committed decoded draw01 using the pinned Paper 1 metrics."""
import argparse
import fcntl
import importlib.metadata
import math
from pathlib import Path
import sys
import time

from historical_observation import ARMS, atomic_json, logical_sha
from launch import adapter_identity
from prepare import PLAN, read, sha, validate

FAMILIES = ("legacy_density", "quality_report", "c2st", "mi_l1", "mi_all", "wnmis_bins",
            "alpha", "alpha_legacy", "mle", "quantile_dcr")


def json_values(value):
    from numbers import Real

    if isinstance(value, dict):
        return {str(k): json_values(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_values(v) for v in value]
    if hasattr(value, "tolist"):
        return json_values(value.tolist())
    if isinstance(value, Real) and not isinstance(value, bool):
        return float(value) if math.isfinite(float(value)) else None
    return value


def admit(args):
    import numpy as np
    import pandas as pd

    request_path = args.run / "REQUEST.json"
    request = read(request_path)
    dataset, seed, law = request["dataset"], request["seed"], request["recoupling_law"]
    if (request["fixture_only"] or dataset not in PLAN["architectures"] or seed not in PLAN["seeds"]
            or law not in PLAN["recoupling_arms"]
            or args.run.name != law
            or request["historical_source_sha256"] != PLAN["historical_candidate_sha256"]
            or request["architecture"] != PLAN["architectures"][dataset]
            or request["adapter_sha256"] != adapter_identity()):
        raise ValueError("This scoring entry point requires a production fit from the release")
    shape = PLAN["architectures"][dataset]
    config = {**PLAN["shared_solver_config"], "width": shape["d_model"], "depth": shape["depth"], "seed": seed}
    if (request["config"] != config or request["paper_options"] != PLAN["paper_options"]
            or request["trainable_parameters_per_direction"] != PLAN["parameters_per_direction"][dataset]):
        raise ValueError("Fit budget, training configuration or network differs from the release")
    folder = args.run / "cycles" / f"cycle_{args.cycle:02d}"
    marker = folder / "BANKS.json"
    receipt = read(marker)
    final = args.cycle == PLAN["shared_solver_config"]["cycles"]
    if final:
        complete = read(args.run / "COMPLETE.json")
        if (complete["fixture_only"] or complete["last_cycle"] != args.cycle
                or complete["recoupling_law"] != law
                or complete["request_sha256"] != sha(request_path)
                or complete["decoded_banks"][str(args.cycle)] != sha(marker)):
            raise ValueError("Terminal bank is not in the fit completion receipt")
    expected = {"dataset": dataset, "seed": seed, "cycle": args.cycle, "draw": 1, "recoupling_law": law,
                "domain": "decoded_physical_observations", "decoder": request["decoder"],
                "request_sha256": sha(request_path), "training_identity": request["training_identity"],
                "input_files": request["input_files"], "final_table_eligible": final,
                "scope": "terminal" if final else "convergence_only"}
    if any(receipt[k] != value for k, value in expected.items()):
        raise ValueError("Decoded bank receipt uses a different fit identity")
    commit_path = folder / "CHECKPOINT_COMMIT.json"
    commit = read(commit_path)
    if (sha(commit_path) != receipt["checkpoint_commit_sha256"] or commit["cycle"] != args.cycle
            or commit["input_sha256"] != request["training_identity"]
            or commit["weights"] != receipt["checkpoint_sha256"]):
        raise ValueError("Decoded receipt has no matching checkpoint commit")
    checkpoint = (args.run / receipt["checkpoint_directory"]).resolve()
    weights = receipt["checkpoint_sha256"]
    if ((not checkpoint.is_relative_to(args.run / "segments") or checkpoint.name != "checkpoints")
            or set(weights) != {f"{direction}_{args.cycle}.pt" for direction in ("forward", "backward")}
            or any(sha(checkpoint / name) != expected_sha for name, expected_sha in weights.items())):
        raise ValueError("Decoded receipt has no matching checkpoint")
    decoder_path = args.run / "DECODER_STATE.json"
    decoder_source = args.workspace / "vendor/static_candidate/disb_tabpc/codec.py"
    decoder = receipt["decoder"]
    if (decoder["program_sha256"] != sha(decoder_source)
            or decoder["fitted_state_sha256"] != sha(decoder_path)
            or not decoder["known_inverse_check"]["max_abs_error_float64_codec"] < 1e-5):
        raise ValueError("Decoded receipt has no admitted fitted decoder")
    state = read(decoder_path)
    descriptor = read(args.workspace / "INPUTS.json")[dataset]
    inputs = args.workspace / "inputs" / dataset
    bank = folder / f"{args.readout}.parquet"
    bank_id = receipt["banks"][args.readout]
    train = pd.read_csv(inputs / "train.csv")
    synthetic = pd.read_parquet(bank)
    if (descriptor["files"] != receipt["input_files"]
            or train.shape != synthetic.shape
            or len(train) != descriptor["train_rows"] or len(train) != bank_id["rows"]
            or sha(bank) != bank_id["sha256"]
            or logical_sha(synthetic) != bank_id["logical_sha256"]
            or logical_sha(train) != receipt["training_reference_sha256"]
            or list(train) != state["columns"] or list(synthetic) != state["columns"]
            or not train.dtypes.equals(synthetic.dtypes) or list(train.dtypes.astype(str)) != state["dtypes"]):
        raise ValueError("Decoded bank fails the physical field, row or canonical TRAIN identity gate")
    if (not np.isfinite(synthetic[state["numeric"]].to_numpy(dtype=float)).all()
            or any(not synthetic[col].isin(levels).all()
                   for col, levels in zip(state["categorical"], state["levels"], strict=True))
            or any(row["integer"] and not synthetic[col].eq(np.rint(synthetic[col])).all()
                   for col, row in zip(state["numeric"], state["numeric_states"], strict=True))):
        raise ValueError("Synthetic fields leave the admitted physical support")
    split = "val" if descriptor["validation_rows"] and not final else "test"
    heldout = pd.read_csv(inputs / f"{split}.csv")
    heldout_rows = descriptor["validation_rows" if split == "val" else "test_rows"]
    if len(heldout) != heldout_rows or list(heldout) != state["columns"]:
        raise ValueError("Wrong held-out row count or ordered schema")
    unsupported = ~heldout[state["categorical"]].isin(dict(zip(state["categorical"], state["levels"], strict=True)))
    proof = {"bank_receipt_sha256": sha(marker), "bank_sha256": sha(bank),
             "decoded_input_logical_sha256": logical_sha(synthetic), "train_input_logical_sha256": logical_sha(train),
             "heldout_input_logical_sha256": logical_sha(heldout), "heldout_split": split,
             "heldout_rows": len(heldout), "unsupported_heldout_category_rows": int(unsupported.any(axis=1).sum()),
             "readout": args.readout, "checkpoint_commit_sha256": sha(commit_path),
             "workspace_manifest_sha256": PLAN["prepared_source_manifest_sha256"], **expected}
    cache = args.workspace / "inputs" / "one_class" / descriptor["frozen_oc_file"]
    if sha(cache) != descriptor["frozen_oc_sha256"]:
        raise ValueError("Wrong frozen one-class checkpoint")
    return folder, proof, train, synthetic, heldout, read(inputs / "info.json"), {
        "oc_cache": str(cache), "oc_sha256": descriptor["frozen_oc_sha256"]}


def evaluator(workspace):
    root = workspace / "vendor" / "paper1_evaluator"
    author = workspace / "vendor" / "tabpc_author"
    lock = read(root / "ENVIRONMENT_LOCK.json")["scoring"]["packages"]
    names = ("numpy", "pandas", "scikit-learn", "torch", "scipy", "sdmetrics", "sdv", "xgboost", "pyarrow")
    versions = {name: importlib.metadata.version(name) for name in names}
    if any(versions[key].split("+")[0] != lock[key].split("+")[0] for key in names):
        raise ValueError("Use the pinned Paper 1 metric environment in requirements.txt")
    sys.path[:0] = [str(root), str(author), str(author / "cirkit")]
    importlib.import_module("setuptools")  # GPUtil imports distutils on Python 3.13.
    import evaluators
    import metrics

    metrics.TABPC = author
    if Path(metrics.official.__file__).resolve() != author / "src/metrics/metrics.py":
        raise RuntimeError("The pinned TabPC evaluator did not resolve")
    return evaluators.run_metric, {"entry_point_sha256": sha(root / "evaluators.py"),
                                   "wrapper_sha256": sha(root / "metrics.py"),
                                   "author_sha256": sha(author / "src/metrics/metrics.py"),
                                   "scoring_gateway_sha256": sha(Path(__file__)),
                                   "environment": versions, "evaluator_seed": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cycle", type=int, required=True, choices=range(1, 11))
    parser.add_argument("--readout", choices=ARMS, required=True)
    parser.add_argument("--metric", choices=FAMILIES, action="append")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    args.workspace, args.run = args.workspace.resolve(), args.run.resolve()
    validate(args.workspace)
    folder, proof, train, synthetic, heldout, info, descriptor = admit(args)
    run_metric, method = evaluator(args.workspace)
    destination = folder / "scores" / args.readout
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        proof_path = destination / "DECODED_PROOF.json"
        if proof_path.exists() and read(proof_path) != proof:
            raise ValueError("Existing scoring proof uses different decoded inputs")
        if not proof_path.exists():
            atomic_json(proof_path, proof)
        for family in dict.fromkeys(args.metric or FAMILIES):
            receipt = destination / f"{family}.json"
            protocol = ({"fit": "synthetic", "compare": proof["heldout_split"]} if family == "mle" else
                        {"compare": "TRAIN", "calibrate": proof["heldout_split"]} if family == "quantile_dcr" else
                        {"compare": "TRAIN"})
            identity = {**method, "model_input_proof_sha256": sha(proof_path), "metric_family": family,
                        "readout": args.readout, "scope": proof["scope"], "protocol": protocol}
            if receipt.exists():
                old = read(receipt)
                if old["identity"] != identity:
                    raise ValueError("Existing score uses another evaluator or decoded input")
                if old["status"] != "failed" or not args.retry_failed:
                    continue
                atomic_json(receipt.with_name(f"{family}.failed-{sha(receipt)[:16]}.json"), old)
            start = time.perf_counter()
            try:
                result = {"status": "computed", "values": json_values(
                    run_metric(family, train, synthetic, heldout, info, descriptor))}
            except Exception as error:
                result = {"status": "failed", "reason": f"{type(error).__name__}: {error}"}
            atomic_json(receipt, {**result, "identity": identity, "elapsed_seconds": time.perf_counter() - start})
            print(proof["dataset"], proof["seed"], args.cycle, args.readout, family, result["status"], flush=True)


if __name__ == "__main__":
    main()
