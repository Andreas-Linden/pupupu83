"""Run the Kaggle seed-0 Diabetes StaticFT DISB smoothed recovery."""
import argparse
from contextlib import nullcontext
import health_probe
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from prepare import HERE, PLAN, read, sha, validate

from historical_observation import ARMS, atomic_json, checked_frame, logical_sha, metrics, preserve_training_rng


def jobs():
    return [(dataset, seed) for dataset in PLAN["architectures"] for seed in PLAN["seeds"]]


def fit_settings(dataset, seed, device="cuda"):
    shape = PLAN["architectures"][dataset]
    return {**PLAN["shared_solver_config"], "width": shape["d_model"], "depth": shape["depth"],
            "seed": seed, "device": device}


def init_source(workspace):
    validate(workspace)
    vendor = workspace / "vendor"
    static = vendor / "static_candidate"
    base = vendor / "static_base"
    sys.path[:0] = [str(static), str(base / "model")]
    import run as source
    from nier_ipmf import verify_sources

    if Path(source.__file__).resolve() != static / "run.py":
        raise RuntimeError("The archived static candidate did not resolve")
    verify_sources()
    source_id, _ = source.source_identity(base)
    if source_id != PLAN["historical_candidate_sha256"]:
        raise ValueError("The static candidate differs from the original Kaggle News recipe")
    if read(workspace / "INPUTS.json")["news"]["files"] != PLAN["historical_news_inputs"]:
        raise ValueError("The archived News input identity differs")
    return source


def training_inputs(workspace, dataset):
    import pandas as pd
    from disb_tabpc.codec import Codec

    descriptor = read(workspace / "INPUTS.json")[dataset]
    inputs = workspace / "inputs" / dataset
    frame = pd.read_csv(inputs / "train.csv")
    info = read(inputs / "info.json")
    target = "num_col_idx" if info["task_type"] == "regression" else "cat_col_idx"
    info[target] = [*info[target], *info["target_col_idx"]]
    if len(frame) != descriptor["train_rows"]:
        raise ValueError("Canonical TRAIN row count changed")
    return descriptor, frame, Codec(frame, info)


def codec_state(codec):
    return {"columns": codec.columns, "dtypes": list(codec.dtypes.astype(str)),
            "numeric": codec.numerical, "categorical": codec.categorical,
            "levels": [level.tolist() for level in codec.levels], "cardinalities": codec.cards,
            "numeric_states": [
                {"spikes": state.spikes.tolist(), "integer": state.integer,
                 "minimum": state.minimum, "maximum": state.maximum,
                 "quantiles": None if state.quantile is None else state.quantile.quantiles_.tolist(),
                 "references": None if state.quantile is None else state.quantile.references_.tolist()}
                for state in codec.numeric]}


def accelerator():
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Assign exactly one visible Kaggle T4 to this worker")
    name = torch.cuda.get_device_name()
    if "T4" not in name.upper() or torch.cuda.get_device_capability() != (7, 5):
        raise RuntimeError("Kaggle Tesla T4 required for the matched fit")
    return name


def snapshot_callback(source, out, codec, train, config, request, training_identity):
    train_sha = logical_sha(train)

    def evaluate(cycle_record):
        import pandas as pd

        cycle = cycle_record["cycle"]
        paths = {direction: Path(cycle_record[f"{direction}_checkpoint"]) for direction in ("forward", "backward")}
        commit_path = paths["forward"].parent / "latest.json"
        commit = read(commit_path)
        weights = {path.name: sha(path) for path in paths.values()}
        if (commit["cycle"] != cycle or commit["weights"] != weights
                or commit["input_sha256"] != training_identity):
            raise ValueError("Cycle has no matching checkpoint receipt")
        parent = out / "cycles"
        parent.mkdir(exist_ok=True)
        final = parent / f"cycle_{cycle:02d}"
        identity = {
            "dataset": request["dataset"], "seed": request["seed"], "cycle": cycle, "draw": 1,
            "domain": "decoded_physical_observations", "decoder": request["decoder"],
            "recoupling_law": request["recoupling_law"], "smoothing_epsilon": request["smoothing_epsilon"],
            "request_sha256": sha(out / "REQUEST.json"), "training_identity": training_identity,
            "training_reference_sha256": train_sha, "input_files": request["input_files"],
            "checkpoint_sha256": weights, "checkpoint_commit_sha256": sha(commit_path),
            "checkpoint_directory": str(paths["forward"].parent.relative_to(out)),
            "scope": "terminal" if cycle == config.cycles and not request["fixture_only"] else "convergence_only",
            "final_table_eligible": cycle == config.cycles and not request["fixture_only"],
        }
        if not final.exists():
            with TemporaryDirectory(prefix=".draw-", dir=parent) as tmp:
                stage = Path(tmp) / "ready"
                stage.mkdir()
                (stage / "CHECKPOINT_COMMIT.json").write_bytes(commit_path.read_bytes())
                with preserve_training_rng(config.device):
                    values, categorical = source.paired(
                        paths["forward"], len(train), config.seed + config.generation_seed_offset, config.device)
                banks = {}
                for arm in ARMS:
                    frame = codec.decode(values[arm], categorical)
                    checked_frame(train, frame, codec)
                    path = stage / f"{arm}.parquet"
                    frame.to_parquet(path, index=False)
                    banks[arm] = {"sha256": sha(path), "logical_sha256": logical_sha(frame), "rows": len(frame)}
                atomic_json(stage / "BANKS.json", {**identity, "banks": banks})
                stage.rename(final)
        marker = final / "BANKS.json"
        receipt = read(marker)
        if (any(receipt[key] != value for key, value in identity.items())
                or sha(final / "CHECKPOINT_COMMIT.json") != identity["checkpoint_commit_sha256"]):
            raise ValueError("Existing decoded draw uses another identity")
        for arm in ARMS:
            file = final / f"{arm}.parquet"
            frame = pd.read_parquet(file)
            checked_frame(train, frame, codec)
            if (sha(file) != receipt["banks"][arm]["sha256"]
                    or logical_sha(frame) != receipt["banks"][arm]["logical_sha256"]):
                raise ValueError("Decoded bank changed before marginal diagnosis")
            card = final / f"{arm}.marginals.json"
            metric_identity = {"bank_receipt_sha256": sha(marker), "bank_sha256": sha(file),
                               "scorer_sha256": sha(HERE / "historical_observation.py"),
                               "reference_logical_sha256": train_sha, "readout": arm}
            if card.exists():
                if read(card)["identity"] != metric_identity:
                    raise ValueError("Existing marginal diagnostics use another identity")
            else:
                atomic_json(card, {"identity": metric_identity, "metrics": metrics(train, frame, codec)})
            print(f"{config.seed=} {request['dataset']} cycle {cycle}/{config.cycles} {arm} decoded", flush=True)

    return evaluate


def run_job(args):
    import platform
    import numpy as np
    import pandas as pd
    import sklearn
    import torch

    source = init_source(args.workspace)
    from architecture import network_factory
    from smooth_step import EPSILON, MODE
    if PLAN["recoupling_law"] != MODE or EPSILON != PLAN["smoothing_epsilon"]:
        raise ValueError("Smoothed law/configuration mismatch")
    from disb_tabpc import trainer
    from nier_ipmf import MarginalBatch, SolverConfig, full_grid
    from nier_ipmf.checkpoints import CycleStorage
    from nier_ipmf.paper1 import input_identity

    dataset, seed = jobs()[args.index]
    shape = PLAN["architectures"][dataset]
    device = "cpu" if args.cpu_check or args.preflight else "cuda"
    runtime = {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
               "torch": torch.__version__, "cuda": torch.version.cuda, "python": platform.python_version(),
               "machine": platform.machine(), "gpu": accelerator() if device == "cuda" else None}
    if device == "cuda" and any(runtime[k] != expected for k, expected in PLAN["historical_training_library_versions"].items()):
        raise RuntimeError("Use the historical TRAIN codec and NumPy versions in requirements_train.txt")
    source.init_runtime(seed, 2, device)
    descriptor, real, codec = training_inputs(args.workspace, dataset)
    cont, cat = codec.transform(real)
    for head, cardinality in enumerate(codec.cards):
        counts = np.bincount(cat[:, head], minlength=cardinality)
        if counts.size != cardinality or np.any(counts == 0):
            raise ValueError(f'Head {head} includes states outside its fitted TRAIN support')
    probe = source.probe(real, real, codec, cont, cat)
    for name in ("test_rows", "retained_imputation_rows", "active_test_values_outside_train_transform"):
        del probe[name]
    reconstructed = codec.decode(cont[:128], cat[:128])
    if any(state.integer and not np.array_equal(reconstructed[col], real[col].iloc[:128])
           for col, state in zip(codec.numerical, codec.numeric, strict=True)):
        raise ValueError("Known TRAIN inverse check failed to recover the integer grid")
    factory = network_factory(shape)
    with torch.random.fork_rng(devices=[]):
        count = sum(p.numel() for p in factory(cont.shape[1], codec.cards).live.parameters())
    if dataset == "news" and count != 1486061:
        raise ValueError("News network differs from the archived parameter count")
    locked = PLAN.get("parameters_per_direction")
    if locked is not None and locked[dataset] != count:
        raise ValueError("Fitted schema or architecture differs from the release")
    if args.preflight:
        print(json.dumps({"dataset": dataset, "training_parameters_per_direction": count, "probe": probe,
                          "native_categories": len(codec.categorical), "atom_gates": len(codec.cards) - len(codec.categorical),
                          "runtime": runtime}, indent=2))
        return
    if args.cpu_check:
        real, cont, cat = real.iloc[:32].copy(), cont[:32], cat[:32]
    config_fields = fit_settings(dataset, seed, device)
    if args.cpu_check:
        config_fields.update(cycles=1, steps_per_direction=2, batch_size=4, projection_block_size=16)
    config = SolverConfig(**config_fields)
    paper = PLAN["paper_options"]
    mode = "cpu_fixture" if args.cpu_check else "training"
    if args.probe:
        mode = "cpu_probe_fixture" if args.cpu_check else "probe"
    out = args.work / mode / dataset / f"seed{seed}" / MODE
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_training(source, trainer, full_grid, CycleStorage, MarginalBatch, input_identity,
                     out, dataset, codec, probe, real, cont, cat, config, paper, shape, count, runtime,
                     descriptor, factory, args)


def run_training(source, trainer, engine, cycle_storage, marginal_batch, input_identity, out, dataset,
                 codec, probe, real, cont, cat, config, paper, shape, count, runtime, descriptor, factory, args):
    from dataclasses import asdict, replace
    import smooth_step
    from ctmc_rows import memory_ops
    from nier_ipmf import recoupling
    import inspect
    import torch

    paths = {name: out / name for name in ("REQUEST.json", "DECODER_STATE.json", "COMPLETE.json")}
    if paths["COMPLETE.json"].exists():
        raise ValueError("The fit is already complete")
    if paths["REQUEST.json"].exists() and not args.resume:
        raise ValueError("Existing run found. Use --resume on the same fit")
    if args.resume and not paths["REQUEST.json"].exists():
        raise ValueError("No matching run to resume")
    state = codec_state(codec)
    state_path = paths["DECODER_STATE.json"]
    if state_path.exists() and read(state_path) != state:
        raise ValueError("The fitted TRAIN decoder state changed")
    if not state_path.exists():
        atomic_json(state_path, state)
    decoder = {"program_sha256": sha(Path(inspect.getfile(type(codec)))),
               "fitted_state_sha256": sha(state_path), "known_inverse_check": probe}
    batch = marginal_batch(cont.astype("float32"), cat)
    identity_files = ("launch.py", "architecture.py", "PLAN.json", "historical_observation.py", "smooth_step.py", "ctmc_rows.py", "health_probe.py")
    identity = {name: sha(HERE / name) for name in identity_files}
    request = {"dataset": dataset, "seed": config.seed, "config": asdict(config), "paper_options": paper,
               "architecture": shape, "trainable_parameters_per_direction": count, "runtime": runtime,
               "threads": 2, "input_files": descriptor["files"], "decoder": decoder,
               "historical_source_sha256": PLAN["historical_candidate_sha256"], "adapter_sha256": identity,
               "fixture_only": args.cpu_check, "test_used_for_training_or_selection": False}
    request.update({k: PLAN[k] for k in ("recoupling_law", "smoothing_epsilon", "smoothing_support", "law_source_pdf_sha256")})
    storage = cycle_storage(input_identity([batch], codec.cards), "latest", True).bind(
        recipe=request, source=PLAN["historical_candidate_sha256"])
    request["training_identity"] = storage.input_sha256
    request_path = paths["REQUEST.json"]
    if request_path.exists() and read(request_path) != request:
        raise ValueError("Run identity changed before resume")
    if not request_path.exists():
        atomic_json(request_path, request)
    callback = snapshot_callback(source, out, codec, real, config, request, storage.input_sha256)
    segments = out / "segments"
    segments.mkdir(exist_ok=True)
    prior_segments = sorted(segments.glob("segment_*"))
    committed = [item / "checkpoints" for item in prior_segments if (item / "checkpoints" / "latest.json").is_file()]
    resumed = committed[-1] if args.resume and committed else None
    fit_config = config
    if resumed is not None:
        record = storage.check(resumed)
        saved = record["cycle"]
        if not 1 <= saved <= config.cycles:
            raise ValueError("Invalid completed cycle in the continuation receipt")
        latest = {**{f"{direction}_checkpoint": str(resumed / f"{direction}_{saved}.pt")
                    for direction in ("forward", "backward")}, "cycle": saved}
        fit_config = replace(config, cycles=config.cycles - saved)
    monitor = health_probe.track(trainer,engine.canonical,out,config,len(real)) if args.probe else nullcontext()
    with patch.object(trainer, "WithEMA", factory), trainer.backend(out), memory_ops(recoupling, engine.canonical), smooth_step.news(engine.canonical, recoupling), patch.object(
            engine, "sample_directional_checkpoint", return_value=None), monitor:
        if resumed is not None:
            storage.restore(resumed)
            callback(latest)
        if fit_config.cycles:
            segment = segments / f"segment_{len(prior_segments) + 1:04d}"
            engine.train_family_solver(
                "nier_ipmf", [batch], codec.cards, fit_config, segment, paper_options=paper,
                checkpoint_storage=storage, resume_state_dir=resumed, cycle_callback=callback)
            checkpoint_dir = segment / "checkpoints"
        else:
            checkpoint_dir = resumed
    latest = storage.check(checkpoint_dir)
    if latest["cycle"] != config.cycles:
        raise ValueError("Training did not commit the configured final cycle")
    actual_updates = {}
    for direction in ("forward", "backward"):
        path = checkpoint_dir / f"{direction}_{config.cycles}.pt"
        if sha(path) != latest["weights"][path.name]:
            raise ValueError(f"{direction} terminal weights differ from their commit")
        weights = torch.load(path, map_location="cpu", weights_only=True)["weights"]
        actual_updates[direction] = int(weights["updates"])
        if actual_updates[direction] != config.cycles * config.steps_per_direction:
            raise ValueError(f"{direction} optimizer update count differs from the planned budget")
    proofs = {str(cycle): sha(out / "cycles" / f"cycle_{cycle:02d}" / "BANKS.json")
              for cycle in range(1, config.cycles + 1)}
    atomic_json(paths["COMPLETE.json"], {"request_sha256": sha(request_path), "last_cycle": config.cycles,
                                       "recoupling_law": smooth_step.MODE, "smoothing_epsilon": smooth_step.EPSILON,
                                       "fixture_only": args.cpu_check, "decoded_banks": proofs,
                                       "actual_updates_by_direction": actual_updates,
                                       "optimizer_updates": sum(actual_updates.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list")
    run = sub.add_parser("run")
    run.add_argument("--index", type=int, required=True, choices=range(len(jobs())))
    run.add_argument("--workspace", type=Path, required=True)
    run.add_argument("--work", type=Path, required=True)
    control = run.add_mutually_exclusive_group()
    for flag in ("preflight", "cpu-check", "dry-run"):
        control.add_argument(f"--{flag}", action="store_true")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--probe", action="store_true", help="Stop after the first native full fit and projection")
    args = parser.parse_args()
    if args.action == "list":
        out = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
        out.writerow(("index", "dataset", "model", "seed", "main_updates"))
        for index, (dataset, seed) in enumerate(jobs()):
            out.writerow((index, dataset, "static_ft", seed, 50000))
        return
    if args.probe and (args.resume or args.preflight or args.dry_run):
        parser.error("--probe requires a fresh run")
    if args.resume and (args.preflight or args.dry_run):
        parser.error("--resume applies to an existing fit")
    args.workspace, args.work = args.workspace.resolve(), args.work.resolve()
    if args.work.is_relative_to(args.workspace):
        parser.error("Use an output root outside the sealed workspace")
    dataset, seed = jobs()[args.index]
    if args.dry_run:
        print(json.dumps({"dataset": dataset, "seed": seed,
                          "config": fit_settings(dataset, seed), "architecture": PLAN["architectures"][dataset],
                          "output": str(args.work / "training" / dataset / f"seed{seed}" / PLAN["recoupling_law"])}, indent=2))
        return
    if os.environ.get("PYTHONHASHSEED") != str(seed) or os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        env = {**os.environ, "PYTHONHASHSEED": str(seed), "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
        raise SystemExit(subprocess.run([sys.executable, "-B", str(Path(__file__)), *sys.argv[1:]], env=env).returncode)
    try:
        run_job(args)
    except health_probe.ProbeFinished:
        print("First native full fit and projection complete; see PROBE.json",flush=True)


if __name__ == "__main__":
    main()
