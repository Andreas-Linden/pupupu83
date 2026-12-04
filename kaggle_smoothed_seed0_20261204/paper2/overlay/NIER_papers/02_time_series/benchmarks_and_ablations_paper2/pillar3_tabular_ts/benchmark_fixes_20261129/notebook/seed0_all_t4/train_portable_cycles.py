"""Train the portable seed-0 recipes in FP32 and score each committed primary cycle."""

import argparse
from contextlib import contextmanager, nullcontext
from copy import copy, deepcopy
import fcntl
import json
from pathlib import Path
import random
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import torch
import yaml


DATASETS = ("airbnb", "bike_w7", "energy_w24", "etth1_w24", "metro_w24")
MODELS = ("window_axial", "seq_ft")
from decoder_evidence import fitted_snapshot


READOUTS = ("noise_on", "continuous_mean_categorical_sample")


def read(path):
    return json.loads(path.read_text())


def configuration(root, dataset, model):
    family = yaml.safe_load((root / "models" / f"{model}.yaml").read_text())
    if dataset == "bike_w7":
        compact = yaml.safe_load((root / "models" / "compact_bike.yaml").read_text())
        family.update({key: value for key, value in compact.items() if key not in MODELS})
        family.update(compact[model])
    override = root / "models" / f"{dataset}.yaml"
    if override.is_file():
        family.update(yaml.safe_load(override.read_text()).get(model, {}))
    return family


def atomic_copy(source, destination):
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    temporary.replace(destination)


@contextmanager
def sandbox_rng(device):
    python = random.getstate()
    numpy = np.random.get_state()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python)
        np.random.set_state(numpy)


def primary_commit(phase, model):
    return phase["direction"] == ("backward" if model == "window_axial" else "forward")


def finite_snapshot(record):
    for group in (record["weights"], record["ema"]):
        for direction, tensors in group.items():
            for name, tensor in tensors.items():
                if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                    raise FloatingPointError(f"Nonfinite FP32 checkpoint tensor {direction}.{name}")
    if record["optimizer"] is not None:
        for state in record["optimizer"][0]["state"].values():
            for name, tensor in state.items():
                if torch.is_tensor(tensor) and tensor.is_floating_point() and not torch.isfinite(tensor).all():
                    raise FloatingPointError(f"Nonfinite FP32 Adam state {name}")


def inference_copy(trainer, saved):
    """Use isolated EMA copies without changing training parameters or module flags."""
    model = copy(trainer)
    keys = ("forward", "day0_forward") if trainer.family == "seq_ft" else ("forward",)
    model.nets = {key: deepcopy(trainer.nets[key]) for key in keys}
    with torch.no_grad():
        for key, network in model.nets.items():
            network.load_state_dict(saved["weights"][key])
            for name, parameter in network.named_parameters():
                parameter.copy_(saved["ema"][key][name])
            network.eval()
    return model


def cycle_bank(training, bank, receipt, fields, generate):
    pending = receipt.with_suffix(".pending.json")
    temporary = bank.with_suffix(".tmp.npz")
    if receipt.exists():
        proof = read(receipt)
    elif pending.exists():
        proof = read(pending)
    else:
        if bank.exists():
            raise ValueError(f"Existing draw has no checkpoint binding: {bank}")
        draws = generate()
        if not np.isfinite(draws["x"][draws["mask"]]).all():
            raise FloatingPointError(f"Nonfinite EMA inference: {bank}")
        np.savez_compressed(temporary, **draws)
        proof = dict(**fields, bank_sha256=training.digest(temporary))
        training.atomic_json(pending, proof)
    source = bank if bank.exists() else temporary
    if (any(proof.get(key) != value for key, value in fields.items())
            or proof.get("bank_sha256") != training.digest(source)):
        raise ValueError(f"Existing draw disagrees with its checkpoint: {bank}")
    if not receipt.exists():
        if source == temporary:
            temporary.replace(bank)
        pending.replace(receipt)
    return proof


def score_committed_cycle(training, bundle, trainer, saved, checkpoint, *, output, count,
                          dataset, model, seed, fixture, terminal, scorer, decoder):
    from disb_temporal.eval.oracle import raw_cohort

    if not primary_commit(saved["progress"][-1], model):
        raise ValueError("Only committed primary cycles are eligible for scoring")
    cycle = saved["progress"][-1]["cycle"]
    checkpoint_sha256 = training.digest(checkpoint)
    input_identity = saved["input_identity"]
    data_identity = training.provenance_sha256(bundle)
    real, test_ids = raw_cohort(bundle, "test", limit=count)
    test_indexes = [int(key.split(":", 1)[1]) for key, _ in real]
    window_ids = {int(i) for i in bundle.test.row_ids[test_indexes][bundle.test.mask[test_indexes]]}
    if len(real) != count or len(set(test_indexes)) != count or test_ids != window_ids:
        raise ValueError("TEST comparator disagrees with frozen row identities")
    fields = list(bundle.contract.raw_fields)
    train = bundle.frames["train"].loc[:, fields]
    if test_ids.intersection(bundle.frames["train"]["__row_id"]):
        raise ValueError("Frozen TEST comparator overlaps generator TRAIN")

    # Explicit generation count and this limited view keep all TEST values out of inference.
    generation_inputs = SimpleNamespace(train=bundle.train, window=bundle.window)
    frozen = None
    print(f"DISB cycle {cycle} committed; starting paired draw01 and evaluation", flush=True)
    for readout in READOUTS:
        destination = output / "cycles" / f"cycle_{cycle:02d}" / readout
        destination.mkdir(parents=True, exist_ok=True)
        bank = destination / "draw01.npz"
        receipt = destination / "DRAW01.json"
        fields_to_bind = dict(checkpoint_sha256=checkpoint_sha256, readout=readout, seed=seed,
                              dataset=dataset, model=model, cycle=cycle, draw=1, weights="EMA", protocol="A",
                              count=count, generated_fibers="empirical_TRAIN", input_identity=input_identity,
                              data_provenance_sha256=data_identity, fixture_only=fixture,
                              recoupling=trainer.config["cycle_protocol"]["recoupling"], decoder=decoder)
        def draw():
            nonlocal frozen
            if frozen is None:
                frozen = inference_copy(trainer, saved)
            return training.generate(generation_inputs, frozen, readout=readout, count=count)

        proof = cycle_bank(training, bank, receipt, fields_to_bind, draw)

        with np.load(bank, allow_pickle=False) as arrays:
            x, c, mask, fibers = (arrays[key] for key in ("x", "c", "mask", "fibers"))
        if (len(x) != count or not mask[:, 0].all() or np.any(mask[:, 1:] & ~mask[:, :-1])
                or not np.isfinite(x[mask]).all()):
            raise ValueError(f"Invalid stored inference bank for cycle {cycle} {readout}")
        synthetic = [(f"generated:{index}", bundle.contract.decode(x[index, valid], c[index, valid],
                     fibers=fibers[index, valid]).loc[:, fields]) for index, valid in enumerate(mask)]
        if fixture:
            training.atomic_json(destination / "SCORES.json", dict(status="fixture_only", cycle=cycle,
                                 readout=readout, real_paths=len(real), generated_paths=len(synthetic),
                                 checkpoint_sha256=checkpoint_sha256, bank_sha256=proof["bank_sha256"]))
        else:
            scorer(dataset=dataset, model=model, seed=seed, cycle=cycle, readout=readout, real=real,
                   synthetic=synthetic, train=train, destination=destination,
                   checkpoint_sha256=checkpoint_sha256, bank_sha256=proof["bank_sha256"],
                   decoder_evidence=decoder, terminal_cycle=terminal,
                   recoupling_law=trainer.config["cycle_protocol"]["recoupling"])

        print(f"DISB cycle {cycle} {readout} completed decoded scoring attempt", flush=True)
        if terminal:
            final = output / "evaluation" / readout
            final.mkdir(parents=True, exist_ok=True)
            if (final / "DRAW01.json").exists():
                if read(final / "DRAW01.json") != proof or training.digest(final / "draw01.npz") != proof["bank_sha256"]:
                    raise ValueError(f"Final draw is inconsistent with cycle {cycle} {readout}")
            else:
                atomic_copy(bank, final / "draw01.npz")
                training.atomic_json(final / "DRAW01.json", proof)


@contextmanager
def cycle_hooks(training, bundle, opt, count, scorer, decoder):
    base_trainer = training.Trainer
    save = training.atomic_checkpoint
    optimize = training.optimize_batch

    def fp32_step(optimizer, scaler, parameters, loss, dropout_device):
        if scaler.is_enabled() or dropout_device is not None:
            raise RuntimeError("The fresh seed-0 campaign requires native FP32 updates")
        return optimize(optimizer, scaler, parameters, loss, dropout_device)

    class CycleTrainer(base_trainer):
        def execute(self, output, identity, resume):
            rolling = output / "checkpoint.pt"

            def publish(path, payload):
                if path == rolling:
                    save(path, payload)
                    return
                # The core just saved this same snapshot as the rolling checkpoint.
                # Preserve identical bytes so terminal banks bind both checkpoint names.
                finite_snapshot(payload)
                atomic_copy(rolling, path)
                assess(path, payload)

            def assess(path, payload):
                with sandbox_rng(self.device):
                    score_committed_cycle(training, bundle, self, payload, path, output=output,
                                          count=count, dataset=opt.dataset, model=opt.model,
                                          seed=opt.seed, fixture=opt.fixture,
                                          terminal=payload["progress"][-1]["cycle"] == self.config["cycles"],
                                          scorer=scorer, decoder=decoder)

            if resume and rolling.exists():
                latest = torch.load(rolling, map_location="cpu", weights_only=True)
                if latest["input_identity"] != identity:
                    raise ValueError("Resume checkpoint input identity differs")
                for phase in latest["progress"]:
                    if not primary_commit(phase, opt.model):
                        continue
                    path = output / f"cycle_{phase['cycle']:02d}.pt"
                    if not path.exists():
                        if phase != latest["progress"][-1]:
                            raise ValueError(f"Earlier phase checkpoint is missing: {path}")
                        finite_snapshot(latest)
                        atomic_copy(rolling, path)
                    payload = torch.load(path, map_location="cpu", weights_only=True)
                    if payload["input_identity"] != identity or payload["progress"] != latest["progress"][:phase["phase"] + 1]:
                        raise ValueError(f"Cycle checkpoint disagrees with resume history: {path}")
                    assess(path, payload)

            training.atomic_checkpoint = publish
            try:
                return super().execute(output, identity, resume)
            finally:
                training.atomic_checkpoint = save

    training.Trainer = CycleTrainer
    training.optimize_batch = fp32_step
    try:
        yield
    finally:
        training.Trainer = base_trainer
        training.optimize_batch = optimize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disb-source", type=Path, required=True)
    parser.add_argument("--metro-source", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sources-json", type=Path, required=True)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--seed", type=int, choices=(0,), default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--recoupling", required=True, choices=("support_smoothed_exact_step",))
    parser.add_argument("--until", type=float)
    opt = parser.parse_args()
    if opt.dataset == "metro_w24" and opt.metro_source is None:
        parser.error("Metro requires the locked zero-inflated source")
    device = torch.device("cpu" if opt.fixture else opt.device)
    if not opt.fixture and device.type != "cuda":
        parser.error("Production requires a CUDA device")
    if opt.fixture:
        torch.set_num_threads(1)
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    sys.path.insert(0, str(opt.disb_source.resolve()))
    from disb_temporal.data.loaders import load_dataset
    from disb_temporal.engine import training
    from disb_temporal.engine.sampler import count_greedy
    import score_cycle

    sources = read(opt.sources_json)[opt.dataset]
    config_root = opt.disb_source / "configs"
    lag = 2
    lag_receipt = None
    locked = read(Path(__file__).with_name("CAMPAIGN_MATRIX.json"))
    row = next(item for item in locked["rows"] if (item["model"], item["dataset"]) == (opt.model, opt.dataset))
    transform_context = nullcontext()
    if opt.dataset == "metro_w24":
        sys.path.insert(0, str(opt.metro_source.resolve()))
        from zero_inflated import activate_training_loss, load_metro

        bundle, roundtrip = load_metro(opt.data_root, upstream=opt.disb_source, sources=sources)
        config = deepcopy(read(opt.metro_source / "ARCHIVED_RECIPE.json")["model_configs"][opt.model])
        transform_context = activate_training_loss(bundle.contract)
    else:
        bundle = load_dataset(opt.dataset, opt.data_root, config_root=config_root / "datasets", sources=sources)
        config = configuration(config_root, opt.dataset, opt.model)
    for field in ("width", "hidden", "layers", "heads", "dropout", "batch", "block"):
        locked_field = {"hidden":"ffn","block":"block_cap"}.get(field,field)
        if config[field] != row[locked_field]:
            raise ValueError(f"Archived recipe changed: {field}")
    if opt.model == "seq_ft":
        lag = row["proposed_lag"]
        lag_receipt = dict(selected_lag=lag, basis="sealed TRAIN-only 2% lag audit",
                           audit_sha256=locked["lag_audit_sha256"])
    config.update(cycles=row["cycles"], steps=row["updates_per_cycle_per_fitted_direction"])
    config["cuda_amp"] = False
    config["checkpoint_cycles"] = list(range(1, (1 if opt.fixture else config["cycles"]) + 1))
    config["cycle_protocol"] = dict(recoupling=opt.recoupling, precision="FP32", driver_sha256=training.digest(Path(__file__)),
                                    scorer_sha256=training.digest(Path(score_cycle.__file__)), draw=1)
    from disb_temporal.core.temporal_law import EPSILON
    config["cycle_protocol"].update(smoothing_epsilon=EPSILON,
        recoupling_stage="day0" if opt.model == "seq_ft" else "whole_window",
        main_recoupling_law="not_applicable" if opt.model == "seq_ft" else opt.recoupling)
    count = count_greedy(bundle.test.row_ids, bundle.test.mask)
    if opt.fixture:
        count = min(4, count)
    elif opt.dataset == "metro_w24" and count != 200:
        raise ValueError("Metro production must preserve all 200 locked TEST trajectories")
    opt.out.mkdir(parents=True, exist_ok=True)
    with (opt.out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if opt.dataset == "metro_w24":
            for name, payload in (("schema_zero_inflated.json", bundle.contract.manifest()),
                                  ("ROUNDTRIP.json", roundtrip)):
                destination = opt.out / name
                if destination.exists() and read(destination) != json.loads(json.dumps(payload, allow_nan=False)):
                    raise ValueError(f"Existing Metro receipt differs: {destination}")
                if not destination.exists():
                    training.atomic_json(destination, payload)
        decoder = fitted_snapshot(training, bundle, opt.out)
        config["cycle_protocol"]["decoder"] = decoder
        with transform_context, cycle_hooks(training, bundle, opt, count, score_cycle.score_cycle, decoder):
            try:
                training.train(bundle, opt.model, config, seed=opt.seed, output=opt.out,
                               device=device, resume=opt.resume, fixture=opt.fixture,
                               lag=lag, lag_receipt=lag_receipt, deadline=opt.until, count=count)
            except TimeoutError as error:
                print(error, file=sys.stderr)
                raise SystemExit(75) from error


if __name__ == "__main__":
    main()
