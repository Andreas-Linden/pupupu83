"""Evaluate a frozen DISB cycle/readout on the sealed matched physical cohort.

This runner computes the local two-fold LD-SR and window/entity MLD-TS adapters
and fast physical-domain diagnostics. It neither loads a generator nor samples.
"""
from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
DEFAULT_MATCHED = HERE.parents[2] / "matched_local_baselines"
READOUTS = ("continuous_mean_categorical_sample", "noise_on")
DATASETS = ("airbnb", "bike_w7", "energy_w24", "etth1_w24", "metro_w24", "rossmann_w61")
OWN_METRICS = ("LD-SR", "MLD-TS", "wNMIS_10bin", "RF_AUC", "RF_C2ST", "XGB_AUC", "XGB_C2ST")
EVALUATOR_SEED = 0
DIGEST = re.compile(r"[0-9a-f]{64}")
METRIC_VIEW = {
    "airbnb": "TabDiT explicit-duration-missing-state adaptation on complete variable-length entities",
    "rossmann_w61": "TabDiT-style child cohort on full physical fields with generated weekday and no absolute Date",
    "bike_w7": "Local TabDiT-style complete-window pseudo-entities with empirical TRAIN weekday fiber",
    "metro_w24": "Local TabDiT-style complete-window pseudo-entities with native zero-inflated raw measurements",
    "etth1_w24": "Local TabDiT-style complete-window pseudo-entities in original continuous units",
    "energy_w24": "Local TabDiT-style complete-window pseudo-entities in original continuous units",
}


def _sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _read(path):
    return json.loads(path.read_text())


def _write(path, value):
    scratch = path.with_suffix(".json.tmp")
    scratch.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    scratch.replace(path)


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _enter_matched():
    root = Path(os.environ.get("DISB_MATCHED_ROOT", DEFAULT_MATCHED)).resolve()
    if not (root / "common/cohort.py").is_file():
        raise ValueError(f"Sealed matched cohort package is unavailable: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def _partitions_payload(cohort, fields):
    """Normalize either ordered paths or their equivalent canonical long table."""
    import numpy as np
    import pandas as pd

    keys = ("path_id", "step")
    if isinstance(cohort, pd.DataFrame):
        if list(cohort) != [*keys, *fields] or cohort.empty:
            raise ValueError("Long physical paths require path_id, step, and exact ordered physical fields")
        parts = [(str(key), block) for key, block in cohort.groupby("path_id", sort=False, dropna=False)]
        if not all(np.array_equal(block["step"].to_numpy(), np.arange(len(block))) for _, block in parts):
            raise ValueError("Long physical paths must use consecutive step values from zero")
        cohort = [(key, block[list(fields)]) for key, block in parts]
    frames, path_labels = [], []
    for index, (key, frame) in enumerate(cohort):
        if list(frame) != list(fields) or frame.empty:
            raise ValueError("Scorer requires exact decoded physical observations before any preprocessing")
        label = str(key)
        if key is None or label in ("", "nan", "<NA>"):
            raise ValueError("Missing ordered path label")
        row = frame.reset_index(drop=True).copy()
        row.insert(0, "step", np.arange(len(row), dtype=np.int64))
        row.insert(0, "path_id", np.full(len(row), index, dtype=np.int64))
        frames.append(row)
        path_labels.append(label)
    if not frames or len(set(path_labels)) != len(path_labels):
        raise ValueError("Decoded path labels must be distinct within each source")
    return pd.concat(frames, ignore_index=True), path_labels


def _table_proof(table, names):
    lengths = table.groupby("path_id", sort=False).size()
    digest = hashlib.sha256()
    digest.update(json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode())
    digest.update(b"\0")
    digest.update(table.to_csv(index=False, float_format="%.17g", na_rep="<DECODED_NULL>").encode())
    return {
        "logical_sha256": digest.hexdigest(), "rows": len(table), "paths": len(names),
        "path_length_histogram": {str(k): int(v) for k, v in sorted(Counter(lengths).items())},
        "missing_by_field": {k: int(v) for k, v in table.isna().sum().items() if v},
        "fields": list(table.columns),
    }


def _physical_population(frame, expected, spec, validate):
    import numpy as np

    dataset = spec["dataset"]
    count_names = (("Sales", "Customers") if dataset == "rossmann_w61"
                   else ("casual", "registered", "cnt") if dataset == "bike_w7" else ())
    if not count_names or not frame[list(count_names)].lt(0).any(axis=None):
        return validate(frame, spec, expected), None
    # Verify geometry and the other declared support rules on the original
    # observations. A real count-support defect is diagnostic, never clipped.
    counts = frame[list(count_names)]
    widths = frame.groupby("path_id", sort=False).size()
    if (list(frame) != list(expected) or list(frame.dtypes) != list(expected.dtypes)
            or len(frame) != len(expected)
            or not frame[["path_id", "step"]].equals(expected[["path_id", "step"]])
            or len(widths) != spec["test_paths"] or not widths.eq(spec["window"]).all()
            or not np.equal(counts, np.rint(counts)).all(axis=None)):
        raise ValueError("Malformed fixed-width decoded integer count bank")
    if dataset == "rossmann_w61" and not frame.loc[frame.Open.eq("0"), list(count_names)].eq(0).all(axis=None):
        raise ValueError("Closed-store decoded count closure failed")
    if dataset == "bike_w7" and not frame.cnt.eq(frame.casual + frame.registered).all():
        raise ValueError("Bike decoded count closure failed")
    reason = "Decoded original bank contains physically negative counts; scores are unavailable for this readout"
    return {"paths": len(widths), "rows": len(frame),
            "path_length_histogram": {str(spec["window"]): len(widths)}}, reason


@contextmanager
def _preserve_rng():
    import numpy as np
    import torch

    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


@contextmanager
def _numeric_fields(module, dataset, fields):
    config = module.CONFIG_DICT["regression_fields"]
    key = "rossmann" if dataset == "rossmann_w61" else dataset
    missing = object()
    old = config.get(key, missing)
    config[key] = list(fields)
    try:
        yield key
    finally:
        if old is missing:
            del config[key]
        else:
            config[key] = old


def _cpu_metrics(spec, training, real, fake):
    import pandas as pd
    from common.matched_metrics import encoded_paths, flat_detector, result, train_wnmis

    train, left, right, codec = encoded_paths(training, real, fake, spec)
    a, b = [pd.concat([frame for _, frame in group], ignore_index=True) for group in (left, right)]
    yield {"wNMIS_10bin": result(train_wnmis(train, a, b, list(a), codec.numerical))}
    if min(len(left), len(right)) < 3:
        raise ValueError("The required three fixed, stratified path folds are unavailable")
    detectors, folds = flat_detector(codec.encode(left), codec.encode(right), codec, spec["window"])
    yield {**detectors, "fixed_holdout_fold_indices": folds}


def score_cycle(*, dataset, model, seed, cycle, readout, real, synthetic, train, destination,
                checkpoint_sha256, bank_sha256, conditioning=None, decoder_evidence=None, terminal_cycle=False, recoupling_law=None):
    """Score one decoded arm and return the final JSON receipt.

    Paths may be supplied as ordered (key, physical DataFrame) pairs or as a
    long DataFrame with path_id, step, and the ordered physical payload. TRAIN
    is the full sealed physical TRAIN DataFrame without identifiers. The caller
    pins the corresponding original bank and checkpoint digests.
    """
    import pandas as pd

    if (dataset not in DATASETS or type(seed) is not int or seed != 0 or type(cycle) is not int
            or cycle < 1 or readout not in READOUTS or not isinstance(model, str) or not model
            or not all(isinstance(x, str) and DIGEST.fullmatch(x) for x in (checkpoint_sha256, bank_sha256))):
        raise ValueError("Invalid seed-0 per-cycle or frozen bank identity")
    if not decoder_evidence or not decoder_evidence.get("decoder_state_sha256"):
        raise ValueError("Missing fitted decoder admission")
    matched = _enter_matched()
    from baselines import tabdit
    from common.cohort import clean, grouped, identity, load_test, load_train, read_contract
    from common.verify_parity import validate_frame

    profile_conditioning = "empirical_TRAIN_weekday_fiber" if dataset == "bike_w7" else "unconditional"
    if conditioning is not None and conditioning != profile_conditioning:
        raise ValueError(f"Unexpected {dataset} conditioning: {conditioning}")
    cohort = matched / "cohorts" / dataset / "unconditional"
    spec = read_contract(cohort)
    if spec["dataset"] != dataset or spec["conditioning"] != "unconditional":
        raise ValueError("Wrong sealed physical scoring cohort")
    payload = spec["fields"]
    if not isinstance(train, pd.DataFrame) or list(train) != payload:
        raise ValueError("TRAIN requires the exact ordered full physical fields")
    train_expected, _ = load_train(cohort)
    training = clean(train.reset_index(drop=True), spec)
    if not training.equals(train_expected):
        raise ValueError("Physical TRAIN observations differ from the sealed cohort")
    test_expected = load_test(cohort)
    raw_real, real_labels = _partitions_payload(real, payload)
    raw_fake, fake_labels = _partitions_payload(synthetic, payload)
    a, b = clean(raw_real, spec), clean(raw_fake, spec, generated=True)
    if not a.equals(test_expected):
        raise ValueError("Held-out physical TEST values or trajectory ordering differ from the sealed cohort")
    population, support_issue = _physical_population(b, test_expected, spec, validate_frame)

    source_dir = matched / "vendor/tabdit"
    source_lock = source_dir / "SOURCE_LOCK.json"
    vendor_sources = _read(source_lock)["files_sha256"]
    if any((source_dir / name).is_symlink() or _sha(source_dir / name) != digest
           for name, digest in vendor_sources.items()):
        raise ValueError("TabDiT evaluator release no longer matches the frozen source lock")
    from disb_temporal.eval import metrics as core_metrics
    code = {
        "runner": _sha(Path(__file__)), "TabDiT_adapter": _sha(Path(tabdit.__file__)),
        "TabDiT_author_source_lock": _sha(source_lock),
        "matched_metric_adapter": _sha(matched / "common/matched_metrics.py"),
        "physical_schema_gate": _sha(matched / "common/verify_parity.py"),
        "cohort_loader": _sha(matched / "common/cohort.py"), "core_metrics": _sha(Path(core_metrics.__file__)),
    }
    before = {
        "domain": "decoded_physical_observations", "dataset": dataset, "model": model, "seed": seed,
        "cycle": cycle, "readout": readout, "checkpoint_sha256": checkpoint_sha256,
        "bank_sha256": bank_sha256, "condition": profile_conditioning, "cohort_sha256": spec["cohort_sha256"],
        "split_manifest_sha256": spec["split_manifest_sha256"], "cohort_member_sha256": spec["members"],
        "real": _table_proof(a, real_labels), "synthetic": _table_proof(b, fake_labels),
        "physical_numeric_support": {
            key: {"real_negative_rows": int(a[key].lt(0).sum()), "synthetic_negative_rows": int(b[key].lt(0).sum()),
                  "real_zero_rows": int(a[key].eq(0).sum()), "synthetic_zero_rows": int(b[key].eq(0).sum())}
            for key in spec["numeric"]
        },
        "decoder": decoder_evidence, "recoupling": recoupling_law,
        "decoded_training": {"fields": list(training), "rows": len(training),
                             "logical_sha256": hashlib.sha256(training.to_csv(
                                 index=False, float_format="%.17g", na_rep="<DECODED_NULL>").encode()).hexdigest()},
        "purpose": "terminal_seed_0_ablation" if terminal_cycle else "convergence_only",
        "final_table_eligible": False,
        "source_validation": "Decoded full TRAIN and ordered TEST equal their original sealed physical tables",
        "variable_length_policy": "Equal path counts; each source keeps its unaltered realized lengths",
        "metric_view": METRIC_VIEW[dataset], "evaluator_seed": EVALUATOR_SEED, "program_sha256": code,
        "support_issue": support_issue,
        "versions": {name: _version(name)
                     for name in ("numpy", "pandas", "scipy", "scikit-learn", "xgboost", "catboost", "tsfresh")},
    }
    if dataset == "airbnb":
        before["physical_duration_note"] = "Negative generated durations are counted and retained; no post-hoc clipping"
    if dataset == "metro_w24":
        before["native_metro_gate_note"] = "Caller binds the native zero-inflated checkpoint and bank; no analyst zero bin"
    token = identity(before)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    proof_path = destination / "DECODED_PROOF.json"
    result_path = destination / "SCORES.json"
    proof = {**before, "input_identity": token}
    if proof_path.is_file():
        if _read(proof_path) != proof:
            raise ValueError("Existing decoded proof has different scientific inputs")
    else:
        _write(proof_path, proof)
    if result_path.is_file():
        record = _read(result_path)
        if record["input_identity"] != token or record["decoded_proof_sha256"] != _sha(proof_path):
            raise ValueError("Existing cycle metrics are stale")
        if record["status"] in ("complete", "complete_with_unavailable_metrics"):
            return record
    else:
        record = {
            "input_identity": token, "decoded_proof_sha256": _sha(proof_path), "dataset": dataset, "model": model,
            "seed": seed, "cycle": cycle, "readout": readout, "status": "running", "scores": {},
            "purpose": before["purpose"], "final_table_eligible": False,
            "scope": METRIC_VIEW[dataset], "population": population, "published_parity": False,
            "score_use": "single-seed convergence diagnostics; independent trained seeds needed for uncertainty",
        }
        _write(result_path, record)
    scores = record["scores"]
    if support_issue:
        scores.update({name: {"status": "unavailable", "reason": support_issue} for name in OWN_METRICS})
        record["status"] = "complete_with_unavailable_metrics"
        _write(result_path, record)
        return _read(result_path)

    fields = payload
    if dataset == "airbnb":
        _, a_metric, b_metric, fields, policy = next(
            view for view in tabdit.duration_views(a, b, training) if view[0] == "explicit_missing_state"
        )
        record["metric_preprocessing"] = policy
    else:
        a_metric, b_metric = a, b
    for metric in ("LD-SR", "MLD-TS"):
        if metric in scores:
            continue
        if metric == "MLD-TS" and spec["test_paths"] < 8:
            entry = {"status": "unavailable", "reason": "Insufficient complete paths for both classifier splits"}
        else:
            try:
                with _preserve_rng(), tabdit.author_scorers() as (mld, ld):
                    if metric == "LD-SR":
                        entry = tabdit.metric_call(tabdit.ld_score, ld, a_metric, b_metric, fields, 2, EVALUATOR_SEED)
                    else:
                        with _numeric_fields(mld, dataset, spec["numeric"]) as name:
                            entry = tabdit.metric_call(tabdit.mld_score, mld, a_metric, b_metric, name, fields, EVALUATOR_SEED)
                if entry["status"] == "computed" and not (isinstance(entry["value"], (int, float))
                        and math.isfinite(entry["value"]) and 0 <= entry["value"] <= 100):
                    raise ValueError("Author supplied an invalid percentage")
            except Exception as error:
                entry = {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"}
        scores[metric] = entry
        _write(result_path, record)

    if not all(name in scores for name in OWN_METRICS[2:]):
        started = perf_counter()
        try:
            with _preserve_rng():
                for results in _cpu_metrics(spec, training, grouped(a), grouped(b)):
                    for name, value in results.items():
                        scores.setdefault(name, value)
                    _write(result_path, record)
        except Exception as error:
            for name in OWN_METRICS[2:]:
                scores.setdefault(name, {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"})
        record["physical_detector_seconds"] = perf_counter() - started
    record["status"] = ("complete" if all(scores[name]["status"] == "computed" for name in OWN_METRICS)
                        else "complete_with_unavailable_metrics")
    _write(result_path, record)
    return _read(result_path)
