"""Observation and marginal metric helpers from the archived Kaggle News driver."""
from contextlib import contextmanager
import hashlib
import json
import random

ARMS = ("noise_on", "continuous_mean_categorical_sample")


def atomic_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def logical_sha(table):
    return hashlib.sha256(table.to_csv(index=False, float_format="%.17g", na_rep="<MISSING>").encode()).hexdigest()


@contextmanager
def preserve_training_rng(device):
    import numpy as np
    import torch

    python_state = random.getstate()
    numpy_state = np.random.get_state()
    cuda = list(range(torch.cuda.device_count())) if device == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def metrics(train, synthetic, codec):
    """Cheap full-bank diagnostics, defined in physical table units."""
    import numpy as np
    from scipy.stats import ks_2samp

    numerical = {}
    for field, state in zip(codec.numerical, codec.numeric, strict=True):
        left = train[field].to_numpy(dtype=float)
        right = synthetic[field].to_numpy(dtype=float)
        spikes = {
            format(float(value), ".17g"): {
                "train_fraction": float(np.mean(left == value)), "synthetic_fraction": float(np.mean(right == value))}
            for value in state.spikes
        }
        numerical[field] = {
            "ks": float(ks_2samp(left, right).statistic),
            "train_zero_fraction": float(np.mean(left == 0)), "synthetic_zero_fraction": float(np.mean(right == 0)),
            "synthetic_outside_observed_train_range": int(np.count_nonzero((right < left.min()) | (right > left.max()))),
            "train_integer_grid": state.integer,
            "synthetic_off_train_integer_grid": int(np.count_nonzero(right != np.rint(right))) if state.integer else None,
            "fitted_exact_spike_frequencies": spikes,
        }
    categorical = {}
    for field in codec.categorical:
        a = train[field].value_counts(normalize=True)
        b = synthetic[field].value_counts(normalize=True)
        levels = a.index.union(b.index)
        categorical[field] = float(0.5 * (a.reindex(levels, fill_value=0) - b.reindex(levels, fill_value=0)).abs().sum())
    return {
        "mean_numeric_KS": float(np.mean([entry["ks"] for entry in numerical.values()])),
        "mean_categorical_TV": float(np.mean(list(categorical.values()))),
        "numerical": numerical, "categorical_total_variation": categorical,
        "metric_scope": "full decoded TRAIN against equally many synthetic rows; marginal diagnostics only",
    }


def checked_frame(train, frame, codec):
    import numpy as np

    if list(frame) != list(train) or frame.shape != train.shape or not frame.dtypes.equals(train.dtypes):
        raise ValueError("Decoded News bank lost the exact authored row count or schema")
    if not np.isfinite(frame[codec.numerical].to_numpy(float)).all():
        raise ValueError("Nonfinite physical News payload")
    for field, levels in zip(codec.categorical, codec.levels, strict=True):
        if not frame[field].isin(levels).all():
            raise ValueError(f"Decoded field leaves the fitted TRAIN vocabulary: {field}")
    for field, state in zip(codec.numerical, codec.numeric, strict=True):
        if state.integer and not frame[field].eq(np.rint(frame[field])).all():
            raise ValueError(f"Decoded field leaves the fitted TRAIN integer grid: {field}")


