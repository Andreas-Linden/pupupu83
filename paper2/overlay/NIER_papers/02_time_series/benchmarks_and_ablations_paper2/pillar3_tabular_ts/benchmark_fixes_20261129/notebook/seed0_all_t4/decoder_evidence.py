"""Bind the historical fitted physical decoder to each frozen-bank metric receipt."""
from dataclasses import asdict, is_dataclass
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd


def fitted_snapshot(training, bundle, output):
    contract = bundle.contract
    if not is_dataclass(contract):
        raise ValueError("Unrecognized historical decoder state")
    fields = list(contract.raw_fields)
    train = bundle.frames["train"].loc[:, fields]
    # Exercise nonconstant active numeric and observed nominal values on TRAIN.
    indexes = list(dict.fromkeys([0, len(train)//2, len(train)-1] + [
        int(np.flatnonzero(train[field].notna().to_numpy())[0])
        for field in contract.raw_numeric if train[field].notna().any()
    ]))
    known = train.iloc[indexes].reset_index(drop=True)
    x, c = contract.encode(known)
    fiber_fields = list(contract.fiber_fields)
    fibers = known.loc[:, fiber_fields].to_numpy().copy()
    if "DayOfWeek" in fiber_fields:
        fibers[:, fiber_fields.index("DayOfWeek")] -= 1
    decoded = contract.decode(x, c, fibers=fibers)
    for name in contract.raw_numeric:
        np.testing.assert_allclose(decoded[name].astype(float), known[name].astype(float),
                                   rtol=3e-5, atol=3e-5, equal_nan=True)
    for name in fields:
        if name not in contract.raw_numeric:
            pd.testing.assert_series_equal(decoded[name].astype("string"), known[name].astype("string"))
    body = json.loads(json.dumps(asdict(contract), sort_keys=True, allow_nan=False,
                                 default=lambda value: value.tolist()))
    destination = output / "DECODER_STATE.json"
    if destination.exists():
        if json.loads(destination.read_text()) != body:
            raise ValueError("Existing fitted decoder state differs")
    else:
        training.atomic_json(destination, body)
    decoder_sources = [Path(inspect.getfile(type(contract)))]
    if hasattr(contract, "base"):
        decoder_sources.append(Path(inspect.getfile(type(contract.base))))
    return {
        "decoder_state_sha256": training.digest(destination),
        "decoder_program_sha256": {file.name: training.digest(file) for file in decoder_sources},
        "known_train_roundtrip_rows": indexes,
        "decoded_field_order": fields,
        "rounding": "original fitted physical integer grid after inverse scaling",
    }
