"""Independent CPU forced-zero probe of the staged full-block Paper 2 recoupler."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist
import torch

HERE = Path(__file__).resolve().parent
STAGE = HERE.parent / "paper2"
NATIVE = HERE / "sinkhorn.py"
NATIVE_SHA256 = "ee62b50ac985e221c3410f7a0752fb00a944cb0d1275ee975bcd7b373ef29faf"
NEW = STAGE / "overlay/NIER_papers/02_time_series/disb-temporal/disb_temporal/core"


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def main():
    namespace = "independent_terminal_probe"
    package = types.ModuleType(namespace)
    package.__path__ = []
    sys.modules[namespace] = package
    if hashlib.sha256(NATIVE.read_bytes()).hexdigest() != NATIVE_SHA256:
        raise ValueError("Archived Paper 2 Sinkhorn implementation differs")
    sink = module(namespace + ".sinkhorn", NATIVE)
    mix = module(namespace + ".temporal_law", STAGE / "temporal_law.py")
    terminal = module(namespace + ".terminal_cost", NEW / "terminal_cost.py")
    numerical = module(namespace + ".numerics", STAGE / "recoupling_numerics.py")
    n, t, k = 256, 50, 3
    rng = np.random.default_rng(42)
    mean = torch.tensor(rng.normal(size=(n,t,2)), dtype=torch.float32)
    target = torch.tensor(rng.normal(size=(n,t,2)), dtype=torch.float32)
    labels = torch.tensor(rng.integers(0,k,size=(n,t,1)), dtype=torch.int64)
    # Positive native softmax tail that is unreachable in the finite-precision inverse CDF.
    weights = torch.tensor([.75,.25,1e-10], dtype=torch.float32).repeat(n*t,1)
    ids = torch.arange(n)
    blocks = [(t,np.arange(n))]
    mask = torch.ones(n,t,dtype=torch.bool)
    var = .5
    def run(smooth, audit=None):
        part = terminal.TerminalAssignment((target,labels),blocks,var,smooth=smooth,audit=audit)
        for group in ids.split(64):
            part.observe(group,mean[group],mask[group],[weights[:len(group)*t]])
        return part.finish()
    try:
        run(False)
    except FloatingPointError as error:
        assert 'zero terminal probability' in str(error)
    else:
        raise AssertionError("Raw terminal operator accepted unreachable target")
    q = np.array([.75,.25,0])*(1-1e-3) + 1e-3/k
    expected = cdist(mean.flatten(1),target.flatten(1),'sqeuclidean')/(2*var)
    expected += (-np.log(q[labels.numpy()[...,0]]).sum(axis=1))[None,:]
    stats = {}
    def inspect(cost, **kwargs):
        delta = float(np.max(np.abs(cost-expected)))
        np.testing.assert_allclose(cost,expected,rtol=1e-13,atol=1e-11)
        plan,iters = sink.sinkhorn_plan(cost,**kwargs)
        pi = plan/plan.sum()
        row = float(np.max(np.abs(n*pi.sum(axis=1)-1)))
        col = float(np.max(np.abs(n*pi.sum(axis=0)-1)))
        assert max(row,col) <= 1e-8
        stats.update(iterations=iters, max_absolute_cost_error_nats=delta,
                     max_relative_row_marginal_error=row,max_relative_column_marginal_error=col)
        return plan,iters
    with tempfile.TemporaryDirectory(dir=HERE) as tmp, patch.object(terminal,"sinkhorn_plan",inspect):
        runtime = Path(tmp)/"numerics.jsonl"
        with numerical.track(runtime, phase=1,cycle=1,direction="forward",identity="controlled_probe",blocks=blocks) as audit:
            (x,c),iterations = run(True,audit)
        summary = numerical.summarize(numerical.attempts(runtime)[0])
        assert summary["selected_raw_zeros"] == int(np.sum(labels.numpy()==2)*n)
        assert summary["selected_categorical_terms"] == n*n*t
        assert summary["max_relative_marginal_residual"] <= 1e-8
        assert summary["complete"] and summary["nontrivial_blocks"] == 1
    order = {tuple(row.ravel()):i for i,row in enumerate(target.numpy())}
    permutation = [order[tuple(row.ravel())] for row in x.numpy()]
    assert sorted(permutation)==list(range(n)) and torch.equal(c,labels[permutation])
    paths=[STAGE/'temporal_law.py',STAGE/'recoupling_numerics.py',NEW/'terminal_cost.py',NATIVE,Path(__file__)]
    receipt=dict(scope="constructed CPU diagnostic, no trained weights", raw="zero terminal probability",
                 smoothed="pass",n=n,window=t,heads=[k],epsilon=mix.EPSILON,
                 selected_raw_zero_pairs=int(np.sum(labels.numpy()==2)*n),
                 zero_cost_per_observed_category=-float(np.log(1e-3/k)), runtime_summary=summary, **stats,
                 sha256={s.name:hashlib.sha256(s.read_bytes()).hexdigest() for s in paths})
    (HERE/"forced_zero_cpu.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()
