"""Write diagnostics beside the running job without modifying its cost, plan or RNG."""
from contextlib import contextmanager
import json
from pathlib import Path
import uuid

import numpy as np


class ProjectionAudit:
    def __init__(self, path, *, phase, cycle, direction, identity, blocks):
        self.path = Path(path)
        self.expected = {i for i, (_, ids) in enumerate(blocks) if len(ids) > 1}
        self.fields = dict(format_version=1, phase=phase, cycle=cycle, direction=direction,
                           input_identity=identity, attempt=uuid.uuid4().hex)
        self.observed = set()
        self.partial = {}
        self.write("start", expected_blocks=sorted(self.expected),
                   fixed_singleton_blocks=sum(len(ids)==1 for _,ids in blocks))

    def write(self, kind, **stats):
        with self.path.open("a") as out:
            out.write(json.dumps({**self.fields, "kind":kind, **stats}, allow_nan=False)+"\n")

    def selection(self, key, zeros, all_count, minimum):
        q = self.partial.setdefault(int(key), [0,0,None])
        q[0] += int(zeros)
        q[1] += int(all_count)
        q[2] = minimum if q[2] is None else min(q[2], minimum)

    def plan(self, key, matrix, plan, permutation, iterations):
        n = len(matrix)
        # Native returns a max-rescaled plan. Normalize only this diagnostic copy.
        p = plan / plan.sum()
        row = float(np.max(np.abs(p.sum(1)-1/n)))
        col = float(np.max(np.abs(p.sum(0)-1/n)))
        zeros, count, minimum = self.partial[int(key)]
        self.write("block", block=int(key), units=n, selected_raw_zeros=zeros,
                   selected_categorical_terms=count, min_smoothed_selected_q=minimum,
                   cost_min=float(matrix.min()),cost_max=float(matrix.max()),all_costs_finite=bool(np.isfinite(matrix).all()),
                   sinkhorn_iterations=int(iterations), row_residual_abs=row,col_residual_abs=col,
                   row_residual_relative=row*n,col_residual_relative=col*n,
                   bijective=bool(np.array_equal(np.sort(permutation),np.arange(n))))
        self.observed.add(int(key))
        del self.partial[int(key)]

    def end(self, kind, **extra):
        self.write(kind, expected_count=len(self.expected), observed_count=len(self.observed),
                   remaining_block_ids=sorted(self.expected-self.observed), partial_selections=self.partial, **extra)


@contextmanager
def track(*args, **kwargs):
    audit = ProjectionAudit(*args, **kwargs)
    try:
        yield audit
    except BaseException as exc:
        audit.end("interrupted",error_type=type(exc).__name__,error=str(exc))
        raise
    else:
        audit.end("returned")


def summarize(attempt):
    """Admit an actually returned, complete non-singleton-block projection."""
    if not attempt or attempt[0]["kind"] != "start" or attempt[-1]["kind"] != "returned":
        return {"complete": False, "reason": "no complete projection"}
    first = attempt[0]
    blocks = [r for r in attempt if r["kind"] == "block"]
    ids = sorted(r["block"] for r in blocks)
    if ids != first["expected_blocks"] or attempt[-1]["remaining_block_ids"]:
        raise ValueError("Returned projection has incomplete block evidence")
    if any(not r["all_costs_finite"] or not r["bijective"] or
           not 1 <= r["sinkhorn_iterations"] <= 2000 or
           not np.isfinite([r["cost_min"], r["cost_max"], r["row_residual_relative"],
                            r["col_residual_relative"]]).all() or
           (r["selected_categorical_terms"] and not 0 < r["min_smoothed_selected_q"] <= 1)
           for r in blocks):
        raise ValueError("Invalid completed numerical projection")
    max_relative = max((max(r["row_residual_relative"],r["col_residual_relative"]) for r in blocks),default=0.)
    return dict(complete=True,nontrivial_blocks=len(blocks),selected_raw_zeros=sum(r["selected_raw_zeros"] for r in blocks),
                selected_categorical_terms=sum(r["selected_categorical_terms"] for r in blocks),
                max_relative_marginal_residual=max_relative,
                min_selected_q=min((r["min_smoothed_selected_q"] for r in blocks if r["selected_categorical_terms"]),default=None),
                fixed_singleton_blocks=first["fixed_singleton_blocks"])


def attempts(path):
    records = {}
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                rec = json.loads(line)
                records.setdefault(rec["attempt"],[]).append(rec)
    return list(records.values())


def record_milestone(output, identity, progress, *, digest, atomic_json):
    import os
    target = int(os.environ["DISB_P2_PILOT_PHASE"])
    phase = progress[-1]
    if phase["phase"] != target:
        return
    config = json.loads((output/"CONFIG.json").read_text())
    if config["fixture_only"]:
        return
    rows = [a for a in attempts(output/"recoupling_numerics.jsonl")
            if a[0]["phase"] == target and a[0]["input_identity"]==identity and a[-1]["kind"]=="returned"]
    if not rows:
        raise ValueError("Committed target phase has no completed projection audit")
    summary = summarize(rows[-1])
    if not summary["nontrivial_blocks"] or summary["max_relative_marginal_residual"]>1e-8:
        raise ValueError("Full-size pilot lacks a verified balanced nontrivial projection")
    cp = output/"PILOT_CHECKPOINT.pt"
    current = output/"checkpoint.pt"
    if not cp.exists():
        os.link(current,cp)
    if digest(cp)!=digest(current):
        raise ValueError("Pilot checkpoint differs from committed phase")
    result=dict(**summary, fixture_only=False, dataset=config["dataset"], model=config["model"],
                seed=config["seed"],input_identity=identity, phase=phase, attempt=rows[-1][0]["attempt"],
                checkpoint=cp.name,checkpoint_sha256=digest(cp),
                updates_through_target=sum(p["updates"] for p in progress),
                status="passed_zero_support" if summary["selected_raw_zeros"] else "passed_finite_only")
    atomic_json(output/"PILOT_CHECK.json",result)
    if os.environ.get("DISB_P2_STOP_AFTER_MILESTONE")=="1":
        print(json.dumps(result),flush=True)
        raise SystemExit(0)
