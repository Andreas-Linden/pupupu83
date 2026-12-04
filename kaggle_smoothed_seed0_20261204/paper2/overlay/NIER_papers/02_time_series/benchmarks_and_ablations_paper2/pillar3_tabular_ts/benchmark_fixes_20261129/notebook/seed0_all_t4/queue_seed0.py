"""Run fresh seed-0 DISB jobs, one worker per T4, and collect decoded cycle scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from queue_pack1 import INPUTS, PACK, UPSTREAM, digest, execute, validate_workspace, write

HERE = PACK / "notebook/seed0_all_t4"
PORTABLE = ("airbnb", "bike_w7", "etth1_w24", "energy_w24")
CYCLES = {
    "airbnb": (15, 6), "bike_w7": (10, 4), "etth1_w24": (15, 6),
    "energy_w24": (15, 6), "metro_w24": (15, 6), "rossmann_w61": (15,),
}
PRIMARY_ORDER = ("metro_w24", "airbnb", "energy_w24", "rossmann_w61", "etth1_w24", "bike_w7")
SECONDARY_ORDER = ("metro_w24", "energy_w24", "airbnb", "etth1_w24", "bike_w7")
READOUTS = ("continuous_mean_categorical_sample", "noise_on")


def plan():
    jobs = [(dataset, "window_axial", CYCLES[dataset][0]) for dataset in PRIMARY_ORDER]
    jobs.extend((dataset, "seq_ft", CYCLES[dataset][1]) for dataset in SECONDARY_ORDER)
    return [{"dataset": dataset, "model": model, "cycles": cycles, "seed": 0,
             "id": f"{dataset}/{model}/seed_0",
             "conditioning": "empirical TRAIN weekday" if dataset == "bike_w7" else "unconditional",
             "representation": "native zero-inflated" if dataset == "metro_w24" else "canonical physical decoder"}
            for dataset, model, cycles in jobs]


def command(root, out, job, deadline, fixture=False):
    result = out / "runs" / job["id"]
    local = root / HERE
    if job["dataset"] == "rossmann_w61":
        argv = [str(local / "train_rossmann_stable.py"), "--run", "--device", "cpu" if fixture else "cuda:0",
                "--out", str(result), "--max-hours", str(max(1, deadline - time.time() - 300) / 3600)]
        if fixture:
            argv = [str(local / "train_rossmann_stable.py"), "--preflight"]
    else:
        argv = [str(local / "train_portable_cycles.py"), "--disb-source", str(root / UPSTREAM),
                "--data-root", str(root / INPUTS), "--sources-json", str(root / INPUTS / "sources.json"),
                "--dataset", job["dataset"], "--model", job["model"], "--seed", "0",
                "--device", "cpu" if fixture else "cuda:0", "--out", str(result), "--until", str(deadline - 300)]
        if job["dataset"] == "metro_w24":
            argv.extend(["--metro-source", str(root / PACK / "02_metro_zero_inflated")])
        if fixture:
            argv.append("--fixture")
    return [sys.executable, "-B", "-u", *argv], result


def gpu_slots():
    import torch

    names = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    if len(names) != 2 or any("T4" not in name for name in names):
        raise RuntimeError(f"Expected two visible T4 devices; received {names}")
    for index in range(2):
        device = f"cuda:{index}"
        if torch.cuda.get_device_capability(index) != (7, 5):
            raise RuntimeError(f"Unexpected CUDA capability for {device}")
        if torch.ones(4, device=device).sum().item() != 4:
            raise RuntimeError(f"CUDA execution preflight failed on {device}")
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    slots = inherited.split(",") if inherited else ["0", "1"]
    if len(slots) != 2 or len(set(slots)) != 2:
        raise RuntimeError("CUDA visibility does not name two distinct devices")
    return list(zip(slots, names, strict=True))


def finite_score(record, label):
    import math

    field = record.get("scores", {}).get(label, {})
    if isinstance(field, dict):
        if field.get("status") in ("error", "unavailable", "not_applicable"):
            return None
        field = field.get("value")
    return field if type(field) in (int, float) and math.isfinite(field) else None


def scores_for(job, out):
    run = out / "runs" / job["id"]
    rows = []
    for cycle in range(1, job["cycles"] + 1):
        for readout in READOUTS:
            branch = "cycle_scores" if job["dataset"] == "rossmann_w61" else "cycles"
            score_path = run / branch / f"cycle_{cycle:02d}" / readout / "SCORES.json"
            row = {"dataset": job["dataset"], "model": job["model"], "seed": 0, "cycle": cycle, "readout": readout,
                   "MLD-TS": None, "LD-SR": None, "state": "pending", "receipt": ""}
            if score_path.is_file():
                record = json.loads(score_path.read_text())
                if any(record.get(key) != row[key] for key in ("dataset", "seed", "cycle", "readout")):
                    raise ValueError(f"Cycle score identity differs from queue: {score_path}")
                proof_path = score_path.with_name("DECODED_PROOF.json")
                proof = json.loads(proof_path.read_text())
                if (record.get("decoded_proof_sha256") != digest(proof_path)
                        or proof.get("domain") != "decoded_physical_observations"
                        or any(proof.get(key) != row[key] for key in ("dataset", "seed", "cycle", "readout"))):
                    raise ValueError(f"Cycle score lacks its exact physical admission evidence: {score_path}")
                row.update({metric: finite_score(record, metric) for metric in ("MLD-TS", "LD-SR")})
                row["state"] = "scored" if all(row[k] is not None for k in ("MLD-TS", "LD-SR")) else "partial"
                row["receipt"] = str(score_path.relative_to(out))
            rows.append(row)
    return rows


def report(jobs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [row for job in jobs for row in scores_for(job, out)]
    with (out / "CYCLE_SCORES.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    datasets = tuple(dict.fromkeys(job["dataset"] for job in jobs))
    figure, plots = plt.subplots(len(datasets), 2, figsize=(10, 2.5 * len(datasets)), squeeze=False)
    for dataset, axes in zip(datasets, plots, strict=True):
        for metric, axis in zip(("MLD-TS", "LD-SR"), axes, strict=True):
            present = False
            for model, color in (("window_axial", "#2756a0"), ("seq_ft", "#a14435")):
                for readout, style in zip(READOUTS, ("-", "--"), strict=True):
                    values = [row for row in rows if (row["dataset"], row["model"], row["readout"]) == (dataset, model, readout)]
                    if any(row[metric] is not None for row in values):
                        present = True
                        label = f"{'WindowAxial' if model == 'window_axial' else 'SeqFT'} · {'noise on' if style == '--' else 'terminal mean'}"
                        axis.plot([r["cycle"] for r in values], [r[metric] for r in values],
                                  color=color, ls=style, marker="o", markersize=3, label=label)
            if present:
                if metric == "MLD-TS":
                    axis.axhline(50, color="#777", ls=":", lw=.8)
                axis.legend(frameon=False, fontsize=7)
            else:
                axis.text(.5, .5, "Awaiting score", transform=axis.transAxes, ha="center")
            axis.set(title=f"{dataset} · {metric} (%)", xlabel="Completed training cycle")
            axis.grid(axis="y", alpha=.23)
    figure.tight_layout()
    figure.savefig(out / "CYCLE_CURVES.pdf")
    plt.close(figure)


def observed_execute(argv, *, out, env, log, deadline, job):
    finished = Event()

    def tail():
        offset = 0
        partial = ""
        while True:
            if log.is_file():
                with log.open() as stream:
                    stream.seek(offset)
                    new = stream.read()
                    offset = stream.tell()
                *lines, partial = (partial + new).split("\n")
                for line in lines:
                    if line.startswith("DISB cycle ") or line.startswith('{"phase":'):
                        print(f"{job}: {line}", flush=True)
            if finished.wait(5):
                if not log.is_file() or log.stat().st_size <= offset:
                    break

    monitor = Thread(target=tail, daemon=True)
    monitor.start()
    try:
        return execute(argv, out=out, env=env, log=log, deadline=deadline)
    finally:
        finished.set()
        monitor.join()


def worker(slot, tasks, root, out, deadline, *, fixture=False):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "DISB_ROSSMANN_WORKSPACE": str(root),
           "DISB_ROSSMANN_RUNTIME_CACHE": str(out / ".rossmann_runtime"), "DISB_ROSSMANN_SEALED_WORKSPACE": "1",
           "DISB_ROSSMANN_BUNDLE_SHA256": digest(root / "BUNDLE_SHA256.json"), "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_MAX_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
           "MPLCONFIGDIR": str(out / f".mpl_{slot}"), "PYTHONPATH": str(root / HERE / "offline_packages")}
    if slot is not None:
        env["CUDA_VISIBLE_DEVICES"] = slot
    while time.time() < deadline - 300:
        try:
            job = tasks.get_nowait()
        except Empty:
            return
        argv, result = command(root, out, job, deadline, fixture=fixture)
        log = out / "logs" / f"{job['id']}.log"
        receipt = out / "receipts" / f"{job['id']}.json"
        log.parent.mkdir(parents=True, exist_ok=True)
        started = time.time()
        write(receipt, {**job, "state": "running", "gpu": slot, "command": argv})
        print(f"GPU slot {slot} starting {job['id']}", flush=True)
        try:
            code = observed_execute(argv, out=out, env=env, log=log, deadline=deadline - 120, job=job["id"])
            completion = result / "COMPLETE.json"
            completed = completion.is_file()
            if completed and not fixture:
                final = json.loads(completion.read_text())
                checkpoint = result / ("last.pt" if job["dataset"] == "rossmann_w61" else "checkpoint.pt")
                completed = final.get("seed") == 0 and final.get("checkpoint_sha256") == digest(checkpoint)
            state = "complete" if code == 0 and (completed or fixture) else "deadline" if code == 75 else "failed"
            error = None
        except Exception as exc:
            state, code, error = "failed", None, repr(exc)
        write(receipt, {**job, "state": state, "gpu": slot, "returncode": code, "elapsed_seconds": time.time() - started,
                        "command": argv, "error": error})
        print(f"GPU slot {slot} finished {job['id']} ({state})", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--datasets", nargs="+", choices=SECONDARY_ORDER, default=SECONDARY_ORDER)
    p.add_argument("--hours", type=float, default=11.5)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--execute-on-two-t4", action="store_true")
    modes.add_argument("--cpu-fixture", action="store_true")
    args = p.parse_args()
    root, out = args.workspace.resolve(), args.out.resolve()
    if out.is_relative_to(root) or (out.exists() and any(out.iterdir())) or not 0.15 < args.hours < 12:
        p.error("Use fresh output outside the workspace and an hours budget under 12")
    manifest = validate_workspace(root)
    from preflight_seed0 import verify_inputs

    checks = verify_inputs(root)
    write(out / "DATA_LEAKAGE_PREFLIGHT.json", checks)
    jobs = [{**job, "recoupling": "exact_step_matched",
             "recoupling_scope": "Day-0" if job["model"] == "seq_ft" else "WindowAxial both directions"}
            for job in plan() if job["dataset"] in args.datasets]
    deadline = time.time() + args.hours * 3600
    write(out / "QUEUE_PLAN.json", {"jobs": jobs, "source_seal": digest(root / "BUNDLE_SHA256.json"),
          "files_verified": len(manifest), "execute": args.execute_on_two_t4, "cpu_fixture": args.cpu_fixture,
          "scoring_scope": "every completed primary cycle; TEST scores are observational; no early stopping by score",
          "commands": {job["id"]: command(root, out, job, deadline, args.cpu_fixture)[0] for job in jobs}})
    if not (args.execute_on_two_t4 or args.cpu_fixture):
        print(f"Verified split and source identities; planned {len(jobs)} seed-0 jobs.")
        return
    if args.execute_on_two_t4:
        sys.path.insert(0, str(root / HERE / "offline_packages"))
        sys.path.insert(0, str(root / PACK.parent / "matched_local_baselines"))
        from baselines.tabdit import author_scorers

        with author_scorers():
            pass
    slots = gpu_slots() if args.execute_on_two_t4 else [(None, "CPU fixture")]
    write(out / "HARDWARE_PREFLIGHT.json", {"devices": [{"slot": slot, "name": name} for slot, name in slots]})
    tasks = Queue()
    for job in jobs:
        tasks.put(job)
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        futures = [pool.submit(worker, slot, tasks, root, out, deadline, fixture=args.cpu_fixture) for slot, _ in slots]
        for future in futures:
            future.result()
    records = []
    for job in jobs:
        receipt = out / "receipts" / f"{job['id']}.json"
        records.append(json.loads(receipt.read_text()) if receipt.is_file() else {**job, "state": "not_started"})
    write(out / "QUEUE_STATUS.json", {"jobs": records, "complete": sum(r["state"] == "complete" for r in records)})
    if not args.cpu_fixture:
        report(jobs, out)
        scores = [row for job in jobs for row in scores_for(job, out)]
        write(out / "EVALUATION_COVERAGE.json", {"planned": len(scores),
              "both_corrected_scores": sum(r["state"] == "scored" for r in scores),
              "partial": sum(r["state"] == "partial" for r in scores),
              "awaiting": sum(r["state"] == "pending" for r in scores)})
    if any(r["state"] != "complete" for r in records):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
