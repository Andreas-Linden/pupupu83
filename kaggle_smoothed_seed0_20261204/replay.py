"""Prepare the two sealed inputs and run the selected seed-0 Kaggle diagnostics."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time

from runtime_setup import PAPER1, PORTABLE, ROOT, locate, read, sha, training_python

# Each worker owns a T4 and exposes only that card to its training subprocess.
JOBS = {
    "diabetes_static": ("paper1", 0),
    "airbnb_axial": ("paper2", 0),
    "metro_seq": ("paper2", 3),
    "metro_axial": ("paper2", 2),
    "airbnb_seq": ("paper2", 1),
}


def record(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def prepare(paper, mounts, scratch):
    target = scratch / paper
    if paper == "paper1":
        spec = read(ROOT / paper / "PLAN.json")
        seal = target / "SOURCE_SHA256.json"
        expected = spec["prepared_source_manifest_sha256"]
        args = ["--authorized-input"]
        filename, digest, manifest = PAPER1, spec["authorized_input_sha256"], None
    else:
        lock = read(ROOT / paper / "INPUT_LOCK.json")
        spec = lock["portable"]
        seal = target / "portable/BUNDLE_SHA256.json"
        expected = lock["prepared_manifests"]["portable"]
        args = ["--portable-input"]
        filename, digest, manifest = PORTABLE, spec["archive_sha256"], spec["manifest_sha256"]
    if not target.exists():
        archive = locate(mounts, scratch, filename, digest, manifest)
        subprocess.run([sys.executable, "-B", str(ROOT / paper / "prepare.py"), *args, str(archive),
                        "--workspace", str(target)], check=True)
    if sha(seal) != expected:
        raise ValueError(f"{paper} source manifest mismatch")
    for filename, digest in read(seal).items():
        if sha(seal.parent / filename) != digest:
            raise ValueError(f"{paper} source mismatch: {filename}")
    return target


def verify_result(paper, path, mode, interpreter):
    name = "PILOT_CHECK.json" if paper == "paper2" else "PROBE.json" if mode == "probe" else "COMPLETE.json"
    files = list(path.rglob(name))
    if len(files) != 1:
        raise ValueError(f"Expected exactly one {name} under {path}, found {len(files)}")
    receipt = files[0]
    if paper == "paper2":
        result = subprocess.check_output([interpreter, "-B", str(ROOT / paper / "verify.py"), "--run",
                                          str(receipt.parent), "--require", "pilot" if mode == "probe" else "full"],
                                         text=True)
        return json.loads(result)
    data = read(receipt)
    if data["fixture_only"]:
        raise ValueError("A CPU fixture cannot satisfy a T4 run")
    if mode == "probe":
        if (data["status"] != "passed" or data["optimizer_batch"] != 1024 or
                data["projection_block_size"] != 4096 or
                not {"forward_optimizer_ema_update_1", "forward_optimizer_ema_update_2500",
                     "forward_projection"} <= data["milestones"].keys()):
            raise ValueError("Diabetes did not finish its full-batch fit and projection")
        return {"pilot_status": "passed_teacher_memory_and_forward_projection",
                "milestones": data["milestones"], "receipt": str(receipt.relative_to(path))}
    if (data["last_cycle"] != 10 or data["optimizer_updates"] != 50000 or
            data["recoupling_law"] != "support_smoothed_exact_step"):
        raise ValueError("Incomplete Diabetes full fit")
    return {"training_status": "full_training_complete", "receipt": str(receipt.relative_to(path))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("verify", "probe", "full"), default="verify")
    parser.add_argument("--jobs", nargs="+", choices=JOBS, default=list(JOBS))
    parser.add_argument("--mounts", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/disb_smoothed_seed0"))
    parser.add_argument("--wheelhouse", type=Path)
    parser.add_argument("--allow-pip-internet", action="store_true")
    args = parser.parse_args()
    if len(set(args.jobs)) != len(args.jobs):
        parser.error("Choose each job at most once")
    args.scratch.mkdir(parents=True, exist_ok=True)
    papers = sorted({JOBS[name][0] for name in args.jobs})
    sources = {p: prepare(p, args.mounts, args.scratch) for p in papers}
    commands = {}
    out = args.output.resolve() / args.mode
    for name in args.jobs:
        paper, index = JOBS[name]
        commands[name] = ["-B", "-u", str(ROOT / paper / "launch.py"), "run", "--index", str(index),
                          "--workspace", str(sources[paper]), "--work", str(out / name)]
        if args.mode == "probe":
            commands[name].append("--probe")
        if args.mode == "verify":
            subprocess.run([sys.executable, *commands[name], "--dry-run"], check=True)
    if args.mode == "verify":
        print("Verified input bytes and launch commands for", ", ".join(args.jobs), flush=True)
        return
    import torch

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    slots = list(range(torch.cuda.device_count()))
    if len(slots) != 2 or any("T4" not in torch.cuda.get_device_name(i).upper() for i in slots):
        raise RuntimeError("Select Kaggle GPU T4 x2; both cards must be visible to the notebook")
    devices = [visible.split(",")[i].strip() if visible else str(i) for i in slots]
    interpreters = {"paper2": sys.executable}
    if "paper1" in papers:
        interpreters["paper1"] = training_python(args.scratch, args.wheelhouse, args.allow_pip_internet)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.jobs:
        if (out / name).exists():
            raise FileExistsError(f"Existing attempt: {out/name}. Select pending jobs or a fresh output root.")
    pending = queue.Queue()
    for name in args.jobs:
        pending.put(name)

    def worker(device):
        statuses = {}
        while True:
            try:
                name = pending.get_nowait()
            except queue.Empty:
                return statuses
            paper, index = JOBS[name]
            path = out / name
            path.mkdir()
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=device, PYTHONUNBUFFERED="1",
                       PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            status = dict(job=name, seed=0, index=index, mode=args.mode, paper=paper,
                          started=time.time(), device=device, state="running")
            record(path / "JOB.json", status)
            print(f"{name} started on GPU {device}. Log: {path/'train.log'}", flush=True)
            with (path / "train.log").open("w") as log:
                code = subprocess.run([interpreters[paper], *commands[name]], stdout=log,
                                      stderr=subprocess.STDOUT, env=env).returncode
            if code == 0:
                try:
                    status["numerical_result"] = verify_result(paper, path, args.mode, interpreters[paper])
                except (ValueError, KeyError, subprocess.SubprocessError, OSError) as exc:
                    status["receipt_error"] = str(exc)
                    code = 1
            status.update(exit_code=code, ended=time.time(), state="finished" if code==0 else "failed")
            record(path / "JOB.json", status)
            statuses[name] = status
            print(f"{name}: {status['state']}, exit {code}. {status.get('numerical_result', {}).get('pilot_status', '')} See per-fit receipts.", flush=True)

    statuses = {}
    with ThreadPoolExecutor(max_workers=min(len(devices), len(args.jobs))) as pool:
        for batch in pool.map(worker, devices[:len(args.jobs)]):
            statuses.update(batch)
    report = out / f"QUEUE_{time.time_ns()}.json"
    record(report, statuses)
    if any(row["exit_code"] for row in statuses.values()):
        raise SystemExit(f"At least one fit failed. Inspect {report}")
    print("Selected jobs finished.", report, flush=True)


if __name__ == "__main__":
    main()
