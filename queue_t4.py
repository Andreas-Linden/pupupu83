"""Run independent, ordered DISB queues on two Kaggle T4s."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from threading import Thread
import time

ROOT = Path(__file__).resolve().parent
PAPERS = ("paper1", "paper2")
READOUTS = ("noise_on", "continuous_mean_categorical_sample")
B300_PARENT = "10d8752308b826b378f65ef2fd021076b1af2b28"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def jobs(paper, python):
    result = subprocess.check_output([python, "-B", str(ROOT / paper / "launch.py"), "list"], text=True)
    rows = list(csv.DictReader(io.StringIO(result), delimiter="\t"))
    expected = 14 if paper == "paper1" else 23
    if len(rows) != expected or any(row["seed"] != "0" or row["main_updates"] != "50000" for row in rows):
        raise ValueError(f"{paper} queue does not match the reviewed seed-0 schedule")
    return rows


def select_datasets(rows, requested, paper):
    if requested is None:
        return rows
    known = {row["dataset"] for row in rows}
    unknown = set(requested) - known
    if unknown:
        raise ValueError(f"{paper}: unknown dataset(s): {', '.join(sorted(unknown))}")
    return [row for row in rows if row["dataset"] in requested]


def output_dir(work, paper, job):
    if paper == "paper1":
        return work / paper / "training" / job["dataset"] / "seed0" / job["law"]
    rows = read(ROOT / "paper2/RUN_MATRIX.json")["sessions"]
    config = next(row for row in rows if (row["dataset"], row["model"]) == (job["dataset"], job["model"]))
    block = config.get("block_cap", "none")
    return work / paper / job["dataset"] / job["model"] / "seed0" / f"batch{config['batch']}_block{block}" / job["law"]


def complete(path, paper, job):
    marker = path / "COMPLETE.json"
    if not marker.is_file():
        return False
    result = read(marker)
    if result.get("fixture_only") or result.get("seed", 0) != 0:
        raise ValueError(f"Unadmitted completion receipt: {marker}")
    if paper == "paper1":
        if result["last_cycle"] != 10 or result["optimizer_updates"] != 50000:
            raise ValueError("Paper 1 completion budget differs")
        request = path / "REQUEST.json"
        training_request = read(request)
        if (sha(request) != result["request_sha256"] or training_request["seed"] != 0
                or training_request["recoupling_law"] != job["law"] or result["recoupling_law"] != job["law"]):
            raise ValueError("Paper 1 request or recoupling law no longer binds the completion receipt")
        terminal = path / "cycles/cycle_10/BANKS.json"
        if sha(terminal) != result["decoded_banks"]["10"]:
            raise ValueError("Paper 1 terminal bank receipt changed")
        row = read(terminal)
        folder = (path / row["checkpoint_directory"]).resolve()
        commit = terminal.with_name("CHECKPOINT_COMMIT.json")
        decoder = path / "DECODER_STATE.json"
        if (row["dataset"] != job["dataset"] or row["seed"] != 0 or row["recoupling_law"] != job["law"]
                or row["domain"] != "decoded_physical_observations"
                or row["request_sha256"] != sha(request)
                or row["decoder"] != read(request)["decoder"]
                or sha(decoder) != row["decoder"]["fitted_state_sha256"]
                or sha(commit) != row["checkpoint_commit_sha256"]
                or read(commit)["weights"] != row["checkpoint_sha256"]
                or not folder.is_relative_to(path / "segments")
                or any(sha(folder / name) != checksum for name, checksum in row["checkpoint_sha256"].items())):
            raise ValueError("Paper 1 terminal checkpoint or decoder changed")
        for arm in READOUTS:
            if sha(terminal.with_name(f"{arm}.parquet")) != row["banks"][arm]["sha256"]:
                raise ValueError("Paper 1 terminal decoded bank changed")
        return True

    is_rossmann = job["dataset"] == "rossmann_w61"
    if result.get("updates" if is_rossmann else "steps") != 50000:
        raise ValueError("Paper 2 completion budget differs")
    checkpoint = path / ("last.pt" if is_rossmann else "checkpoint.pt")
    if sha(checkpoint) != result["checkpoint_sha256"]:
        raise ValueError("Paper 2 terminal checkpoint changed")
    config = read(path / "CONFIG.json")
    if is_rossmann:
        scores = path / "cycle_scores/cycle_10"
        model = "seq_ft_lag7" if job["model"] == "seq_ft" else "window_axial_unconditional"
        if result["cycles"] != 10 or (job["model"] == "window_axial" and config["recoupling"] != job["law"]):
            raise ValueError("Native Paper 2 schedule or law differs")
        if job["model"] == "window_axial" and result["config_sha256"] != sha(path / "CONFIG.json"):
            raise ValueError("Native WindowAxial config changed")
    else:
        expected_day0 = 20000 if job["model"] == "seq_ft" else 0
        if result["day0_steps"] != expected_day0 or config["config"]["cycle_protocol"]["recoupling"] != job["law"]:
            raise ValueError("Portable Paper 2 Day-0 budget or recoupling law differs")
        scores = path / "cycles/cycle_10"
        model = job["model"]
    if sha(path / "cycle_10.pt") != result["checkpoint_sha256"]:
        raise ValueError("Paper 2 immutable cycle-10 checkpoint changed")
    for arm in READOUTS:
        score_path = scores / arm / "SCORES.json"
        proof_path = scores / arm / "DECODED_PROOF.json"
        if not score_path.is_file() or read(score_path)["status"] not in {
                "complete", "complete_with_unavailable_metrics"}:
            return False
        if is_rossmann:
            bank_folder = path / "evaluation" / arm / "A"
        else:
            bank_folder = scores / arm
        receipt_path = bank_folder / "DRAW01.json"
        draw = read(receipt_path)
        if not is_rossmann:
            alias = path / "evaluation" / arm
            if (read(alias / "DRAW01.json") != draw or sha(alias / "draw01.npz") != draw["bank_sha256"]
                    or draw["recoupling"] != job["law"]):
                raise ValueError("Portable Paper 2 terminal alias or law differs")
        score, proof = read(score_path), read(proof_path)
        identity = {"dataset": job["dataset"], "model": model, "seed": 0, "cycle": 10, "readout": arm}
        if (any(proof[k] != value or score[k] != value for k, value in identity.items())
                or proof["domain"] != "decoded_physical_observations"
                or proof["checkpoint_sha256"] != result["checkpoint_sha256"]
                or draw.get("checkpoint_sha256", draw.get("checkpoint")) != result["checkpoint_sha256"]
                or draw["draw"] != 1 or draw["readout"] != arm or draw["seed"] != 0
                or sha(bank_folder / "draw01.npz") != draw["bank_sha256"]
                or proof["bank_sha256"] != draw["bank_sha256"]
                or score["input_identity"] != proof["input_identity"]
                or score["decoded_proof_sha256"] != sha(proof_path)):
            raise ValueError("Paper 2 terminal draw or decoded score proof changed")
    return True


def gpu_slots():
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise RuntimeError("Select accelerator GPU T4 x2 in the Kaggle notebook")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    slots = ["0", "1"] if visible is None else visible.split(",")
    if len(slots) != 2 or len(set(slots)) != 2 or any(not item.strip() for item in slots):
        raise RuntimeError("Could not isolate the two Kaggle devices")
    for pos in range(2):
        if "T4" not in torch.cuda.get_device_name(pos).upper() or torch.cuda.get_device_capability(pos) != (7, 5):
            raise RuntimeError("Both assigned devices must be NVIDIA T4s")
    return [slot.strip() for slot in slots]


def execute(command, env, log, label, hard_stop):
    def forward(stream, output):
        for line in stream:
            output.write(line)
            output.flush()
            print(f"[{label}] {line.rstrip()}", flush=True)

    with log.open("a", encoding="utf-8") as output:
        process = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, errors="replace", start_new_session=True)
        client = Thread(target=forward, args=(process.stdout, output), daemon=True)
        client.start()
        try:
            return process.wait(timeout=max(1, hard_stop - time.time()))
        except subprocess.TimeoutExpired:
            return 75
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            client.join(timeout=10)


def run_lane(paper, slot, python, workspace, work, rows, soft_stop, hard_stop):
    receipts, logs = work / paper / "status", work / paper / "logs"
    receipts.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    results = []
    for job in rows:
        identity = "-".join((job["index"], job["dataset"], job["model"], job.get("law", "historical")))
        status_path = receipts / f"{identity}.json"
        data = {"job": job, "cuda_visible_device": slot, "path": str(output_dir(work, paper, job).relative_to(work))}
        path = work / data["path"]
        if time.time() >= soft_stop:
            if not status_path.exists():
                write(status_path, {**data, "state": "not_started_before_cutoff"})
            break
        label = f"{paper} T4 {slot} {identity}"
        try:
            if complete(path, paper, job):
                data["state"] = "complete"
            else:
                command = [python, "-B", "-u", str(ROOT / paper / "launch.py"), "run", "--index", job["index"],
                           "--workspace", str(workspace), "--work", str(work / paper)]
                if path.exists() and (paper == "paper2" or (path / "REQUEST.json").is_file()):
                    command.append("--resume")
                if paper == "paper1":
                    command += ["--until", str(soft_stop)]
                else:
                    command += ["--minutes", str(max(1, int((soft_stop - time.time()) / 60)))]
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": slot, "PYTHONHASHSEED": "0",
                       "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONDONTWRITEBYTECODE": "1"}
                write(status_path, {**data, "state": "running"})
                print(f"[{label}] starting", flush=True)
                code = execute(command, env, logs / f"{identity}.log", label, hard_stop)
                data["exit_code"] = code
                data["state"] = ("complete" if code == 0 and complete(path, paper, job)
                                 else "partial_deadline" if code == 75 else "failed_or_incomplete")
        except Exception as error:
            data.update(state="failed", error=f"{type(error).__name__}: {error}")
        print(f"[{label}] {data['state']}", flush=True)
        write(status_path, data)
        results.append(data)
        if data["state"] == "partial_deadline":
            break
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper1-python", default=sys.executable)
    parser.add_argument("--paper2-python", default=sys.executable)
    parser.add_argument("--paper1-workspace", type=Path)
    parser.add_argument("--paper2-workspace", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--launch", action="store_true")
    for paper in PAPERS:
        parser.add_argument(f"--{paper}-datasets", nargs="*",
                            help="Select named datasets. Omit for all. Pass an empty list to leave this lane idle.")
    parser.add_argument("--wall-hours", type=float, default=11)
    args = parser.parse_args()
    pythons = (args.paper1_python, args.paper2_python)
    schedule = {paper: jobs(paper, python) for paper, python in zip(PAPERS, pythons, strict=True)}
    try:
        selected = {paper: select_datasets(rows, getattr(args, f"{paper}_datasets"), paper)
                    for paper, rows in schedule.items()}
    except ValueError as error:
        parser.error(str(error))
    if not args.launch:
        print(json.dumps({"b300_parent": B300_PARENT, **selected}, indent=2))
        return
    if not any(selected.values()):
        parser.error("Select at least one dataset before launching")
    if (args.work is None or any(path is None or not path.is_dir()
                                for path in (args.paper1_workspace, args.paper2_workspace))
            or args.wall_hours <= 0.25):
        parser.error("Provide two prepared workspaces, an output root and more than 15 minutes")
    slots = gpu_slots()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".queue.lock").open("a") as launch_lock:
        fcntl.flock(launch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_queues(args, slots, pythons, work, schedule, selected)


def run_queues(args, slots, pythons, work, schedule, selected):
    plan = {"b300_parent": B300_PARENT, "schedule": schedule,
            "launchers": {paper: sha(ROOT / paper / "launch.py") for paper in PAPERS},
            "coordinator_sha256": sha(Path(__file__))}
    manifest = work / "QUEUE_PLAN.json"
    if manifest.exists() and read(manifest) != plan:
        raise ValueError("This output folder was created by a different queue")
    if not manifest.exists():
        write(manifest, plan)
    write(work / "SESSION_SELECTION.json", {paper: [row["index"] for row in rows]
                                           for paper, rows in selected.items()})
    hard_stop = time.time() + args.wall_hours * 3600 - 120
    soft_stop = hard_stop - 300
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {paper: pool.submit(run_lane, paper, slot, python, workspace.resolve(), work,
                                      selected[paper], soft_stop, hard_stop)
                   for paper, slot, python, workspace in zip(
                       PAPERS, slots, pythons, (args.paper1_workspace, args.paper2_workspace), strict=True)}
        for future in futures.values():
            future.result()
    progress = {}
    for paper, rows in schedule.items():
        progress[paper] = {}
        for job in rows:
            key = "-".join((job["index"], job["dataset"], job["model"], job.get("law", "historical")))
            path = work / paper / "status" / f"{key}.json"
            progress[paper][key] = read(path)["state"] if path.exists() else "pending"
    write(work / "QUEUE_STATUS.json", progress)
    for paper, states in progress.items():
        print(f"{paper}: {list(states.values()).count('complete')}/{len(states)} fits verified complete", flush=True)


if __name__ == "__main__":
    main()
