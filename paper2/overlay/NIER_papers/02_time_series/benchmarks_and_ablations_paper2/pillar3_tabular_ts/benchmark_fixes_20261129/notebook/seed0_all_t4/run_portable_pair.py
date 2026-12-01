"""One fixed seed-0 model recipe per Kaggle session, one recoupling law per T4."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

from queue_seed0 import HERE, gpu_slots, observed_execute
from queue_pack1 import INPUTS, UPSTREAM, PACK, validate_workspace, write

LAWS = ("historical", "exact_step_matched")
DATASETS = ("airbnb", "bike_w7", "energy_w24", "etth1_w24", "metro_w24")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--model", choices=("window_axial", "seq_ft"), required=True)
    parser.add_argument("--hours", type=float, default=11.5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--launch", action="store_true")
    mode.add_argument("--fixture", action="store_true")
    args = parser.parse_args()
    root, out = args.workspace.resolve(), args.out.resolve()
    if out.exists() or out.is_relative_to(root) or not .15 < args.hours < 12:
        parser.error("Use a fresh output directory and a Kaggle session budget below 12h")
    validate_workspace(root)
    from preflight_seed0 import verify_inputs
    write(out / "DATA_PREFLIGHT.json", verify_inputs(root))
    data = root / INPUTS
    driver = root / HERE / "train_portable_cycles.py"
    deadline = time.time() + args.hours * 3600
    template = [
        sys.executable, "-B", "-u", str(driver), "--disb-source", str(root / UPSTREAM),
        "--data-root", str(data), "--sources-json", str(data / "sources.json"),
        "--dataset", args.dataset, "--model", args.model, "--seed", "0", "--until", str(deadline-300),
    ]
    if args.dataset == "metro_w24":
        template += ["--metro-source", str(root / PACK / "02_metro_zero_inflated")]
    if args.fixture:
        template.append("--fixture")
    plan = {"dataset":args.dataset,"model":args.model,"seed":0,"cycles":10,
            "main_updates_per_direction":5000 if args.model=="window_axial" else 10000,
            "paired_laws":list(LAWS),"launch":args.launch,"fixture_only":args.fixture,
            "convergence_cycles":list(range(1,10)),"terminal_cycle":10}
    write(out / "PAIR_PLAN.json", plan)
    if not (args.launch or args.fixture):
        print(json.dumps(plan, indent=2), flush=True)
        return
    if args.launch:
        sys.path.insert(0, str(root / HERE / "offline_packages"))
        sys.path.insert(0, str(root / PACK.parent / "matched_local_baselines"))
        from baselines.tabdit import author_scorers
        with author_scorers():
            pass
    devices = gpu_slots() if args.launch else [(None, "CPU fixture")] * 2

    def run(law, slot, device):
        import os
        lane = out / law
        lane.mkdir()
        result = lane / "run"
        env = {**os.environ,"PYTHONDONTWRITEBYTECODE":"1","PYTHONHASHSEED":"0",
               "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
               "NUMEXPR_NUM_THREADS":"1","MPLCONFIGDIR":str(lane / ".mpl"),
               "PYTHONPATH":str(root / HERE / "offline_packages")}
        if slot is not None:
            env["CUDA_VISIBLE_DEVICES"] = slot
        cmd = [*template, "--out", str(result), "--recoupling", law]
        info = {**plan, "law":law,"accelerator":device,"slot":slot,"status":"running"}
        write(lane / "STATUS.json", info)
        print(f"{args.dataset}/{args.model} {law} starting on {device} slot {slot}",flush=True)
        code = observed_execute(cmd,out=lane,env=env,log=lane/"worker.log",
                                deadline=deadline-120,job=f"{args.dataset}/{args.model}/{law}")
        if code == 0:
            completion = json.loads((result/"COMPLETE.json").read_text())
            config = json.loads((result/"CONFIG.json").read_text())["config"]
            assert config["cycle_protocol"]["recoupling"] == law
            assert completion["fixture_only"] == args.fixture
            if not args.fixture:
                assert config["cycles"] == 10 and completion["steps"] == 100_000
            info["completion"] = completion
        info.update(return_code=code,status="complete" if code==0 else "deadline" if code==75 else "failed")
        write(lane/"STATUS.json",info)
        return info

    with ThreadPoolExecutor(max_workers=2 if args.launch else 1) as pool:
        futures = {law:pool.submit(run,law,*dev) for law,dev in zip(LAWS,devices,strict=True)}
        results = {law:future.result() for law,future in futures.items()}
    write(out / "PAIR_STATUS.json",results)
    if any(item["status"]!="complete" for item in results.values()):
        raise RuntimeError("One or more selected workers did not finish")

    comparable=[]
    for law in LAWS:
        config=json.loads((out/law/"run/CONFIG.json").read_text())
        config.pop("input_identity")
        observed_law=config["config"]["cycle_protocol"].pop("recoupling")
        if observed_law!=law:
            raise ValueError(f"Unexpected recoupling identity for {law}")
        comparable.append(config)
    if comparable[0]!=comparable[1]:
        raise ValueError("Matched runs differ outside the recoupling identity")
    write(out/"PAIR_MATCHING.json",{"all_nonlaw_config_fields_byte_equivalent":True,
                                   "fixture_only":args.fixture})


if __name__ == "__main__":
    main()
