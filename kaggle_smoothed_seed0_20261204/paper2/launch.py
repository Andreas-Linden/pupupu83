"""Retry a failed Paper 2 seed-0 fit with support-smoothed recoupling on Kaggle T4."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from prepare import HERE, LOCK, NATIVE, PACK, PORTABLE, SERIES, hash_file


def inventory():
    return [dict(row, seed=seed, law=law) for row in json.loads((HERE/"RUN_MATRIX.json").read_text())["sessions"]
            for seed in (0,) for law in row["laws"]]


def config_path(row, work, batch, block):
    return work / row["dataset"] / row["model"] / f"seed{row['seed']}" / f"batch{batch}_block{block}"


def build(row, workspace, work, batch, block, cpu_check, minutes, resume):
    native = row["native_runner"]
    seq = row["model"]=="seq_ft"
    frozen = native and seq
    if frozen and block is not None:
        raise ValueError("Frozen Rossmann SeqFT has no fitted recoupling block to change")
    batch_label=batch if batch is not None else row["batch"]
    block_label="none" if frozen else block if block is not None else row["block_cap"]
    output_parent=config_path(row,work,batch_label,block_label)
    out=(output_parent/"cpu_check" if cpu_check else output_parent)/row["law"]
    root=workspace/("rossmann" if native else "portable")
    seal=root/"BUNDLE_SHA256.json"
    if hash_file(seal) != LOCK["prepared_manifests"][root.name]:
        raise ValueError("Prepared source seal changed")
    for member, expected in json.loads(seal.read_text()).items():
        path = root / member
        if path.resolve() != path or hash_file(path) != expected:
            raise ValueError(f"Prepared source member changed: {member}")
    path=root/(f"{NATIVE}/train_rossmann_lag7.py" if frozen
               else f"{NATIVE}/train_rossmann_conditional.py" if native
               else f"{PORTABLE}/train_portable_cycles.py")
    cmd=[sys.executable,"-B","-u",str(path),"--seed",str(row["seed"]),"--out",str(out)]
    if not frozen:
        cmd+=["--recoupling",row["law"]]
    if batch is not None:
        cmd+=["--batch",str(batch)]
    if block is not None:
        cmd+=["--block",str(block)]
    if native:
        cmd += ["--preflight" if cpu_check else "--run","--max-hours",str(minutes/60)]
        if not frozen:
            cmd+=["--arm","unconditional"]
    else:
        src=root/SERIES/"disb-temporal"
        inputs=src/"outputs/kaggle_seed0_20261129/inputs"
        cmd+=["--disb-source",str(src),"--data-root",str(inputs),"--sources-json",str(inputs/"sources.json"),
              "--dataset",row["dataset"],"--model",row["model"],"--until",str(time.time()+60*minutes)]
        if row["dataset"]=="metro_w24":
            cmd+=["--metro-source",str(root/PACK/"02_metro_zero_inflated")]
        if cpu_check:
            cmd.append("--fixture")
        if resume:
            cmd.append("--resume")
    return root, out, output_parent, cmd


def hardware():
    from importlib.metadata import version
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError("Allocate exactly one visible NVIDIA T4 to each training process")
    name=torch.cuda.get_device_name(0)
    capability=torch.cuda.get_device_capability(0)
    if "T4" not in name.upper() or capability!=(7,5):
        raise RuntimeError(f"A CUDA-capable T4 is required, found {name} and {capability}")
    for dtype in (torch.float32,torch.float16):
        probe=torch.ones((16,16),device="cuda",dtype=dtype)
        if (probe@probe)[0,0].item()!=16.0:
            raise RuntimeError(f"Device precision check failed: {dtype}")
    return {"gpu": name, "capability": list(capability), "torch": torch.__version__, "cuda": torch.version.cuda,
            "versions": {key: version(key) for key in ("numpy", "pandas", "scipy", "scikit-learn",
                                                       "pyarrow", "xgboost", "catboost")}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    sub.add_parser("list",help="Emit all scheduled fits and stable Kaggle queue indices")
    run=sub.add_parser("run")
    run.add_argument("--index",required=True,type=int)
    run.add_argument("--workspace",type=Path,required=True)
    run.add_argument("--work",type=Path,required=True)
    run.set_defaults(batch=None, block=None)
    run.add_argument("--threads",type=int,default=2)
    run.add_argument("--minutes",type=int,default=680)
    run.add_argument("--dry-run",action="store_true")
    run.add_argument("--cpu-check",action="store_true")
    run.add_argument("--resume",action="store_true")
    run.add_argument("--probe",action="store_true",help="Stop just after the archived failing production phase commits")
    args=parser.parse_args()
    jobs=inventory()
    if args.action=="list":
        fields=("index","dataset","model","seed","law","main_updates")
        writer=csv.writer(sys.stdout,delimiter="\t",lineterminator="\n")
        writer.writerow(fields)
        for i,row in enumerate(jobs):
            writer.writerow((i,row["dataset"],row["model"],row["seed"],row["law"],row["main_optimizer_updates"]))
        return
    if not 0<=args.index<len(jobs) or min(args.threads,args.minutes)<1 or any(
        item is not None and item<1 for item in (args.batch,args.block)):
        parser.error("Use a valid index and positive workload and thread options")
    if args.probe and args.cpu_check:
        parser.error("--probe uses the archived full T4 geometry")
    row=jobs[args.index]
    workspace,work=args.workspace.resolve(),args.work.resolve()
    if work.is_relative_to(workspace):
        parser.error("Work must be outside the sealed source")
    root,out,parent,cmd=build(row,workspace,work,args.batch,args.block,args.cpu_check,args.minutes,args.resume)
    if args.dry_run:
        print(json.dumps({"job":row,"command":cmd,"output":str(out)},indent=2))
        return
    accelerator={} if args.cpu_check else hardware()
    if out.exists() and not args.resume:
        raise FileExistsError(f"Use --resume only with the same sealed source and configuration: {out}")
    parent.mkdir(parents=True,exist_ok=True)
    out.mkdir(parents=True,exist_ok=True)
    setting={"job":row,"batch_override":args.batch,"block_override":args.block,
             "source_sha256":hash_file(root/"BUNDLE_SHA256.json"),
             "launcher_sha256":hash_file(Path(__file__)), "cpu_check":args.cpu_check, "accelerator":accelerator}
    env={**os.environ,"PYTHONDONTWRITEBYTECODE":"1","PYTHONHASHSEED":"0",
         "DISB_P2_PILOT_PHASE":"4" if (row["dataset"], row["model"])==("metro_w24","seq_ft") else "0",
         "DISB_P2_STOP_AFTER_MILESTONE":"1" if args.probe else "0",
         "CUBLAS_WORKSPACE_CONFIG":":4096:8","OMP_NUM_THREADS":str(args.threads),
         "MKL_NUM_THREADS":str(args.threads),"OPENBLAS_NUM_THREADS":str(args.threads),
         "MPLCONFIGDIR":str(out/".mpl"),
         "DISB_ROSSMANN_WORKSPACE":str(root),"DISB_ROSSMANN_RUNTIME_CACHE":str(out/".rossmann_runtime"),
         "DISB_ROSSMANN_SEALED_WORKSPACE":"1","DISB_ROSSMANN_BUNDLE_SHA256":setting["source_sha256"],
         "DISB_PAPER2_OUTPUT_PARENT":str(parent),
         "PYTHONPATH":str(root/(NATIVE if row["native_runner"] else PORTABLE)/"offline_packages")}
    with (out/".launch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt=out/"T4_LAUNCH_IDENTITY.json"
        if receipt.exists():
            if json.loads(receipt.read_text())!=setting:
                raise ValueError("Existing job identity differs")
        else:
            pending=out/".T4_LAUNCH_IDENTITY.tmp"
            pending.write_text(json.dumps(setting,indent=2)+"\n")
            pending.replace(receipt)
        if args.probe and args.resume and (out/"PILOT_CHECK.json").is_file():
            from verify import verify
            if verify(out)["pilot_status"] not in ("passed_zero_support","passed_finite_only"):
                raise ValueError("Cannot reuse the existing pilot")
            return
        print(json.dumps({"identity":setting,"accelerator":accelerator},indent=2),flush=True)
        code=subprocess.run(cmd,env=env,check=False).returncode
        if code==0 and args.probe:
            from verify import verify
            result=verify(out)
            if result["pilot_status"] not in ("passed_zero_support","passed_finite_only"):
                raise RuntimeError("Training returned before a verified pilot milestone")
            print(json.dumps(result),flush=True)
        raise SystemExit(code)


if __name__=="__main__":
    main()
