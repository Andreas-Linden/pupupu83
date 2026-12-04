"""Distinguish a committed pilot, full training, and interrupted numerical evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import math

from recoupling_numerics import attempts, summarize

HERE=Path(__file__).resolve().parent
MODE="support_smoothed_exact_step"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_pilot_weights(path, identity, progress):
    import torch
    state=torch.load(path,map_location="cpu",weights_only=True)
    require(state["input_identity"]==identity and state["progress"]==progress,
            "Frozen pilot checkpoint identity or committed progress differs")
    for group in ("weights","ema","optimizer","coupling"):
        stack=[state[group]]
        while stack:
            value=stack.pop()
            if isinstance(value,dict):
                stack.extend(value.values())
            elif isinstance(value,(list,tuple)):
                stack.extend(value)
            elif torch.is_tensor(value) and value.is_floating_point():
                require(bool(torch.isfinite(value).all()),"Nonfinite pilot checkpoint "+group)


def verify(run):
    launch=read(run/"T4_LAUNCH_IDENTITY.json")
    job=launch["job"]
    prior=read(HERE/"PRIOR_FAILURES.json")[job["dataset"]+"/"+job["model"]]
    require(launch["launcher_sha256"]==digest(HERE/"launch.py"),"Launcher identity differs from sealed package")
    require(job["law"]==MODE and job["seed"]==0 and
            launch["source_sha256"]==read(HERE/"INPUT_LOCK.json")["prepared_manifests"]["portable"],
            "Unexpected training identity")
    config=read(run/"CONFIG.json")
    identity=config["input_identity"]
    fixture=config["fixture_only"]
    require(fixture==launch["cpu_check"] and config["dataset"]==job["dataset"] and
            config["model"]==job["model"] and config["seed"]==job["seed"],"Run identity mismatch")
    params=dict(config["config"])
    protocol=params.pop("cycle_protocol")
    require(protocol["recoupling"]==MODE and protocol["smoothing_epsilon"]==.001,"Law mismatch")
    if not fixture:
        require(params==prior["config"] and config["generation_count"]==prior["generation_count"]
                and config["lag"]==prior["lag"],"Training geometry differs from archived run")
    groups=attempts(run/"recoupling_numerics.jsonl")
    complete={}
    interrupted=[]
    for group in groups:
        first,last=group[0],group[-1]
        require(first["input_identity"]==identity,"Different input identity in projection evidence")
        if last["kind"]=="returned":
            stats=summarize(group)
            require(stats["max_relative_marginal_residual"]<=1e-8,"Sinkhorn marginal residual exceeds 1e-8")
            complete[first["phase"]]=(first,stats)
        else:
            interrupted.append(dict(phase=first["phase"],attempt=first["attempt"],
                                    last_event=last["kind"],completed_blocks=sum(e["kind"]=="block" for e in group)))
    progress=read(run/"PROGRESS.json")["phases"] if (run/"PROGRESS.json").is_file() else []
    for i,phase in enumerate(progress):
        require(phase["phase"]==i and math.isfinite(phase["loss"]), "Invalid committed training phase")
        if phase["sinkhorn_iterations"] is not None:
            require(i in complete and complete[i][0]["direction"]==phase["direction"],"Missing projection evidence")
    result=dict(fixture_only=fixture,model=job["model"],dataset=job["dataset"],committed_phases=len(progress),
                interrupted_attempts=interrupted,completed_projection_phases=sorted(complete),
                pilot_status="unreached",training_status="partial")
    marker=run/"PILOT_CHECK.json"
    if marker.is_file():
        rec=read(marker)
        require((rec["dataset"],rec["model"],rec["seed"])==(job["dataset"],job["model"],job["seed"]),
                "Pilot model identity differs")
        require(not fixture and digest(run/"PILOT_CHECKPOINT.pt")==rec["checkpoint_sha256"]
                and rec["input_identity"]==identity and rec["phase"]["phase"]==prior["target_phase"]
                and rec["phase"]["direction"]==prior["target_direction"] and rec["phase"]["cycle"]==prior["target_cycle"],
                "Pilot checkpoint or prior target differs")
        group=next(g for g in groups if g[0]["attempt"]==rec["attempt"])
        target=prior["target_phase"]
        expected_updates=(params["day0"]["steps"] if job["model"]=="seq_ft" else params["steps"])
        require(len(progress)>target and rec["phase"]==progress[target]
                and group[0]["input_identity"]==identity and group[0]["phase"]==target
                and group[0]["cycle"]==prior["target_cycle"] and group[0]["direction"]==prior["target_direction"]
                and rec["phase"]["updates"]==expected_updates
                and sum(p["updates"] for p in progress[:target+1])==rec["updates_through_target"]
                and rec["updates_through_target"]==(target+1)*expected_updates,
                "Pilot receipt does not match the committed archived fit budget and direction")
        check_pilot_weights(run/"PILOT_CHECKPOINT.pt", identity, progress[:target+1])
        stats=summarize(group)
        require(stats["nontrivial_blocks"]>0 and all(rec[k]==v for k,v in stats.items()),"Pilot numerical signature differs")
        status="passed_zero_support" if stats["selected_raw_zeros"] else "passed_finite_only"
        require(rec["status"]==status, "Pilot interpretation differs")
        result["pilot_status"]=status
        result["target_numerics"]=stats
    if (run/"COMPLETE.json").is_file():
        done=read(run/"COMPLETE.json")
        axial=job["model"]=="window_axial"
        cycles=params["cycles"]
        daysteps=0 if axial else 2*params["day0"]["steps"]*params["day0"]["cycles"]
        steps=cycles*params["steps"]*(2 if axial else 1)
        require(done["checkpoint_sha256"]==digest(run/"checkpoint.pt") and done["input_identity"]==identity
                and done["day0_steps"]==daysteps and done["steps"]==steps
                and (fixture or marker.is_file()),"Final checkpoint, budget or pilot receipt mismatch")
        expected_phases=2*cycles if axial else 2*params["day0"]["cycles"]+cycles
        require(len(progress)==expected_phases and
                len(complete)==(expected_phases if axial else 2*params["day0"]["cycles"]),
                "Final cycles or projection coverage incomplete")
        for cycle in range(1,cycles+1):
            cp=digest(run/f"cycle_{cycle:02d}.pt")
            for arm in ("noise_on","continuous_mean_categorical_sample"):
                folder=run/"cycles"/f"cycle_{cycle:02d}"/arm
                draw=read(folder/"DRAW01.json");scores=read(folder/"SCORES.json")
                require(draw["bank_sha256"]==digest(folder/"draw01.npz") and draw["checkpoint_sha256"]==cp
                        and draw["input_identity"]==identity and draw["recoupling"]==MODE
                        and scores["readout"]==arm and scores["cycle"]==cycle,"Cycle readout receipt mismatch")
        result["training_status"]="fixture_complete" if fixture else "full_training_complete"
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--require",choices=("pilot","full","fixture"))
    opt=p.parse_args()
    res=verify(opt.run)
    print(json.dumps(res,indent=2))
    if opt.require=="pilot" and res["pilot_status"]=="unreached":raise SystemExit(1)
    if opt.require=="full" and res["training_status"]!="full_training_complete":raise SystemExit(1)
    if opt.require=="fixture" and res["training_status"]!="fixture_complete":raise SystemExit(1)
