"""Stop a separate diagnostic run after its first native fit and projection."""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import torch

from historical_observation import atomic_json

class ProbeFinished(Exception):
    pass

@contextmanager
def track(trainer, canonical, out, cfg, train_rows):
    device=torch.device(cfg.device)
    hardware = device.type=="cuda"
    if hardware:
        torch.cuda.reset_peak_memory_stats(device)
    def memory():
        if not hardware:
            return {"device":"cpu_fixture"}
        torch.cuda.synchronize(device)
        free,total=torch.cuda.mem_get_info(device)
        return dict(device=torch.cuda.get_device_name(device),free_bytes=free,total_bytes=total,
                    allocated_bytes=torch.cuda.memory_allocated(device),reserved_bytes=torch.cuda.memory_reserved(device),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    state=dict(status="running",fixture_only=not hardware,expected_train_rows=train_rows,
               optimizer_batch=cfg.batch_size,projection_block_size=cfg.projection_block_size,
               forward_fit_budget_before_projection=cfg.steps_per_direction,milestones={})
    marker=out/"PROBE.json"
    atomic_json(marker,state)
    write=trainer.atomic_write
    project=canonical.project_blocks
    def progress(path, writer):
        result=write(path,writer)
        if Path(path).name=="progress.json":
            event=json.loads(Path(path).read_text())
            if event["direction"]=="forward" and event["step"] in (1,cfg.steps_per_direction):
                key=f"forward_optimizer_ema_update_{event['step']}"
                state["milestones"][key]=dict(progress=event,memory=memory())
                atomic_json(marker,state)
        return result
    def projected(*a,**kw):
        stats=project(*a,**kw)
        blocks=[b["units"] for b in stats["blocks"]]
        if (stats["direction"]!="forward" or not stats["coverage_valid"] or sum(blocks)!=train_rows or
                f"forward_optimizer_ema_update_{cfg.steps_per_direction}" not in state["milestones"]):
            raise RuntimeError("Probe missed the requested full-fit/projection milestone")
        state["milestones"]["forward_projection"]=dict(rows=sum(blocks),blocks=blocks,memory=memory())
        state["status"]="passed"
        atomic_json(marker,state)
        raise ProbeFinished()
    try:
        with patch.object(trainer,"atomic_write",progress),patch.object(canonical,"project_blocks",projected):
            yield
    except ProbeFinished:
        raise
    except Exception as exc:
        state.update(status="failed",error_type=type(exc).__name__,reason=str(exc))
        # Avoid any additional GPU allocation after a CUDA exception.
        atomic_json(marker,state)
        raise
