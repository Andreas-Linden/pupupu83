"""Independently compare native and row-wise categorical operators on CPU."""
import argparse
from pathlib import Path
from unittest.mock import patch
import json

import torch

from ctmc_rows import memory_ops
from launch import init_source

def validate(workspace):
    init_source(workspace)
    from nier_ipmf import recoupling as model, full_grid
    canonical=full_grid.canonical
    torch.set_num_threads(2)
    torch.manual_seed(31)
    sizes=[1,4,670,695,716]
    bridges=model.CategoricalBridges(sizes,1.0,torch.device("cpu"))
    def sample_states(n):
        return torch.stack([torch.randint(s,(n,)) for s in sizes],dim=1)
    n=16
    x,y=sample_states(n),sample_states(n)
    logits=[torch.randn(n,s,requires_grad=True) for s in sizes]
    def losses(t):
        value=canonical._categorical_subset_loss(bridges,x,y,logits,t,step_size=1/16,duration=1.)
        return value.detach(),torch.autograd.grad(value,logits)
    result=[]
    for t in (torch.arange(n)/16,torch.zeros(n),torch.full((n,),15/16)):
        state=torch.get_rng_state()
        baseline=bridges.sample_bridge_marginal(x,y,t,duration=1.)
        state_after=torch.get_rng_state()
        lv,gr=losses(t)
        torch.set_rng_state(state)
        with memory_ops(model,canonical):
            actual=bridges.sample_bridge_marginal(x,y,t,duration=1.)
            assert torch.equal(actual,baseline) and torch.equal(state_after,torch.get_rng_state())
            av,ag=losses(t)
        torch.testing.assert_close(lv,av,atol=2e-6,rtol=2e-6)
        for a,b in zip(gr,ag,strict=True):
            torch.testing.assert_close(a,b,atol=3e-7,rtol=3e-5)
        result.append(dict(loss_abs=float((lv-av).abs()),max_logit_gradient_abs=max(float((a-b).abs().max()) for a,b in zip(gr,ag))))
    # Exercise exact production batch and same three large heads; prohibit every
    # large dense-kernel call for both forward sampling and differentiating loss.
    n=1024
    x,y=sample_states(n),sample_states(n)
    t=torch.randint(16,(n,))/16
    logits=[torch.randn(n,s,requires_grad=True) for s in sizes]
    old=model.CategoricalBridge.kernel_vec
    def guard(bridge,times):
        if bridge.S>32:
            raise AssertionError("Dense high-cardinality kernel was called")
        return old(bridge,times)
    with memory_ops(model,canonical),patch.object(model.CategoricalBridge,"kernel_vec",guard):
        c=bridges.sample_bridge_marginal(x,y,t,duration=1.)
        v,g=losses(t)
        assert all(torch.isfinite(a).all() for a in [v,*g])
        assert all(((c[:,j]>=0)&(c[:,j]<s)).all() for j,s in enumerate(sizes))
    return dict(cards=sizes,parity_trials=result,small_batch=16,stress_batch=1024,
                stress_loss=float(v),large_dense_kernel_calls=0,sample_and_rng_bitwise_equal=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",required=True,type=Path)
    print(json.dumps(validate(p.parse_args().workspace.resolve()),indent=2))
