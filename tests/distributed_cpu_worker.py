"""Two real Gloo ranks: detached two-optimizer DDP equals a global-batch reference."""
import copy
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, GradientAccumulationPlugin
from training.vpp2_focus.lora import LoRALinear
from training.vpp2_adapt.distributed_utils import (LossModule, backward_micro, local_indices,
    cpu_tree, rng_state, restore_rng, validate_resume)


def make_model():
    torch.manual_seed(17)
    model = nn.Module()
    model.video = LoRALinear(nn.Linear(4, 4), rank=2, alpha=2)
    model.action = nn.Linear(4, 2)
    model.proprio = nn.Linear(2, 4)
    # Exercise DDP unused-parameter discovery without freezing part of the action module.
    model.action.unused = nn.Parameter(torch.ones(1))
    return model


def groups(model):
    return [model.video.lora_A, model.video.lora_B], list(model.action.parameters()) + list(model.proprio.parameters())


def losses(model):
    def video(batch): return (checkpoint(model.video, batch['x'], use_reentrant=False) - batch['v']).square().mean()
    def action(batch): return (model.action(model.video(batch['x']).detach() + model.proprio(batch['s'])) - batch['a']).square().mean()
    return video, action


def optimization(model):
    vp, ap = groups(model)
    opts = [torch.optim.AdamW(vp, lr=.01, betas=(.9,.999), foreach=True),
            torch.optim.AdamW(ap, lr=.02, betas=(.9,.95), foreach=True)]
    sched = [torch.optim.lr_scheduler.LambdaLR(o, lambda step: (step+1)/10) for o in opts]
    return opts, sched


def wrapped(model, accelerator, saved=None):
    vp, ap = groups(model); vf, af = losses(model)
    opts, sched = optimization(model)
    if saved:
        for o,s in zip(opts,saved['optimizers']): o.load_state_dict(s)
        for o,s in zip(sched,saved['schedulers']): o.load_state_dict(s)
    vm, am, ov, oa = accelerator.prepare(LossModule(vp, vf), LossModule(ap, af), *opts)
    return vm, am, [ov,oa], sched


def assert_parameters(left, right):
    for a,b in zip(left.parameters(),right.parameters()): torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-5)


def main():
    torch.set_num_threads(1)
    acc = Accelerator(cpu=True, gradient_accumulation_plugin=GradientAccumulationPlugin(num_steps=4,sync_with_dataloader=False),
                      kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True, broadcast_buffers=False,gradient_as_bucket_view=True)])
    assert acc.num_processes == 2
    model = make_model(); reference = copy.deepcopy(model)
    frozen = model.video.base.weight.detach().clone()
    train = wrapped(model,acc); ref_opts,ref_sched = optimization(reference)
    torch.manual_seed(111)
    data = dict(x=torch.randn(24,4), s=torch.randn(24,2), v=torch.randn(24,4), a=torch.randn(24,2))
    order = list(range(24))
    def step(model, train, step_index, with_reference):
        vm,am,opts,schedulers = train; vp,ap = groups(model)
        for o in opts: o.zero_grad(set_to_none=True)
        if with_reference:
            for o in ref_opts: o.zero_grad(set_to_none=True)
            b = {k:v[step_index*8:(step_index+1)*8] for k,v in data.items()}
            vf,af = losses(reference); vf(b).backward(); af(b).backward()
        updates=0
        for k in range(4):
            ids=local_indices(order,step_index,k,1,2,acc.process_index,8)
            batch={name:value[ids] for name,value in data.items()}
            with acc.accumulate(vm,am):
                backward_micro(acc,vm,am,batch,vp)
                if acc.sync_gradients:
                    if with_reference:
                        # Comparing gradients (not just Adam updates) catches double loss scaling.
                        for group, expected in zip((vp,ap),groups(reference)):
                            for p,q in zip(group,expected):
                                assert (p.grad is None)==(q.grad is None)
                                if p.grad is not None: torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=2e-5)
                    for group in (vp,ap): acc.clip_grad_norm_(group,1.)
                    for o in opts: o.step()
                    for s in schedulers: s.step()
                    updates+=1
        assert updates==1
        if with_reference:
            for group in groups(reference): torch.nn.utils.clip_grad_norm_(group,1.)
            for o in ref_opts: o.step()
            for s in ref_sched: s.step()
            assert_parameters(model,reference)
            assert [o.param_groups[0]['lr'] for o in opts]==[o.param_groups[0]['lr'] for o in ref_opts]
        assert torch.equal(model.video.base.weight,frozen) and model.video.base.weight.grad is None
    step(model,train,0,True);step(model,train,1,True)
    output=Path(sys.argv[1]);output.mkdir(exist_ok=True)
    recipe=dict(world_size=2,micro=1,global_batch=8)
    states=[None,None];dist.all_gather_object(states,rng_state(acc.device))
    if acc.is_main_process:
        torch.save(dict(distributed_format='gazewam_accelerate_v1',recipe=recipe,rank_rng=states,
            model=cpu_tree(model.state_dict()),optimizers=[cpu_tree(o.state_dict()) for o in train[2]],
            schedulers=[s.state_dict() for s in train[3]]),output/'resume.pt')
    acc.wait_for_everyone()
    step(model,train,2,True)
    saved=torch.load(output/'resume.pt',weights_only=False)
    validate_resume(saved,recipe)
    resumed=make_model();resumed.load_state_dict(saved['model']);resumed_train=wrapped(resumed,acc,saved)
    restore_rng(saved['rank_rng'][acc.process_index],acc.device)
    step(resumed,resumed_train,2,False)
    assert_parameters(resumed,model)
    assert [s.state_dict() for s in resumed_train[3]]==[s.state_dict() for s in train[3]]
    if acc.is_main_process:
        (output/'passed.json').write_text(json.dumps(dict(passed=True,world_size=2,global_batch=8,micro=1,
           accumulation=4,steps=3,gradient_matches_global_reference=True,resume_matches_continuous=True)))
        print('CPU_DISTRIBUTED_REFERENCE_AND_RESUME_PASSED',flush=True)
    acc.wait_for_everyone();acc.end_training()


if __name__=='__main__':main()
