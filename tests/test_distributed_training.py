import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
try:
    import torch
    import accelerate
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Use the policy environment with Accelerate')
class DistributedMechanicsTests(unittest.TestCase):
    def test_global_batch_shards(self):
        from training.vpp2_adapt.distributed_utils import accumulation_steps, local_indices
        order=list(range(64))
        for world,micro in ((1,1),(1,4),(2,1),(2,2),(2,4),(2,8)):
            acc=accumulation_steps(16,micro,world)
            indices=[i for k in range(acc) for rank in range(world) for i in local_indices(order,1,k,micro,world,rank,16)]
            self.assertEqual(indices,list(range(16,32)))
        for args in ((16,3,2),(16,16,2),(0,1,1),(16,0,2)):
            with self.assertRaises(ValueError):accumulation_steps(*args)

    def test_gpu_selection_respects_parent_mask(self):
        from training.vpp2_adapt.launch_distributed import resolve_gpus
        self.assertEqual(resolve_gpus('0,1','GPU-a,GPU-b'),'GPU-a,GPU-b')
        self.assertEqual(resolve_gpus('1','3,5'),'5')
        with self.assertRaises(ValueError):resolve_gpus('0,1','3')
        with self.assertRaises(ValueError):resolve_gpus('0,0',None)

    def test_recommend_fastest_safe_not_largest(self):
        from training.vpp2_adapt.probe_batch import evaluate_candidate, choose_candidate
        summary=dict(status='passed',mode='capacity_only',recipe=dict(world_size=1),steps_this_run=3,samples_per_second=2.,median_seconds_after_first=8.,
                     rank_results=[dict(rank=0,optimizer_updates=dict(video_lora=3,action_full=3),peak_reserved_gib=100.,minimum_free_gib=35.,total_gib=140.)])
        self.assertEqual(evaluate_candidate(summary,.85,8)['status'],'safe')
        summary['rank_results'][0]['minimum_free_gib']=10.
        self.assertEqual(evaluate_candidate(summary,.85,8)['status'],'insufficient_headroom')
        rows=[dict(micro=2,status='safe',samples_per_second=3.),dict(micro=4,status='safe',samples_per_second=2.),
              dict(micro=8,status='insufficient_headroom',samples_per_second=4.)]
        self.assertEqual(choose_candidate(rows)['micro'],2)

    def test_failures_are_not_all_classified_as_oom(self):
        from training.vpp2_adapt.probe_batch import child_failure
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)
            self.assertEqual(child_failure(p,137)[0],'failed')
            (p/'rank_0_failure.json').write_text(json.dumps(dict(status='cuda_oom')))
            self.assertEqual(child_failure(p,1)[0],'cuda_oom')

    def test_resume_rejects_changed_geometry(self):
        from training.vpp2_adapt.distributed_utils import validate_resume
        recipe=dict(world_size=2,micro=1,global_batch=16)
        payload=dict(distributed_format='gazewam_accelerate_v1',recipe=recipe,rank_rng=[{},{}])
        validate_resume(payload,recipe)
        with self.assertRaisesRegex(ValueError,'micro'):validate_resume(payload,{**recipe,'micro':2})
        with self.assertRaises(ValueError):validate_resume({},recipe)

    def test_two_process_gradient_and_resume(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix='distributed-test-') as t:
            env={**os.environ,'CUDA_VISIBLE_DEVICES':'','ACCELERATE_USE_CPU':'true','OMP_NUM_THREADS':'1',
                 'MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONPATH':str(root)+os.pathsep+os.environ.get('PYTHONPATH','')}
            for key in ('RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT'):
                env.pop(key,None)
            result=subprocess.run([sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=2',
                                   str(root/'tests/distributed_cpu_worker.py'),t],cwd=root,env=env,
                                  stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
            self.assertEqual(result.returncode,0,result.stdout)
            self.assertTrue(json.loads((Path(t)/'passed.json').read_text())['resume_matches_continuous'])


if __name__=='__main__':unittest.main()
