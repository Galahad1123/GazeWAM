import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from training.vpp2_adapt import evaluate_checkpoints as queue


def result(successes):
    rows = {(t, e): dict(task_id=t, episode=e, seed=42+t*50+e, init_sha256=f'task-{t}',
                        success=t*20+e in successes, mode='evaluation', wrist_mode='black',
                        steps=100 if t*20+e in successes else 700, infer_seconds=[1.], policy_seconds=[.9])
            for t in range(10) for e in range(20)}
    return dict(rows=rows, summary=dict(success_rate=len(successes)/200),
                manifest=dict(protocol={'max_control_steps': 700}, tasks='0,1,2,3,4,5,6,7,8,9'))


class CheckpointEvaluationTests(unittest.TestCase):
    def test_paired_identity_and_discordance(self):
        a, b = result(set(range(41))), result(set(range(20)) | set(range(41,61)))
        stats = queue.paired(a,b)
        self.assertEqual([stats[k] for k in ('both_success','left_only','right_only','both_failure')], [20,21,20,139])
        self.assertEqual(stats['mcnemar_exact_two_sided_p'],1.)
        b['rows'][0,0]['seed'] += 1
        with self.assertRaisesRegex(ValueError,'identity'):
            queue.paired(a,b)

    def test_stop_only_with_clear_monotonic_improvement_in_both_variants(self):
        data = {s:{v:result(set(range(n))) for v in 'AB'} for s,n in [(1400,20),(1700,40),(1900,60)]}
        self.assertTrue(queue.stopping_decision(data)['skip_1000'])
        data[1400]['B'] = result(set(range(59)))
        self.assertFalse(queue.stopping_decision(data)['skip_1000'])
        data[1400]['B'] = result(set(range(80)))
        self.assertFalse(queue.stopping_decision(data)['skip_1000'])
        del data[1400]
        self.assertFalse(queue.stopping_decision(data)['skip_1000'])

    def test_small_or_unpaired_advantage_does_not_stop(self):
        data={s:{v:result(set(range(n))) for v in 'AB'} for s,n in [(1400,39),(1700,40),(1900,41)]}
        self.assertFalse(queue.stopping_decision(data)['skip_1000'])
        data={s:{v:result(set(range(n))) for v in 'AB'} for s,n in [(1400,40),(1700,45),(1900,50)]}
        # Ten net wins, but many opposite outcomes: insufficient paired evidence.
        for v in 'AB': data[1900][v]=result(set(range(40,90)))
        self.assertFalse(queue.stopping_decision(data)['skip_1000'])

    def test_real_parallel_children_get_distinct_ports_and_gpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for v in 'AB':
                fixture=root/f'fixture_{v}';fixture.mkdir()
                r=result(set(range(40)))
                metadata=dict(variant=v,step=1700)
                summary=dict(metadata=metadata,smoke=False,episodes=200,episodes_per_task=20,successes=40,success_rate=.2)
                manifest=dict(**r['manifest'],server=metadata,episodes=20,smoke_chunks=None)
                queue.write(fixture/'adapt_summary.json',summary)
                queue.write(fixture/'manifest.json',manifest)
                for (t,e),row in r['rows'].items():queue.write(fixture/f'task{t:02d}_episode{e:02d}.json',row)
            worker=root/'worker.py'
            worker.write_text('''import argparse,json,os,pathlib,shutil,socket,time
p=argparse.ArgumentParser();p.add_argument('--output');p.add_argument('--port',type=int);a,_=p.parse_known_args()
d=pathlib.Path(a.output);root=d.parent.parent;v=d.name[-1]
s=socket.socket();s.bind(('127.0.0.1',a.port));s.listen()
(root/(v+'.started')).write_text(json.dumps({'port':a.port,'cuda':os.environ['CUDA_VISIBLE_DEVICES'],'egl':os.environ['MUJOCO_EGL_DEVICE_ID']}))
deadline=time.monotonic()+10
while not all((root/(v+'.started')).exists() for v in 'AB'):
 if time.monotonic()>deadline:raise RuntimeError('Other worker was not started concurrently')
 time.sleep(.02)
shutil.copytree(root/('fixture_'+v),d,dirs_exist_ok=True)
''')
            popen=subprocess.Popen
            def fake_evaluator(cmd,**kwargs):
                return popen([sys.executable,str(worker),*cmd[3:]],**kwargs)
            with patch.object(queue.subprocess,'Popen',side_effect=fake_evaluator), patch.dict(sys.modules,{'training.vpp2_adapt.summarize':types.SimpleNamespace(summarize=lambda _:None)}):
                completed=queue.run_stage(root,dict(train_root=str(root),episodes=20,devices=['0','1']),1700)
            self.assertEqual(completed['A']['summary']['episodes'],200)
            records={v:queue.read(root/(v+'.started')) for v in 'AB'}
            self.assertNotEqual(records['A']['port'],records['B']['port'])
            self.assertEqual([records[v]['cuda'] for v in 'AB'],['0','1'])
            self.assertEqual([records[v]['egl'] for v in 'AB'],['0','1'])

    def test_failed_variant_stops_peer_and_does_not_report_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); children=[]; popen=subprocess.Popen
            def failing_evaluator(cmd,**kwargs):
                # The other job must be cleaned up even when it is still alive.
                program='import sys; sys.exit(7)' if not children else 'import time; time.sleep(60)'
                child=popen([sys.executable,'-c',program],**kwargs)
                children.append(child)
                return child
            with patch.object(queue.subprocess,'Popen',side_effect=failing_evaluator):
                with self.assertRaisesRegex(RuntimeError,'failed'):
                    queue.run_stage(root,dict(train_root=str(root),episodes=20,devices=['0','1']),1700)
            self.assertTrue(all(p.poll() is not None for p in children))
            self.assertFalse((root/'step_001700/comparison.json').exists())


if __name__=='__main__':unittest.main()
