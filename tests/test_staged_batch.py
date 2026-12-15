import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from training.vpp2_staged.probe_batch import candidates, command, evaluate, sweep
from training.vpp2_adapt.probe_batch import choose_candidate


def summary(micro=1, stage='action', world=4, batch=32):
    groups = {'action_full': 3} if stage == 'action' else {'video_lora': 3, 'roi_head': 3}
    return dict(status='passed', mode='capacity_only', steps_this_run=3,
                recipe=dict(stage=stage, variant='B', micro=micro, world_size=world,
                            global_batch=batch, capacity_roi='full-focus' if stage == 'action' else 'predicted'),
                samples_per_second=8. / micro, median_seconds_after_first=batch * micro / 8.,
                rank_results=[dict(rank=i, optimizer_updates=groups, peak_allocated_gib=60.,
                    peak_reserved_gib=62., minimum_free_gib_after_step=17., total_gib=80., gpu='test') for i in range(world)])


class StagedBatchTests(unittest.TestCase):
    def test_candidate_geometry_for_h100_and_h200(self):
        self.assertEqual(candidates(64, 4), [1, 2, 4, 8, 16])
        self.assertEqual(candidates(32, 4), [1, 2, 4, 8])
        self.assertEqual(candidates(64, 8), [1, 2, 4, 8])
        self.assertEqual(candidates(32, 8), [1, 2, 4])
        with self.assertRaises(ValueError): candidates(64, 3)
        with self.assertRaises(ValueError): candidates(64, 4, [0, 2])

    def test_requires_every_rank_and_real_optimizer_updates(self):
        report = summary()
        self.assertEqual(evaluate(report, report['recipe'], .9, 8)['status'], 'safe')
        for change in ('rank', 'updates', 'steps', 'micro'):
            bad = copy.deepcopy(report)
            if change == 'rank': bad['rank_results'].pop()
            if change == 'updates': bad['rank_results'][1]['optimizer_updates']['action_full'] = 2
            if change == 'steps': bad['steps_this_run'] = 2
            if change == 'micro': bad['recipe']['micro'] = 2
            with self.assertRaises(ValueError): evaluate(bad, report['recipe'], .9, 8)

    def test_margin_and_fastest_safe_are_separate_from_maximum(self):
        report = summary()
        report['rank_results'][2]['peak_reserved_gib'] = 74.
        self.assertEqual(evaluate(report, report['recipe'], .9, 8)['status'], 'insufficient_headroom')
        rows = [dict(micro=1, status='safe', samples_per_second=8.),
                dict(micro=2, status='safe', samples_per_second=7.),
                dict(micro=4, status='insufficient_headroom', samples_per_second=10.)]
        self.assertEqual(choose_candidate(rows)['micro'], 1)

    def args(self):
        return SimpleNamespace(variant='B', gpus='0,1,2,3', video_global_batch=64,
            action_global_batch=32, steps=3, video_checkpoint=Path('/tmp/staged-video-fixture.pt'),
            action_roi='full-focus', candidates=None, timeout=60, memory_fraction=.9, min_free_gib=8.)

    def test_commands_keep_stage_batches_and_stress_out_of_video(self):
        args = self.args()
        for stage, batch in [('video', '64'), ('action', '32')]:
            cmd = command(args, stage, 2, Path('/tmp/probe-fixture'))
            self.assertEqual(cmd[cmd.index('--global-batch') + 1], batch)
            self.assertIn('--capacity-only', cmd)
            self.assertEqual('--capacity-roi' in cmd, stage == 'action')

    def test_oom_stops_larger_candidates_and_keeps_smaller_recommendation(self):
        class FakeRunner:
            def execute(self, cmd, log, out, timeout):
                out.mkdir()
                micro = int(cmd[cmd.index('--micro') + 1])
                if micro == 4:
                    (out / 'rank_1_failure.json').write_text(json.dumps({'status': 'cuda_oom'}))
                    return 1
                (out / 'summary.json').write_text(json.dumps(summary(micro)))
                return 0
        with tempfile.TemporaryDirectory() as directory:
            result = sweep(self.args(), 'action', Path(directory), FakeRunner())
        self.assertEqual(result['recommended_micro'], 1)
        self.assertEqual(result['max_safe_micro'], 2)
        self.assertEqual([r['micro'] for r in result['candidates']], [1, 2, 4])
        self.assertNotIn('--capacity-roi', result['verification_command'])
        self.assertIn('--probe', result['verification_command'])

    def test_non_oom_failure_invalidates_recommendation(self):
        class FakeRunner:
            def execute(self, cmd, log, out, timeout):
                out.mkdir()
                micro = int(cmd[cmd.index('--micro') + 1])
                if micro == 2:
                    (out / 'rank_1_failure.json').write_text(json.dumps({'status': 'failed', 'error': 'NCCL failure'}))
                    return 1
                (out / 'summary.json').write_text(json.dumps(summary(micro)))
                return 0
        with tempfile.TemporaryDirectory() as directory:
            result = sweep(self.args(), 'action', Path(directory), FakeRunner())
        self.assertEqual(result['status'], 'failed')
        self.assertIsNone(result['recommended_micro'])


if __name__ == '__main__': unittest.main()
