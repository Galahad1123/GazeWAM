"""CPU-only supervisor tests; no training resources or GPUs are loaded."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

from training import staged_jobs as jobs


def archive(path):
    with zipfile.ZipFile(path, 'w') as output:
        output.writestr('archive/data.pkl', b'fixture')


def run_metadata(out, stage, recipe):
    directory = out / stage
    directory.mkdir(exist_ok=True)
    jobs.write_json(directory / 'run.json', dict(recipe=recipe, probe=False, capacity_only=False))
    return directory


def fake_command(out, stage, recipe, gpus, resume=None):
    # Execute real separate processes to exercise output/log/exit handling.
    script = '''import json, pathlib, sys, zipfile
out=pathlib.Path(sys.argv[1]); stage=sys.argv[2]; recipe=json.loads(sys.argv[3])
directory=out/stage; directory.mkdir(exist_ok=True)
if stage=='action': assert (out/'video/weights_002000.pt').is_file()
(directory/'run.json').write_text(json.dumps(dict(recipe=recipe)))
for name in (f"weights_{recipe['steps']:06d}.pt", 'resume.pt'):
    with zipfile.ZipFile(directory/name,'w') as f: f.writestr('archive/data.pkl',b'fixture')
(directory/'summary.json').write_text(json.dumps(dict(status='passed', stage=stage,
    variant=recipe['variant'], mode='train', completed_steps=recipe['steps'])))
with (out/'executed.jsonl').open('a') as f:
    f.write(json.dumps(dict(stage=stage,resume=sys.argv[4]))+'\\n')
'''
    return [sys.executable, '-c', script, str(out), stage, json.dumps(recipe), resume or '']


class StagedJobsTests(unittest.TestCase):
    def test_profile_and_production_commands(self):
        for variant, world, video_micro, action_micro in [('A', 4, 16, 8), ('B', 8, 8, 4)]:
            settings = jobs.profile(variant)
            self.assertEqual(settings['world_size'], world)
            for stage, micro, batch, steps in [('video', video_micro, 64, 2000), ('action', action_micro, 32, 10000)]:
                recipe = settings['stages'][stage]
                self.assertEqual((recipe['micro'], recipe['global_batch'], recipe['steps'], recipe['schedule_steps']),
                                 (micro, batch, steps, steps))
                self.assertEqual(batch // (world * micro), 1)
                cmd = jobs.training_command(Path('/unused'), stage, recipe, '0,1')
                self.assertNotIn('--capacity-only', cmd)
                self.assertNotIn('--probe', cmd)
                self.assertNotIn('--capacity-roi', cmd)
                self.assertEqual('--video-checkpoint' in cmd, stage == 'action')
                if stage == 'action': self.assertIn('/unused/video/weights_002000.pt', cmd)
                resumed = jobs.training_command(Path('/unused'), stage, recipe, '0,1', '/unused/action/resume.pt')
                self.assertNotIn('--video-checkpoint', resumed)
                self.assertIn('--resume', resumed)

    def test_resume_fallback_and_final_save_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); recipe = jobs.profile('B')['stages']['video']
            self.assertEqual(jobs.stage_state(out, 'video', recipe)['mode'], 'new')
            stage = run_metadata(out, 'video', recipe)
            self.assertEqual(jobs.stage_state(out, 'video', recipe)['mode'], 'restart_without_checkpoint')
            archive(stage / 'resume_previous.pt')
            (stage / 'resume.pt').write_bytes(b'truncated')
            self.assertEqual(jobs.stage_state(out, 'video', recipe)['resume'], str(stage / 'resume_previous.pt'))
            archive(stage / 'resume.pt')
            self.assertEqual(jobs.stage_state(out, 'video', recipe)['resume'], str(stage / 'resume.pt'))
            archive(stage / 'weights_002000.pt')
            # Crash before latest.json/summary.json; final weights are sufficient.
            self.assertEqual(jobs.stage_state(out, 'video', recipe)['mode'], 'complete_from_weights')
            jobs.write_json(stage / 'latest.json', dict(step=2000))
            self.assertEqual(jobs.stage_state(out, 'video', recipe)['mode'], 'complete_from_checkpoint')

    def test_refuses_changed_recipe_and_missing_completed_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); recipe = jobs.profile('A')['stages']['video']
            stage = run_metadata(out, 'video', dict(recipe, micro=1))
            with self.assertRaises(ValueError): jobs.stage_state(out, 'video', recipe)
            run_metadata(out, 'video', recipe)
            jobs.write_json(stage / 'summary.json', dict(status='passed', stage='video', variant='A',
                                                       mode='train', completed_steps=2000))
            with self.assertRaises(ValueError): jobs.stage_state(out, 'video', recipe)

    def run_pipeline(self, out, settings, session, builder=fake_command):
        descriptor = jobs.acquire_lock(out)
        self.assertIsNotNone(descriptor)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return jobs.run_pipeline(out, settings, '0,1,2,3', session, descriptor, builder)
        finally: os.close(descriptor)

    def test_full_stage_handoff_and_repeat_skips_completed(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); settings = jobs.profile('A')
            self.assertEqual(self.run_pipeline(out, settings, 'first'), 0)
            rows = [json.loads(line) for line in (out / 'executed.jsonl').read_text().splitlines()]
            self.assertEqual([row['stage'] for row in rows], ['video', 'action'])
            self.assertEqual(jobs.read_json(out / 'pipeline_status.json')['status'], 'complete')
            self.assertEqual(self.run_pipeline(out, settings, 'repeat'), 0)
            self.assertEqual(len((out / 'executed.jsonl').read_text().splitlines()), 2)
            self.assertEqual((out / 'pipeline.exitcode').read_text().strip(), '0')

    def test_failure_stops_action_then_resume_preserves_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); settings = jobs.profile('A')
            def fail(out, stage, recipe, gpus, resume=None):
                self.assertEqual(stage, 'video')
                directory = run_metadata(out, stage, recipe)
                archive(directory / 'resume.pt')
                return [sys.executable, '-c', 'raise SystemExit(9)']
            self.assertEqual(self.run_pipeline(out, settings, 'failed', fail), 9)
            self.assertFalse((out / 'action').exists())
            self.assertEqual(jobs.read_json(out / 'pipeline_status.json')['status'], 'failed')
            self.assertEqual(self.run_pipeline(out, settings, 'resumed'), 0)
            rows = [json.loads(line) for line in (out / 'executed.jsonl').read_text().splitlines()]
            self.assertEqual(rows[0]['resume'], str(out / 'video/resume.pt'))
            self.assertFalse((out / 'abandoned').exists())

    def test_action_resume_skips_video(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); settings = jobs.profile('B')
            video = run_metadata(out, 'video', settings['stages']['video'])
            archive(video / 'weights_002000.pt')
            action = run_metadata(out, 'action', settings['stages']['action'])
            archive(action / 'resume.pt')
            self.assertEqual(self.run_pipeline(out, settings, 'action_resume'), 0)
            rows = [json.loads(line) for line in (out / 'executed.jsonl').read_text().splitlines()]
            self.assertEqual(rows, [dict(stage='action', resume=str(action / 'resume.pt'))])

    def test_restart_without_checkpoint_archives_prior_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); settings = jobs.profile('A')
            directory = run_metadata(out, 'video', settings['stages']['video'])
            (directory / 'prior.log').write_text('keep me')
            self.assertEqual(self.run_pipeline(out, settings, 'restart'), 0)
            self.assertEqual((out / 'abandoned/video_restart/prior.log').read_text(), 'keep me')

    def test_detached_child_keeps_lock_after_submitter_closes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp); descriptor = jobs.acquire_lock(out)
            child = subprocess.Popen([sys.executable, '-c',
                'import os,sys; print(os.getsid(0),flush=True); sys.stdin.read()'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                start_new_session=True, pass_fds=(descriptor,))
            os.close(descriptor)
            try:
                self.assertEqual(int(child.stdout.readline()), child.pid)
                self.assertIsNone(jobs.acquire_lock(out))
                child.communicate('', timeout=10)
            finally:
                if child.poll() is None: child.kill(); child.communicate()
            descriptor = jobs.acquire_lock(out)
            self.assertIsNotNone(descriptor)
            os.close(descriptor)


if __name__ == '__main__': unittest.main()
