import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from gazewam import paths,cli,download

class PortabilityTests(unittest.TestCase):
    def test_interpreter_symlink_is_not_dereferenced(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'env with spaces/bin/python';p.parent.mkdir(parents=True);p.symlink_to(sys.executable)
            with patch.dict(os.environ,{'POLICY_PYTHON':str(p)}):
                self.assertEqual(paths.configured('POLICY_PYTHON','unused'),p)
    def test_prepare_includes_pilots_and_vae_before_ready(self):
        commands=[]
        with patch.object(cli,'run',lambda c,dry:commands.append(list(map(str,c)))):
            cli.prepare(type('Args',(),dict(workers=2,download_workers=3,pilot_only=False,dry_run=True))())
        names=[Path(c[1]).name for c in commands]
        self.assertLess(names.index('compose_enclosing.py'),names.index('build_training_dataset.py'))
        self.assertLess(names.index('probe_focus_vae.py'),names.index('validate_focus_loader.py'))
    def test_download_mirror_order(self):
        pin=json.loads((paths.ROOT/'manifests/vpp2_weights.json').read_text())
        urls=download.weight_urls(pin,pin['files'][0])
        self.assertIn('modelscope.cn',urls[0]);self.assertIn('hf-mirror.com',urls[1]);self.assertIn('huggingface.co',urls[2])
        self.assertTrue(all('main/' not in u for u in urls))
    def test_corrupt_download_rejected_then_fallback(self):
        import hashlib
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'manifests').mkdir();dest=root/'weights'
            pin=dict(modelscope=dict(repo='x/y',revision='ms'),huggingface=dict(repo='x/y',revision='hf'),files=[dict(path='checkpoints/test.pt',size=4,sha256=hashlib.sha256(b'good').hexdigest())])
            (root/'manifests/vpp2_weights.json').write_text(json.dumps(pin));calls=[]
            def fetch(url,path):
                calls.append(url);path.write_bytes(b'evil' if len(calls)==1 else b'good')
            with patch.object(download,'ROOT',root),patch.object(download,'VPP2_WEIGHTS',dest),patch.object(download,'curl',fetch):
                with contextlib.redirect_stdout(io.StringIO()):download.weights()
                self.assertEqual((dest/'test.pt').read_bytes(),b'good')
                self.assertEqual(len(calls),2)
                with contextlib.redirect_stdout(io.StringIO()):download.weights(True)
                self.assertEqual(len(calls),2)
    def test_python_options_are_forwarded(self):
        with patch.object(sys,"argv",["gazewam","policy","-m","training.vpp2_focus.test_lora"]), patch.object(cli,"run") as run:
            cli.main()
            self.assertEqual(run.call_args.args[0][1:],["-m","training.vpp2_focus.test_lora"])
    def test_external_assets_link_and_conflict(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/"libero"; assets=Path(t)/"assets";assets.mkdir()
            with patch.object(paths,"LIBERO_ASSETS",assets):
                self.assertEqual(paths.ensure_libero_assets(root),assets)
                link=root/"libero/libero/assets"
                self.assertTrue(link.is_symlink())
                link.unlink();link.mkdir()
                with self.assertRaises(RuntimeError):paths.ensure_libero_assets(root)
    def test_source_snapshot_hashes(self):
        from gazewam.doctor import check_sources
        with contextlib.redirect_stdout(io.StringIO()):check_sources()
    def test_paths_from_unrelated_working_directory(self):
        with tempfile.TemporaryDirectory(prefix='gazewam path ') as t:
            env={**os.environ,'GAZEWAM_WORKSPACE':t,'GAZEWAM_PATHS_FILE':'/nonexistent'}
            result=subprocess.check_output([str(paths.ROOT/'scripts/gazewam'),'paths'],env=env,cwd='/tmp',text=True)
            self.assertEqual(json.loads(result)['FOCUS_DATASET'],str(Path(t)/'datasets/libero10_focus_v2'))

if __name__=='__main__':unittest.main()
