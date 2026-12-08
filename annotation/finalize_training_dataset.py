"""Publish a verified index and dataset loader only after all 500 shards are complete."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil
import subprocess

import h5py
import numpy as np
import yaml
from fetch_full_states import DATASET

HERE=Path(__file__).resolve().parent


def finalize(root,partial=False):
    reports=[]
    for path in sorted((root/'episodes').glob('task_*/demo_*.json')):
        row=json.loads(path.read_text())
        if row.get('proprio_convention_version')==2:reports.append(row)
    if not partial:
        assert len(reports)==500,len(reports)
        assert sum(x['frames'] for x in reports)==138090
        assert {(x['task_id'],x['demo_id']) for x in reports}=={(t,d) for t in range(10) for d in range(50)}
    (root/'episodes.jsonl').write_text('\n'.join(json.dumps(x) for x in reports)+'\n')
    shutil.copy2(HERE/'focus_dataset.py',root/'focus_dataset.py')
    from paths import VPP2_REPO
    stats=VPP2_REPO/'configs/libero/dataset_stats.json'
    shutil.copy2(stats,root/'vpp2_reference_stats.json')
    config=dict(_target_='focus_dataset.FocusVideoDataset',dataset_root=str(root),split='train',num_frames=65,
                action_video_freq_ratio=4,action_horizon=32,global_sample_stride=1,video_size=[224,448],
                layout='rgb_focus',condition_from_rgb=True,include_context=True,normalize=True,require_complete=True,eligible_only=True)
    (root/'vpp2_dataset_train.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    config['split']='val';(root/'vpp2_dataset_val.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
    if partial:return reports
    totals={};problems=[]
    for row in reports:
        fpath=root/row['path'];hasher=hashlib.sha256()
        with fpath.open('rb') as stream:
            while block:=stream.read(1024*1024):hasher.update(block)
        assert hasher.hexdigest()==row['sha256'],row['path']
        with h5py.File(fpath,'r') as f:
            n=row['frames'];assert f['rgb'].shape==(n,256,256,3)
            assert f['focus_rgb'].shape==f['rgb'].shape and f['focus_alpha'].shape==(n,256,256)
            assert np.array_equal(f['source_state_index'][:],np.arange(n))
            assert np.allclose(np.diff(f['timestamps'][:]),.05,atol=1e-6)
            assert f['proprio'].shape==(n,8) and f['action_sim'].shape==(n,7)
            assert f.attrs['schema_version']=='libero-focus-v2.2'
            # Build-time validation already compared every serialized array and every
            # clear-core pixel. The file hash above proves that result still applies.
            assert row['serialization_roundtrip_passed'] and row['core_max_pixel_error']==0
            for key in ['proprio','action_sim','sim_state']:assert np.isfinite(f[key][:]).all()
        totals.setdefault(row['split'],dict(episodes=0,frames=0,eligible=0))
        totals[row['split']]['episodes']+=1;totals[row['split']]['frames']+=n;totals[row['split']]['eligible']+=int(row['training_eligible'])
        if not row['final_success'] or row['missing_selected_regions']:problems.append(row)
    mp4s=list((root/'previews').glob('*.mp4'));assert len(mp4s)==10
    for tid in range(10):
        out=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=nb_read_frames','-of','json',str(root/'previews'/f'task_{tid:02d}.mp4')],text=True)
        count=int(json.loads(out)['streams'][0]['nb_read_frames'])
        assert count==next(r['frames'] for r in reports if r['task_id']==tid and r['demo_id']==0)
    text_manifest=json.loads((root/'text_cache/manifest.json').read_text());assert text_manifest['prompts']==10
    summary=dict(schema_version='libero-focus-v2.2',episodes=500,frames=138090,splits=totals,
                 bytes=sum(x['bytes'] for x in reports),previews=10,all_shards_sha256_verified=True,
                 lossless_core_max_pixel_error=0,all_frames_checked=True,review_flags=len(problems),
                 source_revision='f13aa24a3da8c43c7225569f28c562979fa0e35a',
                 state_timebase_hz=20,video_sampler_frames=17,video_sampler_step=4,video_sampler_effective_hz=5,
                 phase_labels='heuristic; original source success and missing-region flags retained per episode',
                 training_eligibility='Exclude episodes with missing selected regions; final predicate failures are review flags, not silently discarded')
    (root/'dataset_summary.json').write_text(json.dumps(summary,indent=2))
    (root/'review_flags.json').write_text(json.dumps(problems,indent=2))
    cards=[]
    for tid in range(10):
        r=next(x for x in reports if x['task_id']==tid)
        cards.append(f'<article><h2>任务 {tid:02d}</h2><p>{html.escape(r["language"])}</p><video controls preload="metadata" src="previews/task_{tid:02d}.mp4"></video></article>')
    (root/'index.html').write_text('''<!doctype html><html lang="zh"><meta charset="utf-8"><title>LIBERO-10 Focus 训练集</title>
    <style>body{font:16px/1.6 system-ui;max-width:1000px;margin:32px auto;padding:20px;background:#15191f;color:#eee}article{display:inline-block;width:45%;vertical-align:top;margin:2%}video{width:256px;max-width:100%}a{color:#75c5ff}</style>
    <h1>LIBERO-10 Focus 完整训练集</h1><p>500 条轨迹 · 138,090 帧 · 256×256 · 20 FPS。450 条训练，50 条验证，按整条轨迹划分。</p>
    <p>大框宽高扩大 1.2 倍，每侧至少留 5 px。每任务仅一条 MP4 预览，训练读取无损 HDF5。</p>
    <p><a href="dataset_summary.json">数据检查结果</a> · <a href="review_flags.json">待复核条目</a> · <a href="USAGE.txt">加载说明</a></p>'''+''.join(cards)+'</html>')
    # READY is written by the final smoke-test script after loader checks.
    print('FINALIZED',summary,flush=True)
    return reports


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=DATASET);p.add_argument('--partial-index',action='store_true')
    args=p.parse_args();finalize(args.root,args.partial_index)
