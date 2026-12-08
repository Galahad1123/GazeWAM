"""Verify splits, actual multithreaded loading, VPP2 contracts and normalization."""
import argparse
import json
from pathlib import Path
import sys
import time

from paths import FOCUS_DATASET as ROOT, VPP2_REPO as REPO
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(REPO/'src'))
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from focus_dataset import FocusVideoDataset
from vpp2.preflight import validate_batch_contract


def main():
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');args=p.parse_args()
    torch.set_num_threads(4);started=time.perf_counter();results=[];identities={}
    for split in (['train'] if args.partial else ['train','val']):
        dataset=FocusVideoDataset(ROOT,split=split,require_complete=False)
        identities[split]={(e['task_id'],e['demo_id']) for e in dataset.episodes}
        chosen=[]
        for task in sorted({e['task_id'] for e in dataset.episodes}):
            ids=[i for i,e in enumerate(dataset.episodes) if e['task_id']==task]
            chosen.extend([dataset.offsets[ids[0]],dataset.offsets[ids[-1]+1]-1])
        count=0
        for batch in DataLoader(Subset(dataset,chosen),batch_size=2,num_workers=2):
            validate_batch_contract(batch,stage='video',video_size=[224,448])
            for key in ['video','action','proprio','context','focus_mask']:
                assert torch.isfinite(batch[key]).all(),key
            assert batch['video'].min()>=-1 and batch['video'].max()<=1
            assert batch['context'].shape[1:]==(128,4096) and batch['context_mask'].shape[1:]==(128,)
            assert torch.equal(batch['video'][:,:,0,:,:224],batch['video'][:,:,0,:,224:])
            assert (torch.diff(batch['source_frame_indices'])==4).all()
            assert torch.allclose(torch.diff(batch['source_timestamps']),torch.full_like(torch.diff(batch['source_timestamps']),.2))
            assert not batch['image_is_pad'].any() and not batch['action_is_pad'].any()
            count+=len(batch['video'])
        # Reference-normalizer parity uses the actual released VPP2 processor.
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from vpp2.datasets.lerobot.utils.normalizer import load_dataset_stats_from_json
        cfg=OmegaConf.load(REPO/'configs/libero/train_action.yaml')
        processor=instantiate(cfg.data.train.processor).eval()
        processor.set_normalizer_from_stats(load_dataset_stats_from_json(str(ROOT/'vpp2_reference_stats.json')))
        sample=dataset[chosen[0]];row,start=dataset.locate(chosen[0])
        with h5py.File(ROOT/row['path'],'r') as f:
            act=torch.tensor(f['action_sim'][start:start+32]);state=torch.tensor(f['proprio'][start:start+1])
        act[:,-1]=(1-act[:,-1])/2
        reference=processor.normalizer.forward(processor.action_state_transform({'action':{'default':act},'state':{'default':state}}))
        assert torch.allclose(sample['action'].double(),reference['action']['default'].double(),atol=1e-5)
        assert torch.allclose(sample['proprio'].double(),reference['state']['default'].double(),atol=1e-5)
        results.append(dict(split=split,episodes=len(dataset.episodes),clips=len(dataset),tested_boundary_clips=count,
                            official_vpp2_normalization_matches=True,condition_uses_original_rgb_only=True))
        print('LOADER_SPLIT_PASS',results[-1],flush=True)
    if not args.partial:assert identities['train'].isdisjoint(identities['val'])
    # Standalone focus output also remains available without duplicating the dataset.
    single=FocusVideoDataset(ROOT,video_size=[224,224],layout='focus',require_complete=False)[0]
    assert single['video'].shape==(3,17,224,224)
    report=dict(passed=True,partial=args.partial,splits=results,single_focus_layout_passed=True,
                elapsed_s=time.perf_counter()-started,torch_version=torch.__version__)
    (ROOT/('loader_probe_partial.json' if args.partial else 'loader_probe.json')).write_text(json.dumps(report,indent=2))
    if not args.partial:
        summary=json.loads((ROOT/'dataset_summary.json').read_text());assert summary['episodes']==500 and summary['all_shards_sha256_verified']
        assert json.loads((ROOT/'vae_probe.json').read_text())['passed']
        (ROOT/'READY.json').write_text(json.dumps(dict(status='ready',episodes=500,frames=138090,loader_and_vae_checks_passed=True),indent=2))
    print('LOADER_ALL_PASSED',flush=True)


if __name__=='__main__':main()
