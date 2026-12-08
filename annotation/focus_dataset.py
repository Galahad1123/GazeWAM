"""Lossless, worker-safe PyTorch loader for the LIBERO focus dataset.

Default VPP2 video sample: [3,17,224,448], global RGB | focus RGB.
The first frame is global RGB | global RGB, so conditioning never uses a
simulation-derived focus mask. All future focus frames are supervision only.
"""
import bisect
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class FocusVideoDataset(Dataset):
    def __init__(self,dataset_root,split='train',num_frames=65,action_video_freq_ratio=4,
                 action_horizon=32,global_sample_stride=1,video_size=(224,448),
                 layout='rgb_focus',condition_from_rgb=True,include_context=True,
                 normalize=True,require_complete=True,eligible_only=True):
        self.root=Path(dataset_root);self.split=split
        if require_complete and not (self.root/'READY.json').exists():
            raise RuntimeError('Dataset has not passed final validation: READY.json is missing')
        if split not in ('train','val','all'):raise ValueError(split)
        if layout not in ('rgb_focus','focus'):raise ValueError(layout)
        if num_frames<2 or action_video_freq_ratio<1 or (num_frames-1)%action_video_freq_ratio:
            raise ValueError('Invalid temporal grid')
        self.video_frames=(num_frames-1)//action_video_freq_ratio+1
        if self.video_frames%4!=1:raise ValueError('Wan requires T % 4 == 1')
        if not 0<action_horizon<num_frames or global_sample_stride<1:raise ValueError('Invalid action horizon/stride')
        self.num_frames=num_frames;self.ratio=action_video_freq_ratio;self.action_horizon=action_horizon
        self.start_stride=global_sample_stride;self.video_size=tuple(video_size);self.layout=layout
        if any(x%16 for x in self.video_size):raise ValueError('Wan spatial sizes must be multiples of 16')
        if layout=='rgb_focus' and self.video_size[1]%2:raise ValueError('Horizontal layout needs even width')
        self.condition_from_rgb=condition_from_rgb;self.include_context=include_context;self.normalize=normalize
        rows=[json.loads(s) for s in (self.root/'episodes.jsonl').read_text().splitlines() if s.strip()]
        self.episodes=[];self.offsets=[0]
        for row in rows:
            if split!='all' and row['split']!=split:continue
            if eligible_only and not row['training_eligible']:continue
            count=max(0,(row['frames']-num_frames)//global_sample_stride+1)
            if count:
                self.episodes.append(row);self.offsets.append(self.offsets[-1]+count)
        if not self.episodes:raise ValueError('No complete clips in requested split')
        self.contexts={}
        if normalize:
            stats=json.loads((self.root/'vpp2_reference_stats.json').read_text())
            self.normalization={}
            for key in ('state','action'):
                s=stats[key]['default'];lo=torch.tensor(s['global_min'],dtype=torch.float32);hi=torch.tensor(s['global_max'],dtype=torch.float32)
                span=hi-lo;ignore=span<1e-4;span[ignore]=2
                scale=2/span;offset=-1-scale*lo;offset[ignore]=-lo[ignore]
                self.normalization[key]=(scale,offset)

    def __len__(self):return self.offsets[-1]

    def locate(self,index):
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        i=bisect.bisect_right(self.offsets,index)-1
        return self.episodes[i],(index-self.offsets[i])*self.start_stride

    def _norm(self,value,key):
        if not self.normalize:return value
        scale,offset=self.normalization[key]
        return (value*scale+offset).clamp(-5,5)

    def _context(self,prompt):
        if prompt not in self.contexts:
            path=self.root/'text_cache'/f'{hashlib.sha256(prompt.encode()).hexdigest()}.t5_len128.wan21i2v14b480p.pt'
            payload=torch.load(path,map_location='cpu',weights_only=True)
            context=payload['context'].clone();mask=payload['mask'].bool()
            assert context.shape==(128,4096) and mask.shape==(128,)
            context[~mask]=0
            # Match VPP2: zero padded text vectors, then all-true attention mask.
            self.contexts[prompt]=(context,torch.ones_like(mask))
        return self.contexts[prompt]

    def __getitem__(self,index):
        row,start=self.locate(index)
        ids=np.arange(start,start+self.num_frames,self.ratio)
        with h5py.File(self.root/row['path'],'r') as f:
            rgb=torch.from_numpy(f['rgb'][ids]).permute(0,3,1,2).float()/255
            focus=torch.from_numpy(f['focus_rgb'][ids]).permute(0,3,1,2).float()/255
            mask=torch.from_numpy(f['focus_alpha'][ids]).unsqueeze(1).float()/255
            action_raw=torch.from_numpy(f['action_sim'][start:start+self.action_horizon]).float()
            state=torch.from_numpy(f['proprio'][start:start+1]).float()
            times=torch.from_numpy(f['timestamps'][ids].copy())
        target_size=(self.video_size[0],self.video_size[1]//2 if self.layout=='rgb_focus' else self.video_size[1])
        rgb=F.interpolate(rgb,size=target_size,mode='bilinear',align_corners=False,antialias=True)
        focus=F.interpolate(focus,size=target_size,mode='bilinear',align_corners=False,antialias=True)
        mask=F.interpolate(mask,size=target_size,mode='bilinear',align_corners=False,antialias=True)
        if self.condition_from_rgb:focus[0]=rgb[0]
        video=torch.cat([rgb,focus],dim=-1) if self.layout=='rgb_focus' else focus
        video=(video*2-1).clamp(-1,1).permute(1,0,2,3).contiguous()
        action=action_raw.clone()
        # VPP2's LeRobot gripper coordinate is 0..1; raw simulator command is +/-1.
        action[:,-1]=(1-action[:,-1])/2
        prompt=f"A video recorded from a robot's point of view executing the following instruction: {row['language']}"
        result=dict(video=video,video_num_frames=self.video_frames,action=self._norm(action,'action'),
                    proprio=self._norm(state,'state'),prompt=prompt,
                    image_is_pad=torch.zeros(self.video_frames,dtype=torch.bool),
                    action_is_pad=torch.zeros(self.action_horizon,dtype=torch.bool),proprio_is_pad=torch.zeros(1,dtype=torch.bool),
                    source_task_id=row['task_id'],source_demo_id=row['demo_id'],source_frame_indices=torch.from_numpy(ids),
                    source_timestamps=times,focus_mask=mask.permute(1,0,2,3).contiguous(),action_sim=action_raw)
        if self.include_context:result['context'],result['context_mask']=self._context(prompt)
        return result

    def get_strict_item(self,index):return int(index),self[index]
