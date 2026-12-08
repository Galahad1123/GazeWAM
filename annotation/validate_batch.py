"""Validate the delivered dataset, including encoded preview frame counts."""
import json
from pathlib import Path
import subprocess

import numpy as np

from paths import ANNOTATION_ROOT
ROOT=ANNOTATION_ROOT/'pilot_v1'


def main():
    reports=[]
    for tid in range(10):
        d=ROOT/f'task_{tid:02d}';meta=json.loads((d/'cache.json').read_text())
        ann=[json.loads(x) for x in (d/'annotations.jsonl').read_text().splitlines()]
        with np.load(d/'cache.npz') as z:
            rgb=z['rgb']; timestamps=z['timestamps']; success=z['success']; state_ids=z['source_state_index']
        with np.load(d/'focus_targets.npz') as z:
            focus=z['focus_rgb'];alpha=z['alpha_u8'];focus_ids=z['source_state_index'];focus_times=z['timestamps']
        assert len(ann)==meta['num_frames']==len(rgb)==len(focus)==len(alpha)
        assert meta['cache_version']==2 and success[-1]
        assert np.array_equal(focus_ids,state_ids) and np.array_equal(timestamps,focus_times)
        assert np.allclose(np.diff(timestamps),.05)
        assert rgb.dtype==focus.dtype==alpha.dtype==np.uint8
        assert rgb.shape==focus.shape and rgb.shape[1:]==(256,256,3)
        assert np.array_equal(focus[alpha==255],rgb[alpha==255])
        assert np.any(focus!=rgb)
        assert np.all(np.max(np.abs(np.diff(rgb.astype(np.int16),axis=0)),axis=(1,2,3))>0),'duplicated adjacent renders'
        fallbacks=[];max_area=0.;max_core_error=0
        for t,a in enumerate(ann):
            assert a['frame_index']==a['source_state_index']==t
            assert a['selected_entities'][0]['entity']=='gripper'
            for label in a['selected_entities']:
                assert label['entity'] in meta['entities']
                assert label.get('focus_box_xyxy') is not None,(tid,t,label)
                x1,y1,x2,y2=label['focus_box_xyxy']
                assert 0<=x1<x2<=256 and 0<=y1<y2<=256
                assert (alpha[t,y1:y2,x1:x2]==255).all()
                err=np.abs(focus[t,y1:y2,x1:x2].astype(int)-rgb[t,y1:y2,x1:x2].astype(int)).max()
                max_core_error=max(max_core_error,int(err))
                if label['box_source']=='occluded_projected_point': fallbacks.append(dict(frame=t,entity=label['entity']))
            max_area=max(max_area,a['core_area_fraction'])
        videos={}
        for name in ['original.mp4','focus.mp4','comparison.mp4']:
            r=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=width,height,nb_read_frames,r_frame_rate','-of','json',str(d/name)],capture_output=True,text=True,check=True)
            stream=json.loads(r.stdout)['streams'][0]
            assert int(stream['nb_read_frames'])==len(rgb),(name,stream)
            assert stream['width']==(768 if name=='comparison.mp4' else 256)
            assert stream['height']==(288 if name=='comparison.mp4' else 256)
            videos[name]=stream
        reports.append(dict(task_id=tid,frames=len(rgb),passed=True,core_max_pixel_error=max_core_error,
                            core_area_max=max_area,occlusion_fallback_count=len(fallbacks),
                            occlusion_fallbacks=fallbacks,videos=videos,
                            original_observation_alignment=meta['original_observation_alignment']))
        print('VALIDATED',tid,len(rgb),'frames','occlusion fallbacks',len(fallbacks),flush=True)
    result=dict(passed=True,total_frames=sum(x['frames'] for x in reports),tasks=reports,
                validation_scope='Automated alignment, pixel preservation, geometry references, no missing selected regions, final predicates, decoded MP4 frame counts. Semantic phases are heuristic, not exhaustive human ground truth.')
    (ROOT/'validation.json').write_text(json.dumps(result,indent=2))
    print('ALL_PASSED',result['total_frames'],flush=True)


if __name__=='__main__':main()
