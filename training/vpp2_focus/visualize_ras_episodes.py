"""Full-episode, observation-conditioned video comparisons; never autoregressive.

Each window sees its current RGB only. Stitch 16 frames per 17-frame prediction
on the 5 Hz observation grid, resetting conditioning every 3.2 seconds. Merge a
one-frame final chunk into the preceding window rather than infer an unused clip.
"""
import argparse
import contextlib
import html
import json
import statistics
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image, ImageDraw

from .dataset import FocusVideoDataset
from .lora import inject, load_adapter
from .ras import RegionRefresh
from .roi_heads import QueryHead, box_mask


def window_plan(source_frames):
    grid = list(range(0, source_frames, 4))
    chunks = [grid[i:i + 16] for i in range(0, len(grid), 16)]
    if len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-2].extend(chunks.pop())
    return chunks


def write_gallery(out, reports):
    parts = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             '<title>完整轨迹：预测 ROI-RAS 视频对比</title>',
             '<style>body{background:#151922;color:#eee;font:16px sans-serif;'
             'margin:24px}video{width:100%;max-width:1792px}a{color:#8cc8ff}'
             'section{margin:32px 0}p{line-height:1.6}</style>',
             '<h1>完整轨迹上的条件视频预测</h1>',
             '<p>从左到右：真实视频、全局1步、全局10步、Query ROI-RAS。'
             '每组内部均为 RGB | focus。每3.2秒使用新的真实RGB重新条件化；'
             '橙色边框表示观测重置帧。这不是整段自回归预测，也不是在线动作评测。'
             '每窗口预测17帧，拼接时通常保留前16帧，末尾按真实轨迹截断。'
             '真实未来focus仅用于左侧展示，不输入生成模型或ROI head。</p>',
             '<p>ROI-RAS：首次全局前向预测并集框，扩张1个token；'
             '后9步刷新选定区域，首latent时间层始终全局刷新。'
             'active为实际刷新token占比。</p>']
    for report in reports:
        stem = report['stem']
        parts.extend([f'<section><h2>Task {report["task"]:02d} / demo {report["demo"]:03d}</h2>',
                      f'<p>{html.escape(report["language"])}</p>',
                      f'<p>{report["output_frames"] / 5:.1f} 秒，{len(report["windows"])} 个预测窗口。'
                      f'<a href="{stem}.mp4">直接打开视频</a> · '
                      f'<a href="{stem}.json">逐窗口记录</a></p>',
                      f'<video controls preload="none" poster="{stem}.jpg" src="{stem}.mp4"></video></section>'])
    parts.append('</html>')
    (out / 'index.html').write_text('\n'.join(parts))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['vpp2-repo', 'weights', 'dataset', 'adapter', 'heads', 'output']:
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=args.resume)
    sys.path.insert(0, str(Path(args.vpp2_repo).resolve() / 'src'))
    from vpp2.utils.video_io import save_mp4

    torch.set_num_threads(4)
    torch.manual_seed(42)
    saved = torch.load(args.adapter, map_location='cpu', weights_only=False)
    head_state = torch.load(args.heads, map_location='cpu', weights_only=False)
    assert saved['step'] == 500 and head_state['step'] == 500
    assert head_state['manifest']['checkpoint_step'] == saved['step']
    cfg = saved['config']
    ds = FocusVideoDataset(args.dataset, split='val')
    selected, seen = [], set()
    for row in ds.episodes:
        if row['task_id'] not in seen:
            selected.append(row)
            seen.add(row['task_id'])
    manifest = dict(arguments={k: v for k, v in vars(args).items() if k != 'resume'},
                    episodes=selected, video_lora_step=500, query_step=500, seed=42,
                    sigma_shift=3, source_fps=20, output_fps=5, window_source_stride=64,
                    predicted_frames_per_window=17, halo_tokens=1,
                    conditioning='current real RGB duplicated; text; fresh future noise',
                    stitching='16 frames/window; merge singleton tail; truncate at episode end',
                    autoregressive=False, timing='one timed generation/group/window after one global warmup/group')
    if args.resume and (out / 'manifest.json').exists():
        if json.loads((out / 'manifest.json').read_text()) != manifest:
            raise ValueError('Resume manifest mismatch')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    mc = OmegaConf.load(Path(args.vpp2_repo) / 'configs/libero/train_video.yaml').model
    assets = Path(args.weights).resolve()
    mc.model_id = str(assets / 'Wan2.1-I2V-14B-480P')
    mc.tokenizer_model_id = str(Path(mc.model_id) / 'google/umt5-xxl')
    mc.dit_checkpoint_path = str(assets / 'libero/video_step010000.pt')
    print('Loading frozen video LoRA500 + Query500', flush=True)
    model = instantiate(mc, model_dtype=torch.bfloat16, device='cuda').eval().requires_grad_(False)
    inject(model.dit, cfg['rank'], cfg['alpha'], cfg['image_projections'])
    load_adapter(model.dit, saved['adapter'])
    model.requires_grad_(False)
    model.dit.use_gradient_checkpointing = False
    head = QueryHead().cuda().eval().requires_grad_(False)
    head.load_state_dict({n[6:]: v for n, v in head_state['heads'].items() if n.startswith('query.')})
    selection = {}

    def selector(k, v):
        box = head(k, v)
        spatial = F.max_pool2d(box_mask(box)[:, None].float(), 3, 1, 1)[0, 0].bool()
        active = torch.cat([spatial, spatial], -1)[None].expand(5, -1, -1).clone()
        active[0] = True
        ids = active.flatten().nonzero().flatten()
        selection.update(box=box[0].cpu().tolist(), active_tokens=len(ids),
                         active_fraction=len(ids) / active.numel(),
                         spatial_mask=spatial.cpu().tolist())
        return ids

    def infer(inp, context, context_mask, steps, use_roi):
        region = RegionRefresh(model.dit, selector) if use_roi else contextlib.nullcontext()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with region:
            result = model.infer(prompt=None, input_image=inp, context=context,
                                 context_mask=context_mask, num_frames=17,
                                 num_inference_steps=steps, sigma_shift=3, seed=42)
        torch.cuda.synchronize()
        stats = dict(seconds=time.perf_counter() - start,
                     peak_allocated_GiB=torch.cuda.max_memory_allocated() / 2**30,
                     peak_reserved_GiB=torch.cuda.max_memory_reserved() / 2**30)
        if use_roi:
            stats.update(selection)
            stats['trace'] = region.trace
            assert len(region.trace) == 10 and region.trace[0]['active_tokens'] == 1960
            assert all(x['active_tokens'] == selection['active_tokens'] for x in region.trace[1:])
        return result['video'], stats

    reports, warmed_up = [], False
    for row in selected:
        tid = row['task_id']
        stem = f'task{tid:02d}_demo{row["demo_id"]:03d}'
        if args.resume and (out / f'{stem}.json').exists() and (out / f'{stem}.mp4').exists():
            reports.append(json.loads((out / f'{stem}.json').read_text()))
            continue
        with h5py.File(Path(args.dataset) / row['path'], 'r') as f:
            rgb = f['rgb'][:]
            focus = f['focus_rgb'][:]
        prompt = f"A video recorded from a robot's point of view executing the following instruction: {row['language']}"
        context, cmask = ds._context(prompt)
        chunks = window_plan(len(rgb))
        video, windows = [], []
        for wi, ids in enumerate(chunks):
            start = ids[0]
            image = torch.from_numpy(rgb[start].copy()).permute(2, 0, 1).float()[None] / 255
            image = F.interpolate(image, (224, 224), mode='bilinear', align_corners=False, antialias=True)
            inp = torch.cat([image, image], -1) * 2 - 1
            groups = [('full1', 1, False), ('full10', 10, False), ('roi10', 10, True)]
            if not warmed_up:
                for _, steps, use_roi in groups:
                    infer(inp, context, cmask, steps, use_roi)
                warmed_up = True
            predictions, stats = {}, {}
            for name, steps, use_roi in groups:
                predictions[name], stats[name] = infer(inp, context, cmask, steps, use_roi)
                assert len(predictions[name]) == 17
            windows.append(dict(window=wi, start_frame=start, conditioning_time=start / 20,
                                full_prediction_end_time=(start + 64) / 20,
                                output_source_frames=ids, groups=stats))
            for local, frame_id in enumerate(ids):
                truth = Image.new('RGB', (448, 224))
                truth.paste(Image.fromarray(rgb[frame_id]).resize((224, 224), Image.Resampling.BILINEAR), (0, 0))
                truth.paste(Image.fromarray(focus[frame_id]).resize((224, 224), Image.Resampling.BILINEAR), (224, 0))
                canvas = Image.new('RGB', (1792, 320), '#202020')
                draw = ImageDraw.Draw(canvas)
                draw.text((8, 6), f'Task {tid:02d}: {row["language"]}', fill='white')
                draw.text((8, 24), f't={frame_id / 20:.2f}s | window {wi + 1}/{len(chunks)} | real observation at {start / 20:.2f}s | forecast +{local * .2:.1f}s', fill='white')
                draw.text((8, 42), 'CONDITIONED WINDOWS: new real RGB every 3.2s; not an autoregressive rollout', fill='orange')
                panes = [('GT: RGB | focus', truth)]
                panes.extend((label, predictions[name][local]) for name, label in
                             [('full1', 'Full 1 step: RGB | focus'), ('full10', 'Full 10 steps: RGB | focus'),
                              ('roi10', f'Query RAS: RGB | focus (active {stats["roi10"]["active_fraction"]:.1%})')])
                for col, (label, pane) in enumerate(panes):
                    draw.text((448 * col + 8, 62), label, fill='white')
                    canvas.paste(pane, (448 * col, 80))
                if local == 0:
                    draw.rectangle((0, 79, 1791, 304), outline='orange', width=2)
                    draw.text((8, 306), 'OBSERVATION RESET: predicted panels start from the current real RGB', fill='orange')
                else:
                    draw.text((8, 306), 'Generated future frames; ROI is predicted only from the current observation and noise', fill='white')
                video.append(canvas)
            print(json.dumps(dict(task=tid, window=wi + 1, windows=len(chunks),
                                  active_fraction=stats['roi10']['active_fraction'],
                                  seconds={k: round(v['seconds'], 3) for k, v in stats.items()})), flush=True)
        expected = list(range(0, len(rgb), 4))
        assert [x for w in windows for x in w['output_source_frames']] == expected
        assert len(video) == len(expected)
        save_mp4(video, str(out / f'{stem}.mp4'), fps=5)
        video[len(video) // 2].save(out / f'{stem}.jpg')
        report = dict(stem=stem, task=tid, demo=row['demo_id'], language=row['language'],
                      source=row['path'], source_frames=len(rgb), output_frames=len(video), windows=windows)
        (out / f'{stem}.json').write_text(json.dumps(report, indent=2))
        reports.append(report)
        write_gallery(out, reports)
        print(f'Completed task {tid:02d}: {len(video)} frames, {len(windows)} windows', flush=True)

    all_windows = [w for r in reports for w in r['windows']]
    summary = dict(tasks=len(reports), windows=len(all_windows), output_frames=sum(r['output_frames'] for r in reports), groups={})
    for name in ['full1', 'full10', 'roi10']:
        runs = [w['groups'][name] for w in all_windows]
        summary['groups'][name] = dict(mean_seconds=statistics.mean(r['seconds'] for r in runs),
                                      peak_allocated_GiB=max(r['peak_allocated_GiB'] for r in runs),
                                      peak_reserved_GiB=max(r['peak_reserved_GiB'] for r in runs))
    summary['mean_active_fraction'] = statistics.mean(w['groups']['roi10']['active_fraction'] for w in all_windows)
    summary['overall_speedup'] = summary['groups']['full10']['mean_seconds'] / summary['groups']['roi10']['mean_seconds']
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    (out / 'DONE.json').write_text(json.dumps(dict(status='complete', tasks=len(reports), windows=len(all_windows))))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
