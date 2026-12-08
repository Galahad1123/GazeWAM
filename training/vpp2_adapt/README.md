> Historical A/B experiment notes. For current installation, paths and launch commands see [复现说明](../../docs/复现说明.md). The 12-hour queue below is a legacy reproduction entry, not the default launcher.

# Full-500 VPP2 A/B adaptation

This experiment freezes the original LIBERO Video DiT base weights, trains rank-16/alpha-16 video LoRA, and fully tunes the Action DiT and proprio encoder. A predicts primary RGB at 224×224; B predicts primary | focus at 224×448. B conditions on primary | primary at frame zero. Neither policy consumes wrist pixels, oracle focus, ROI boxes, or masks.

## Training contract

Both variants start independently from `video_step010000.pt` and `action_step030000.pt`. There are two losses and two GPU AdamW optimizers. Video flow matching updates LoRA. The official Action-only loss uses a separate video prefill from current observation plus noisy future latents at the maximum video timestep, with detached KV. Action gradients update only Action DiT/proprio. The trainable video backbone changes the next update's KV, even though action gradients are detached.

Video and action backwards are executed sequentially, then both optimizers update at the same accumulation boundary. Runtime assertions verify finite losses/norms, unchanged frozen parameters, detached KV, one prefill per action call, and unchanged video gradients across the action backward. Models are shared in memory, not duplicated.

Use all 500 trajectories, including former validation demos45–49. Task04/demo005 is included: its flag records only gripper-outside-image events, and its existing visible focus annotation is retained. The dataset files and old split metadata are not edited. All 106,090 eligible-length sliding windows remain available. An epoch permutes the 500 trajectories and samples one window per trajectory, guaranteeing coverage while respecting the time limit. A/B use the same sequence; this is trajectory-balanced sampling, not a promise to traverse every sliding window.

Defaults: effective batch16; common micro chosen from4/2/1; BF16 autocast; FP32 trainable parameters/state; lr1e-4; video betas(.9,.999), action betas(.9,.95); weight decay.01; separate clip norm1; warmup100 and cosine2000. No ROI head, RAS, DeepSpeed, or optimizer offload.

## Queue and budget

Run from GazeWAM with the original VPP2 Python:

```bash
../video-prediction-policy-2/.venv/bin/python -u -m training.vpp2_adapt.queue
```

The queue and all implementation live in GazeWAM. Optional `VPP2_REPO`, `VPP2_WEIGHTS`, `FOCUS_DATASET` variables configure model/data locations; adjust the queue/evaluation interpreter locations when migrating a different directory layout. Existing VPP2 source/environment and base weights are not modified.

Outputs: `results/vpp2_adapt_full500_v1`. The first GPU smoke test establishes the immutable 12-hour training deadline in `budget.json`. Resource probes, model loading, training and saving count toward this wall-clock budget; post-training diagnostics and closed-loop evaluation do not. Restarting the queue never resets the deadline.

For each candidate common micro, each model runs 5 warmup updates +10 measured updates. Require reserved peak≤65.5 GiB on this machine. Choose a common target in multiples of25, using P90×1.15, measured save/load costs and a 30-minute total margin. Both formal experiments are reinitialized; probes are never reused as training starts. The queue runs A, then B. If a budget stop prevents equal final steps, select the highest common paired snapshot that covers all500 trajectories. Unequal extra steps are not used for the A/B comparison.

Every25 updates save paired LoRA/Action/proprio weights. Every100 updates or30 minutes save complete optimizer/scheduler/RNG state, retaining the latest two full resumes. Initial and ending paired weights are also saved. Writes are atomic. `--resume` restores paired weights, both optimizers/schedulers and RNG; sample order is deterministic from the global step.

`queue_status.json`, `child.json`, per-run `status.json`, `steps.jsonl`, `latest.json`, and `comparison_checkpoint.json` record progress, PIDs, losses, speed, memory, coverage and the chosen comparison step. `DONE.json` distinguishes completion from errors. A failed preflight stops formal scheduling instead of silently weakening correctness checks. The queue owns a GPU lock and terminates its active subprocess group when interrupted or when the training deadline expires.

## Evaluation

The adapted policy uses the existing LIBERO client, existing action normalization and the official tensor resize with the focus dataset’s vertical-only image flip (not the legacy double-axis flip). It uses exactly one video prefill per action request, then10 action denoising steps, a32-action horizon and replanning every10 controls.

After training, initial/final video diagnostics use fixed **training** clips, generating1/10-step videos for all10 tasks. They are not held-out validation. The current evaluation plan uses10 official initial states/task (IDs0–9),100 episodes/model,700 control-step cap, original10 settle steps and identical policy/environment seeds. `evaluation_plan.json` overrides the historical training plan’s evaluation count. Completed matching episodes are reused; earlier extra episodes are retained outside the new aggregate. The client sends no oracle annotations. Results include task/overall success, policy/RPC latency and sampled server GPU memory. Evaluations run serially and lie outside the training deadline.

Useful files:
- `data_checks.json`: layout, all-trajectory coverage, matching sample order, future-input isolation.
- `smoke_A/summary.json`, `resume_smoke/summary.json`: real optimizer updates, save/reload and resume checks.
- `smoke_closed_loop_A_b2/adapt_summary.json` and the corresponding B result: two planning chunks through the actual simulator/server after matching image orientation; not a success-rate measurement. The earlier smoke_closed_loop_A directory predates this orientation correction and is only a connectivity check.
- `quick10/closed_loop_A/adapt_summary.json`, `quick10/closed_loop_B/adapt_summary.json`: current100-episode results, when finished. Episode JSON and MP4 files live in the same directories. `quick10/comparison.json` and `quick10/report.md` contain the paired comparison. The root `closed_loop_A` retains the interrupted50-per-task run; `quick10/reused_episodes.json` records reused episodes.
