# 分阶段 batch 容量探测

目标固定为：Video 阶段 global batch 64，Action 阶段 global batch 32。每次只测试一个方案，全部选中 GPU 共同运行该方案；不同 micro 和两个阶段都串行测试。

关系为 `global_batch = micro × GPU数量 × accumulation`。这里 micro 是每张卡一次训练前向的样本数。

| 实际 GPU 数 | 视频 micro 候选（global 64） | 动作 micro 候选（global 32） |
| --- | --- | --- |
| 4 | 1, 2, 4, 8, 16 | 1, 2, 4, 8 |
| 8 | 1, 2, 4, 8 | 1, 2, 4 |

这些是 batch 整除约束下的候选，**不是已经测得的显存上限**。同一硬件上的 A/B 也可能需要不同设置。

## 测试命令

从 GazeWAM 项目根目录，在对应容器的空闲 GPU 上执行。下面沿用先前的分配：H100 测 A，H200 测 B；如需在同一种硬件上测另一个方案，修改 `--variant` 后单独执行即可。

四卡 H100，A：

```bash
bash scripts/probe_staged_batch.sh --variant A --gpus 0,1,2,3
```

八卡 H200，B：

```bash
bash scripts/probe_staged_batch.sh --variant B --gpus 0,1,2,3,4,5,6,7
```

如果 H200 只使用四卡，则改为 `--gpus 0,1,2,3`。必须按实际 GPU 数量测试；不能直接把四卡推荐值套用到八卡。

两个 global batch 默认已经是 64/32，也可以显式指定：

```bash
bash scripts/probe_staged_batch.sh --variant B --gpus 0,1,2,3,4,5,6,7 \
  --video-global-batch 64 --action-global-batch 32
```

Action 阶段默认自动查找该方案最新一次成功的 `staged_check_<A或B>_*/video/summary.json` 中的 Video 权重。也可以指定：

```bash
bash scripts/probe_staged_batch.sh --variant B --gpus 0,1,2,3,4,5,6,7 \
  --video-checkpoint /完整路径/video/weights_000003.pt
```

已有三步测试权重可用于容量检查，不代表它已经训练好。Video 容量试跑不保存新权重，Action 容量测试使用上述指定或自动发现的权重。

常用选项：

- `--dry-run`：只展示 GPU 数、候选值、选用的检查点和输出目录，不启动训练。
- `--stages video` 或 `--stages action`：只测一个阶段。
- `--candidates 1 2 4`：缩小搜索范围；不满足整除条件的候选会跳过。
- `--steps 5`：每档测五步；默认三步，最低三步。
- `--output /完整路径/新的结果目录`：指定输出位置；不要覆盖已完成的目录。

## 实际测试了什么

每个候选启动新的 Accelerate/DDP 进程组，加载真实模型和真实数据，执行三次完整 optimizer update。包括 Video LoRA、B 的 Query Head，或完整 Action/proprio 的前向、反向、梯度累积、梯度同步和 FP32 AdamW 状态。

显存取全部步骤、全部 rank 的最大值，覆盖第二步开始已有 AdamW 状态的情况；吞吐使用排除首步后的 step 耗时中位数。显存、吞吐均包含实际 global batch 所需的梯度累积，不是仅做一次前向。

默认安全标准：各卡 PyTorch 峰值 reserved 不超过总显存的 90%，且每步结束采样到的空闲显存至少为 `max(8 GiB, 总显存×10%)`。余量可通过 `--memory-fraction` 和 `--min-free-gib` 调整。结束时空闲值不是连续采样的物理显存最低点，报告同时保留 PyTorch 的分配/预留峰值。

遇到某个 rank 的 OOM，会清理该候选的整个进程组，并停止尝试更大的 micro。其他异常（模型加载、数据、NCCL、超时等）会标记为失败，不会当成显存上限或继续给出该阶段推荐值。每个候选默认超时一小时，可用 `--timeout` 调整。

容量试跑不保存大型模型/优化器检查点，也不修改用于初始化的 Video 检查点。成功后会生成推荐值的 `--probe` 验证命令，用于进一步检查正常协议下的保存、重载和推理。

## B 的 ROI 与批量实现

Video 阶段：监督 Video DiT、首次特征前向、Query Head 都支持真实批量计算；仅复用的上游当前帧 VAE helper 仍逐图编码。

Action 阶段：A 的视频首次前向支持批量；B 对每个样本独立构造五次局部前向的 KV，再组成批量 KV，交给 Action DiT 做一次真实批量训练前向/反向。各样本使用自己的 ROI，不取 batch 内 ROI 并集，也不让一个样本的缓存进入另一个样本。B 的冻结视频计算目前仍逐样本执行，所以 micro 更大不一定吞吐更高。

**B/Action 默认 `--action-roi full-focus`**：先正常运行 Query Head，但压力测试的后四次前向刷新整个 focus 半幅，共 980 token，主视角 KV 保持首次结果。这样不会因为三步测试权重的预测框偏小而过分乐观地估算容量。

该模式只允许在 `--capacity-only` 中启用，不写训练权重，正常训练和推荐的验证命令仍使用预测 ROI。由 full-focus 测得的速度是保守压力场景速度，并非正式预测 ROI 的精确速度。如已有可靠的 ROI 头并希望测实际场景吞吐，可另开一次 `--action-roi predicted` 测试；这时结果只覆盖该检查点实际预测到的区域大小。

## 看哪里、怎样采用结果

默认目录：`lizk/results/gazewam/staged_batch_<方案>_<UTC时间>/`。

- `plan.json`：实际 GPU 数、global batch、候选、初始化检查点。
- `status.json`：当前正在测试的阶段、micro 和日志路径。
- `video/progress.json`、`action/progress.json`：各候选结果。
- `video/micro_*/launch.log`、`action/micro_*/launch.log`：每档完整日志。
- 根目录 `summary.json` 及两个阶段的 `summary.json`：最终推荐。

关键字段：`recommended_micro` 是**吞吐最快的安全候选**；`max_safe_micro` 是最大安全候选；`largest_completed_micro` 允许包括完成了但余量不足的候选，因此不应直接作为正式训练设置。推荐值附带 `recommended_accumulation` 和 `verification_command`。

假设最终得到视频 micro=4、动作 micro=2，则正式训练分别使用：

```bash
# 仅为采用结果的格式示例，不代表已经测得 4/2 最优。
bash scripts/train_staged.sh --gpus 0,1,2,3 --stage video --variant B \
  --micro 4 --global-batch 64 --steps 2000 --output "$RUN/video"
bash scripts/train_staged.sh --gpus 0,1,2,3 --stage action --variant B \
  --micro 2 --global-batch 32 --steps 2000 --output "$RUN/action" \
  --video-checkpoint "$RUN/video/weights_002000.pt"
```

本次扩展更新了训练实现指纹。已有旧版 Video `weights_*.pt` 可作为本次容量测试初始化；旧版 `resume.pt` 不应直接跨版本续训。正式训练开始前先确定卡数、两个阶段的 micro/global batch 与学习率计划，之后续训保持这些设置和训练代码一致。扩大 global batch 不会自动放大学习率，本脚本只测容量和执行速度。

## 开发验证

20 项测试通过，包含多样本不同 ROI 的缓存等价、单次视频批量前向与独立样本等价、真实小型 Action DiT 的批量梯度与逐样本累积等价、OOM/非 OOM 区分及候选推荐规则。

在当前开发容器的 48GB 4090 上，B 视频阶段 `micro=2, global_batch=2` 完成三个真实优化步，Video LoRA 和 ROI 优化器各更新三次，峰值 allocated 37.50 GiB、reserved 37.73 GiB。结果位于 `lizk/results/gazewam/staged_batch_impl_video_B_micro2_20261212/`。这是批量训练实现验证，不是 H100/H200 的推荐值；对应硬件上的 64/32 全局 batch 仍需运行本文的容量探测命令。
