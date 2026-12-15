# 保留完整首次 KV，追加 ROI 辅助 attention

新模式 `first-plus-roi` 复用已训练的 B/video 检查点，只训练 action DiT、proprio 编码器和新增辅助分支。Video 基座、Video LoRA、Query head 均冻结。不会重新训练视频模型，也不会从旧的 action 训练结果继续累加步数。

## 缓存和融合

- 第一次全局 Video 前向后，独立复制所有层、所有位置的 K/V，作为原 action mixed-attention 的完整视频输入。RAS 后续的原地更新不会覆盖这份缓存。
- 沿用当前 staged 实现的 focus-only RAS：Query head 从首次深层 K/V 预测未来并集框，扩张 1 个 token；后四次前向仅刷新 focus ROI，涵盖全部五个 latent 时间层。主视角不做后四次刷新。
- 辅助缓存取第 5 次前向的 K/V，没有额外第 6 次全局前向。辅助缓存的主视角以及 focus 非 ROI 位置均置为字面值 0，并提供布尔 ROI mask。各样本独立选框，不跨 microbatch 合并 ROI。
- 每个 action block 复用该层已归一化、已施加 RoPE 的 action query，独立计算对辅助 KV 的 attention；不与原 KV 拼接、不共享 softmax。辅助输出经过独立、无 bias 的线性投影，乘以 `tanh(gate)`，加到原 block 输出之后。
- 每层一个 FP32 标量 gate，初始化为 0；投影正常随机初始化。初始 action 输出与完整首次 KV 基线一致。第一步 gate 可获得梯度，投影梯度为零；gate 打开后投影开始学习。
- 辅助 attention 同时遵守 ROI mask 和原 action-video 可见性 mask。当前配置 action 可见前三个 latent 时间层，辅助路径保持同样限制。无可见 ROI 时辅助输出为零。
- Video 只接收当前 RGB 条件与 128 个文本 token；proprio 保留在 action 路径。这与最新 staged 代码一致。真实未来 focus 和真实 ROI 不输入 action 的缓存构建过程。

实现位于 `training/vpp2_staged/roi_auxiliary.py`、共享缓存构造器和 vendored MoT 的 action 前向入口，全部保留在 GazeWAM。辅助计算支持 activation checkpointing，不依赖可变的全局缓存或 forward hook。

## 使用现有视频检查点训练

配置好项目路径和 policy Python 后，使用已有的 `gazewam_staged_v1`、B/video 检查点：

```bash
python -m training.vpp2_staged.launch --gpus 0 \
  --stage action --variant B --action-conditioning first-plus-roi \
  --video-checkpoint /path/to/video/weights_002000.pt \
  --output /path/to/new_action_aux \
  --steps 2000 --schedule-steps 2000 --warmup 100 \
  --micro 2 --global-batch 16 --lr 1e-4 --save-every 200
```

`python` 应为已安装项目依赖的 policy 解释器，并设置 `POLICY_PYTHON` 供 launcher 使用。多卡只需调整 `--gpus`、`--micro`，保持 global batch 可被 micro × world size 整除。也可通过已有 `scripts/train_staged.sh` 传入相同参数。

工程验证可加 `--probe --steps 3`；不会证明任务成功率提升。断点续训使用同一个 output 和完整 `--resume /path/to/new_action_aux/resume.pt`，不传 `--video-checkpoint`；其余训练设置保持不变。省略 `--action-conditioning` 时从 resume 自动识别架构，禁止在恢复过程中切换架构。

新模式使用 `gazewam_staged_aux_v1` 权重格式，检查点包含 Video LoRA、Query head、action/proprio、辅助投影和 gate、完整缓存策略。旧格式和默认 `replace` 行为不变，不会静默将旧 action 权重改成新模式。

## 推理和监控

```bash
python -m training.vpp2_adapt.evaluate \
  --adapter vpp2_staged_adapter:Policy \
  --weights /path/to/new_action_aux/weights_002000.pt \
  --output /path/to/eval_aux --episodes 20 --no-pair-summary
```

Policy 从检查点自动恢复架构，训练和推理调用同一个缓存构造器。`steps.jsonl` 除原有 loss、显存、耗时和 ROI 刷新记录外，增加每层 `auxiliary_gates`，记录 `tanh(gate)`。单步全局路径的所有 K/V 始终保留，门控不控制它们。

CPU 数值测试覆盖首次缓存不变、非 ROI 置零和屏蔽、零门控输出精确一致、门控/投影梯度、空 ROI、可见性限制、逐样本 ROI、checkpoint 重算与检查点恢复。正式效果需另行训练并闭环评测，与相同初始化、数据和训练量的单步基线比较。
