# 多卡联合训练与 Batch 探测

新增独立入口，不修改原 `training/vpp2_adapt/run.py`、`core.py`、官方源码或已有单卡检查脚本：

- `scripts/train_distributed.sh`：Accelerate 单卡 / 单机多卡 DDP 联合训练。
- `scripts/probe_batch.sh`：真实优化步的容量和吞吐量搜索，可为 A/B 各分配一张卡并行测量。
- `training/vpp2_adapt/run_distributed.py`：新训练器，含检查点与断点恢复。

保持 Video DiT rank16/alpha16 LoRA、完整 Action DiT/proprio、detached Video KV、原损失和 FP32 CUDA AdamW。Video 与 Action 分别 forward/backward，梯度累积后统一更新。Video 基础权重、VAE、CLIP 保持冻结。两个可训练参数集合分别由 DDP 封装，避免重复注册共享的 Video 参数；冻结模型每卡独立加载，不广播整个 14B 主干。

## 1. 选择 CUDA 12.8 环境

在目标双 H200 容器中：

```bash
source /inspire/hdd/project/financemodel/liuzhenyang-240108540154/lizk/envs/gazewam-policy-cu128/activate-gazewam.sh
cd "$GAZEWAM_ROOT"
scripts/gazewam doctor
```

新脚本继承 `GAZEWAM_PATHS_FILE`；未选 cu128 profile 时仍遵循原默认环境。Accelerate 使用仓库内 `configs/accelerate/gazewam.yaml`，不依赖用户目录中的默认配置。

`--gpus` 指当前可见 GPU 集合中的索引：例如已有 `CUDA_VISIBLE_DEVICES=3,5` 时，`--gpus 0,1` 使用物理 3、5，`--gpus 1` 使用物理 5。未设置可见设备掩码时，索引直接作为 CUDA 设备索引。

## 2. 两种 GPU 分配方式

| 方式 | A 占用 | B 占用 | 适用情况 |
|---|---|---|---|
| 双卡 DDP 训练一个方案 | GPU 0、1 | 暂不启动 | 验证/加速同一个方案 |
| A/B 并行 | GPU 0 | GPU 1 | 两个独立实验同时训练 |

双卡 DDP 是数据并行，每卡都有完整模型，不会把两张卡的显存合并为一张大卡。两张卡同时各自跑一个 A/B 实验时，每个实验的 world size 都为 1。不要同时启动两个各占全部两卡的 DDP 作业。

批大小关系：

```text
全局有效 batch = 每卡 micro batch × GPU 数量 × 梯度累积次数
```

默认全局 batch 为 16；脚本要求整除，不会悄悄改变它。例如双卡 micro=2 时累积 4 次，单卡 micro=2 时累积 8 次。每个 rank 消费全局采样序列的不同位置，避免 DataLoader 与手动切分造成重复分片。学习率调度每次全局优化更新只前进一步。

## 3. 双卡训练 / 恢复测试

先测试 A 的双卡训练、保存重载与动作推理：

```bash
DDP_OUT="$GAZEWAM_RESULTS/ddp_A_$(date +%Y%m%d_%H%M%S)"
bash scripts/train_distributed.sh --gpus 0,1 \
  --variant A --micro 1 --global-batch 16 --steps 2 --probe \
  --output "$DDP_OUT"
```

再从完整状态恢复到第 3 步：

```bash
bash scripts/train_distributed.sh --gpus 0,1 \
  --variant A --micro 1 --global-batch 16 --steps 3 --probe \
  --resume "$DDP_OUT/resume.pt" --output "$DDP_OUT"
```

`--steps` 是目标总步数。恢复要求 variant、micro、world size、global batch、学习率/调度、数据清单、权重清单和实现版本一致。完整状态包含两个优化器、两个调度器及每个 rank 的 RNG。此入口只接收自己写出的 `resume.pt`；推理权重仍兼容已有 `vpp2_adapt_adapter`。

恢复测试通过应看到 `summary.json` 中 `completed_steps=3`、`start_step=2`、各 rank 的 `optimizer_updates` 两项均为 1，以及 `checkpoint_reload_and_inference_checked=true`。首次两步测试则各 rank 两项均为 2。

如需验证 B 的双卡模式，换成 `--variant B` 并使用新的输出目录。

## 4. 为 A/B 各占一卡寻找 micro batch

```bash
BATCH_OUT="$GAZEWAM_RESULTS/batch_AB_$(date +%Y%m%d_%H%M%S)"
bash scripts/probe_batch.sh --gpus 0,1 --variants A B --parallel-variants \
  --global-batch 16 --candidates 1 2 4 8 16 --steps 3 \
  --output "$BATCH_OUT"
```

A 固定 GPU 0，B 固定 GPU 1。每个候选值在全新的子进程中重新加载模型并运行 3 个完整优化步；同一个 GPU 上的候选依次执行，两个 GPU 可并行。搜索包含 Video 前反向、Action 前反向、梯度累积、裁剪和两组 AdamW 状态初始化及更新。

默认要求峰值 PyTorch reserved 不超过总显存的 85%，且优化步后的剩余显存至少为 `max(8 GiB, 15% 总显存)`。可用 `--memory-fraction`、`--min-free-gib` 调整。此值为训练探测的余量，不是对其他进程变化的保证。

推荐的是满足余量要求的**实测吞吐量最高**的候选，不一定是最大 micro。吞吐量统计排除第一优化步；3 步是短测，适合筛选，再用推荐值进行完整短测/较长计时。出现明确 CUDA OOM 后停止更大候选；其他错误会使该方案探测失败，不会伪装成容量限制。每个候选的日志为 `A/micro_N/launch.log` 或 `B/micro_N/launch.log`。

搜索结果在 `$BATCH_OUT/summary.json`，每个方案包含：

- `recommended_micro`、`recommended_accumulation`、`max_safe_micro`。
- 每个候选的吞吐量、显存峰值、余量和失败状态。
- `verification_command`：按推荐值进行完整两步 + 保存重载 + 动作推理检查的命令。

容量搜索模式不保存大检查点、不运行动作推理，不能替代完整短测。搜索结束时会打印 `verification_command`；请先执行它，再用该 micro 正式训练。

也可以单独为双卡 DDP 搜索，此时所有候选都占两张卡：

```bash
bash scripts/probe_batch.sh --gpus 0,1 --variants A \
  --global-batch 16 --candidates 1 2 4 8 --steps 3 \
  --output "$GAZEWAM_RESULTS/batch_A_ddp_$(date +%Y%m%d_%H%M%S)"
```

单卡与双卡结果不能互相套用：DDP 有通信缓冲，累积次数和每卡负载也不同。

## 5. 一条命令后台训练 A/B

双 H200 已完成容量测试和 A/B 完整短测（检查点保存、重载及推理）。当前推荐 A/B 均使用 micro=16、global batch=16，各占一张卡。无需手动激活环境，在项目根目录运行：

```bash
bash scripts/train_ab_background.sh
```

脚本自动选择持久化的 cu128 环境，A 使用第 0 张可见 GPU，B 使用第 1 张。两项任务独立训练 2,000 步，学习率 1e-4，warmup=100，cosine schedule=2,000，每 100 步保存推理权重和完整恢复状态。保持 Video LoRA + Action DiT 全量联合训练及 detached Video KV。

脚本使用 `nohup` 和 `setsid` 启动后台独立会话，提交后返回终端，关闭 SSH 不会因终端挂断而结束训练。容器终止、服务器关机或调度器回收仍会结束进程，需要从检查点恢复。

每次调用创建新的 `$GAZEWAM_RESULTS/train_AB_<UTC时间>_<PID>/`，重复运行会提交新任务。目录包含：

- `A.log`、`B.log`：启动与训练日志；脚本会打印可直接复制的 `tail -F` 命令。
- `A.pid`、`B.pid`：后台监督进程 PID。
- `A.command.sh`、`B.command.sh`：本次实际训练命令，供追溯配置。
- `A.exitcode`、`B.exitcode`：任务结束后出现，0 表示正常退出；异常结束还应查看训练器的 `status.json` 和日志。
- `A/`、`B/`：分别保存训练指标、状态、推理权重和 `resume.pt`。

只检查启动命令，不占 GPU 训练、不创建结果目录：

```bash
bash scripts/train_ab_background.sh --dry-run
```

2,000 步是首轮预算，不保证收敛；建议统一评测 500、1,000、1,500、2,000 步的闭环成功率。A 预计 13–14 小时，B 预计 15–17 小时，并行总耗时以 B 为准，估算不包含闭环评测。每个方案保存的推理权重和两份完整恢复状态合计约 100 GiB。`weights_*.pt` 可交给原评测入口使用。

## 6. 已完成验证与边界

在开发环境以两个真实 CPU/Gloo 进程运行 Accelerate 测试：分布式梯度与单进程全局 batch 参考一致，Action backward 不改变 Video LoRA 梯度，冻结主干不变，两个优化器及调度器同步，恢复到第 3 步与连续训练一致。另检查 batch 整除/采样覆盖、可见 GPU 掩码、OOM 分类、显存余量与吞吐量推荐。

```bash
scripts/gazewam-cu128 policy -m unittest discover -s tests -p test_distributed_training.py -v
```

开发节点只有一张约 48 GiB GPU；双 H200/NCCL 的实际训练、恢复和 micro 容量需要在目标节点执行上面的命令。CPU 数值测试不等同于真实大模型双卡验收。

2026-12-09 本地验证记录：完整测试套件 20 项通过；单卡真实 VPP2 经新入口完成累积前反向与 Video LoRA 更新，在 Action AdamW 状态初始化时因当前 47.37 GiB 卡显存不足而失败。batch 搜索正确记录 `cuda_oom`、`recommended_micro=null`，没有把失败判成成功；该结果不代表 H200 容量。日志：`lizk/logs/gazewam_setup_cu128/distributed_local_capacity_v2.log`，报告：`lizk/results/gazewam/distributed_local_capacity_20261209_v2/summary.json`。
