# VPP2 focus 视频 LoRA

核心实现位于 `training/vpp2_focus`，不修改外部 VPP2 源码，也不导入数据目录中的 Python 文件。
目前支持单卡 CUDA；多卡分布式尚未实现。初始化为 LIBERO `video_step010000.pt`，不是通用 Stage-2 视频权重。

## 环境与迁移

- VPP2 源码固定到 `a103a1e1784d3e45014549a82238894d3ed85959`，按该仓库安装依赖。
- 使用与该源码兼容的 PyTorch/CUDA 环境；本次测试环境版本随结果记录。无需额外 PEFT 依赖。
- `configs/vpp2_focus/local_environment.freeze.txt` 记录本机包版本，作为迁移参考；新机器应选择匹配其驱动的 PyTorch/CUDA 构建。
- 迁移 GazeWAM、上述源码、VPP2 基础权重/共享编码器、完整 focus 数据集（包括文本缓存、manifest 和 stats）。
- 机器路径只通过以下环境变量指定；无需修改 Python 源码。

```bash
export VPP2_REPO=/path/to/video-prediction-policy-2
export VPP2_WEIGHTS=/path/to/VPP2/checkpoints
export FOCUS_DATASET=/path/to/libero10_focus_v2
export PYTHON_BIN="$VPP2_REPO/.venv/bin/python"
bash scripts/vpp2_focus.sh --mode probe --steps 4 --accumulation 1 --output results/probe_b1
bash scripts/vpp2_focus.sh --mode probe --steps 3 --output results/probe_effective16
```

正式训练（预检通过后单独启动）：

```bash
bash scripts/vpp2_focus.sh --mode train --steps 2000 --output results/focus_lora
# --steps 是恢复后的目标总步数，不是额外步数。
bash scripts/vpp2_focus.sh --mode train --steps 2000 --output results/focus_lora --resume results/focus_lora/resume.pt
# 独立验证；使用与 adapter 相同的 rank/alpha 配置。
bash scripts/vpp2_focus.sh --mode validate --adapter results/focus_lora/adapter_002000.pt --output results/focus_lora_validation
```

## 实验定义

- 首帧为主视角复制两份；未来帧为全局 RGB | focus RGB，无腕部、无 oracle focus 输入。
- 17 帧、224×448、原始帧间隔 4（5fps）。train/val 按演示轨迹分离，默认排除标记为不适合训练的轨迹。
- 40 个 block 的 self-attention 和 cross-attention q/k/v/o、k_img/v_img、两层 FFN 注入 rank16 alpha16 LoRA。
- 原始模型全部冻结，adapter FP32 主参数，矩阵乘法随激活使用 BF16；B 零初始化，dropout0。
- 使用官方 `training_loss`：Beta(7,1) flow matching，原有条件帧/有效帧处理。全局/focus 等权，无额外 mask/CD/action loss。
- AdamW 1e-4、有效 batch16、warmup100、cosine 2000 步；单卡微批次1，梯度累积16。配置位于 `configs/vpp2_focus/default.json`。
- 采样训练窗口采用有放回均匀抽样；`--overfit-clips 8` 固定8个均匀分布片段用于检查过拟合，正式实验应重新初始化。
- 每250步保存并在每任务一个固定验证片段上输出1/10步视频及真实目标。验证不消耗训练随机状态。
- probe 仅进行资源与训练链路检查，结束后生成一个验证任务的1/10步视频；不证明 focus 已学会。

## 结果与检查点

`run.json` 保存全部模型/训练配置、注入层、基础权重大小、VPP2 commit、数据manifest哈希、设备和版本。
`steps.jsonl` 为每优化步的 loss、梯度、同步计时与 allocated/reserved 峰值；包含数据读取、编码、前后向和优化器。
`summary.json` 排除首步后取耗时中位数，外推2000步；不含验证、保存和加载，需要另加开销。
GPU 驱动/其他进程占用不包含在 PyTorch allocated 中。

`adapter_*.pt` 仅保存 adapter 和元信息；`resume.pt` 额外保存 optimizer/scheduler、CPU/CUDA/NumPy/Python RNG 与数据抽样生成器状态。
恢复要求训练配置相同；迁移时可以改变路径参数。只加载自己可信的训练检查点。
训练检查所有冻结参数无梯度并抽样比较其值，检查非零有限梯度与有限loss，最后验证实际adapter清空后精确重载。

CPU 单元测试：`python -m unittest training.vpp2_focus.test_lora`。

## 本机实测（2026-12-02）

RTX PRO 5000 72GB Blackwell，Torch 2.11.0+cu130。未使用量化或CPU卸载，开启梯度检查点。
实际注入480个线性层，共89,784,320个可训练参数。

| 配置 | 测试优化步数 | 稳态秒/优化步 | 峰值allocated GiB | 峰值reserved GiB |
| --- | --- | --- | --- | --- |
| 微批次1，累积1 | 4 | 2.136 | 35.30 | 36.43 |
| 微批次4，累积4，有效batch16 | 3 | 33.137 | 40.03 | 43.03 |
| 微批次8，累积2，有效batch16 | 3 | 34.641 | 45.88 | 50.97 |
| 微批次16，累积1，有效batch16 | 3 | 38.370 | 57.25 | 65.81 |

追加batch8/16测试均通过3步优化、冻结检查、adapter保存重载和1/10步视频推理，没有OOM。
对应目录为 `artifacts/training_probes/vpp2_focus_lora_probe_b8_acc2`、`artifacts/training_probes/vpp2_focus_lora_probe_b16_acc1`；汇总见 `results/vpp2_focus_lora_batch_comparison.json`。
每次排除首步，以后两步中位数估算：batch8的2000步纯训练约19.24小时，batch16约21.32小时。
本轮没有观察到增大微批次的吞吐收益，保留本机micro_batch4/accumulation4配置；短测不代表长时间稳定性测试。

结果分别在 `artifacts/training_probes/vpp2_focus_lora_probe_b1` 和 `artifacts/training_probes/vpp2_focus_lora_probe_b4_acc4`。
两者均通过有限loss/非零梯度、冻结参数检查、实际adapter保存重载和1/10步视频推理。
另在 `artifacts/training_probes/vpp2_focus_lora_resume_test` 实际恢复第3步的完整检查点并完成第4步：33.96秒，峰值allocated40.03GiB，reserved43.03GiB；随后保存和视频推理均通过。
恢复测试确认可继续优化，并未进行跨机器逐位一致性验证。
短测不能证明focus学习成功，loss不同行对应不同片段，不能直接作为收敛曲线。

按batch16外推：250步约2.30小时，500步约4.60小时，2000步约18.41小时（纯训练）。
考虑每250步十任务1/10步验证、保存、加载及长时间运行波动，2000步建议预留19–21小时。
这是短测估算，不是完整训练实测。2000步处理32,000个抽样片段，约为95,422个训练窗口的0.335倍；有放回抽样不保证覆盖所有窗口。
Adapter约343MiB，单个续训检查点约1.1GiB；每250步保留adapter并滚动覆盖resume。

本机可直接选 `--config configs/vpp2_focus/rtx_pro_5000_72gb.json`，有效batch不变。
基础默认配置仍为微批次1、累积16，便于显存更少的机器先做预检。
