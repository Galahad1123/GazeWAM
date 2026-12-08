# Action DiT optimizer benchmark

比较本机实际训练速度与显存：PyTorch GPU AdamW、DeepSpeed ZeRO-2 GPU AdamW、ZeRO-2 CPU offload + DeepSpeedCPUAdam。只执行短暂训练基准，不保存训练权重。原版 VPP2 仓库、模型文件及已有正式训练环境不修改。

实测结果与全部配置对比：[report.md](../../results/action_optimizer_probe_v1/report.md)。原始逐步记录、环境清单和完整性校验保存在同一结果目录。

## 运行

从 GazeWAM 根目录运行：

```bash
python -u training/optimizer_probe/launch.py
python training/optimizer_probe/report.py
```

`launch.py` 顺序启动独立子进程，所有模式使用有效 batch=4。首先每组运行两步预检查并比较初始 loss；随后 micro=1 / accumulation=4 / gradient checkpointing 开启，各预热 5 步、计时 20 步、重复两次。再扫描 micro=2/4，对每组最快的 micro 关闭 checkpointing 再测一次。

结果写入 `results/action_optimizer_probe_v1/`。存在 `summary.json` 的运行会跳过；修改基准配置后必须使用新的结果目录或移动旧目录，不能混用历史结果。OOM 会记录并跳过该扫描项；其他错误会终止控制器。`DONE.json` 表示全套完成，`comparison.json` 和 `report.md` 由聚合脚本生成。`setup_attempts/` 是调试记录，不参与正式统计。

## 输入和计算范围

- 外部 VPP2 源码默认在同级 `../video-prediction-policy-2`；使用 `configs/libero/train_action.yaml` 对应的真实 `LiberoActionModel.training_loss`。
- 权重默认在 `../../models/VPP2/checkpoints/`：`libero/video_step010000.pt`、`libero/action_step030000.pt` 及 `Wan2.1-I2V-14B-480P` 前端组件。
- 数据默认在 `../../datasets/libero10_focus_v2`。固定 seed=123 从 **train split** 抽取窗口；只传入首帧 RGB，横向复制主视角至 224×448，不传入 focus 标注作为条件。
- 完整 Action DiT 和 proprio encoder 可训练；Video DiT 冻结。参数量 929,436,167；AdamW lr=1e-4、betas=(0.9,0.95)、eps=1e-8、weight_decay=0.01、gradient clip=1。
- BF16 autocast，FP32 optimizer state。三组均保留 FP32 可训练参数与 FP32 动量，以 BF16 autocast 执行前向；初始参数都取相同 BF16 量化值。DeepSpeed 只使用 torch_autocast，不启用会将全模型转换为 BF16 存储的 bf16.enabled。初始 loss 容差 1%，不宣称更新过程逐位数值等价。
- 数据从磁盘读入和模型加载在计时外，真实 VAE/CLIP/冻结 Video KV 编码在计时内。该计时不能直接当作包含验证、存盘和 IO 的完整正式训练时长。

## 环境隔离和迁移

本机测试解释器：`.venv-optimizer-probe/bin/python`。Python 3.10.19、torch 2.11.0+cu130、DeepSpeed 0.18.5。该虚拟环境通过 `site-packages/vpp2_runtime.pth` 引用原 VPP2 环境的依赖；`.pth` 内是本机绝对路径，**迁移时需要重建**，不要直接拷贝虚拟环境。

核心实现都在这个目录。其他机器先准备可运行 VPP2 的环境和相同布局的数据/模型，再创建隔离测试环境。建议在新环境中安装匹配当前 torch/CUDA 的 DeepSpeed；不要用无约束安装升级原训练环境的 torch。

本机 CPUAdam 编译使用隔离环境中的 `nvidia-cuda-nvcc==13.0.88`、CUDA runtime 13.0.96、curand 10.4.0.35、ninja 1.13.2。DeepSpeed 安装时设置 `DS_BUILD_OPS=0`，第一次使用时 JIT 编译 CPUAdam。`CUDA_HOME` 指向 `.venv-optimizer-probe/lib/python3.10/site-packages/nvidia/cu13`；其 `lib` 目录额外建立 `libcudart.so -> libcudart.so.13` 和 `libcurand.so -> libcurand.so.10`，供链接器使用。并没有改系统 CUDA。

`launch.py` 设置隔离环境 PATH、CUDA_HOME、MAX_JOBS=4、OMP_NUM_THREADS=8、OPENBLAS_NUM_THREADS=1。单进程 NCCL 使用本机端口 29573，可通过环境变量 `PROBE_PORT` 改写。其他机器应按其 CUDA 安装位置调整 launcher 的 CUDA_HOME，尤其不要机械复用 CUDA 13 的路径。

## 验证和测量口径

每个运行保存 `optimizer_state.json`（动量 dtype/device/字节数）、`parameter_update.json`（采样参数更新幅度）、`records.json`（逐步数据）、`summary.json`（预热后统计）、`run.log`。冻结 Video 参数必须无梯度且版本计数不变。MoT 自身的 training 标志单独开启，冻结 Video 分支保持 eval；实际 checkpoint 调用数必须与开关一致（summary.json 的 checkpoint_calls）。预加载只读取首帧与动作目标，已在三个窗口上核对所有模型输入与原数据加载器逐项完全相同，见 data_equivalence.json。

每个 update 前后 CUDA synchronize；PyTorch 峰值显存每步重置。CPU RSS / NVML 显存每 0.2 秒采样，包括预热。`cpu_lifetime_maxrss_GiB` 还包括模型加载，不能与训练阶段 RSS 混淆。`optimizer_host_seconds` 仅为 host 调用耗时，GPU 异步提交与 CPU 实际执行不等价，不能用它计算两者加速倍数。

本机 CPUAdam 已通过独立微型更新检查，FP32 动量位于 CPU。正式 benchmark 再次验证完整模型的状态与实际更新。测试只回答此硬件、此 Action-only 训练设置下的短程吞吐和显存；不验证长程收敛或任务成功率。
