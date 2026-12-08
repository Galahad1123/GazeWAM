# GazeWAM

面向无腕部相机的 focus 视频、Video DiT LoRA、Action DiT 微调、ROI/RAS 与 LIBERO 闭环实验。

**新机器先阅读：[复现说明](docs/复现说明.md)。** 包括环境安装、路径设置、公开权重地址、focus 数据重建、训练、恢复与评测。当前迁移目标是 Linux x86_64、NVIDIA 80GB 级及以上单卡；不包含分布式训练。

```bash
cp configs/paths.env.example configs/paths.env
# 按复现说明编辑工作目录、Python 解释器及需要的代理。
scripts/gazewam bootstrap
scripts/gazewam download
scripts/gazewam doctor
scripts/gazewam prepare-focus
scripts/gazewam smoke --output workspace/results/smoke_v1
scripts/gazewam train --config configs/experiments/adapt_A.json --output workspace/results/A_v1
scripts/gazewam evaluate --weights workspace/results/A_v1/weights_000475.pt --output workspace/results/A_v1_eval
```

首次 clone 后，代码已齐全；权重、仿真资产和训练数据仍需下载/生成。代码不依赖旧机器的实验结果。

| 目录 | 内容 |
|---|---|
| `annotation/` | 仿真状态恢复、标注、focus 合成、完整数据集校验 |
| `training/vpp2_focus/` | 视频 LoRA、query/mask head、RAS |
| `training/vpp2_adapt/` | 视频 LoRA＋Action DiT 联合适配，A/B 实验 |
| `evaluation/` | LIBERO client、policy server、模型 adapters |
| `analysis/` | Attention、去噪差异、ROI 对照工具 |
| `gazewam/`, `scripts/` | 可迁移路径、安装、下载、预检与启动入口 |
| `configs/`, `requirements/`, `manifests/` | 实验设置、依赖版本、公开资产与源码版本清单 |
| `third_party/` | 固定 VPP2/LIBERO 源码快照和原许可证 |
| `docs/` | 复现操作和方法设计 |
| `workspace/` | 默认运行时数据目录，不提交 Git |

当前验收主线是 VPP2；其他模型 adapter、`training/optimizer_probe/` 和 `analysis/asr/*launch.py` 属于历史/可选实验工具，不由默认 bootstrap 安装其额外依赖。旧设计文档中的绝对路径、结果链接仅描述历史实验，当前操作以复现说明为准。

第三方来源与补丁见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。已有 A/B 475 步结果为 3%/2% 成功率，作为历史记录，不是方法有效性或迁移成功的保证。
