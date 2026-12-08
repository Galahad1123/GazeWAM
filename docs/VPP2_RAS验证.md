# 第500步 LoRA：真实框与预测框的ROI区域刷新

运行入口：`python -m training.vpp2_focus.validate_ras --help`。
核心实现 `training/vpp2_focus/ras.py`，不修改VPP2源码，不更新权重。
真实框结果：`results/vpp2_ras_step500_v1/index.html`；逐任务每组预热1次、计时3次，显存和误差在 `metrics.json`。

仅三组：全局1步、全局10步、10步时间表下首步全局并在后9步仅刷新ROI。
后者保留所有latent的Euler推进；冻结区域复用首步flow预测和各层K/V。
活跃query可以读取全局K/V，cross-attention及FFN只计算活跃token。
原始RoPE位置保留，文本attention mask的query维同步切片。
patch embedding和预处理仍是全局计算，因此并不是所有计算都与活跃比例等比例减少。
每个采样过程独立创建/释放缓存。

## 区域与比较

采用现有每任务一个固定验证窗口、seed42、17帧、224×448、sigma_shift3。
真实future框的时间并集经保守取整映射到14×14单画面token网格，再向外扩1个token，复制到左右两个画面。
第一个latent时间层始终活跃。实际视频token总数5×14×28=1960。
这是静态保守oracle区域，不是预测框，也不是原RAS的自适应区域选择。
已有框面积较大时可能覆盖全部token，不能保证所有任务加速。

每组先预热1次、计时3次。端到端包含编码、DiT、解码及缓存管理，不含模型加载和视频写盘；DiT另用CUDA events测量。
初次任务使用全token活跃的缓存路径对照原始10步的最终latent，数值一致性在parity.json。
MAE采用0–255像素单位，排除首帧，按真实逐帧focus核心mask划分区域，包含左右两幅画面。
真实轨迹存在多解，MAE不能单独判定语义正确；相对full10误差也不等于相对真实未来准确度。
原始单组MP4保留原尺寸；comparison.mp4仅用于展示。

## 训练与清理

正式训练已停止，adapter_000500.pt与完整resume.pt已核验一致，可从500步恢复。
停止前超过500的未保存更新不保留；记录见训练目录paused.json。
清理了5个短测目录的PT和MP4，保留metrics、summary及环境日志；历史LIBERO评测和正式训练结果保留。
删除列表见results/cleanup_manifest.json。

## 首轮结果（全部10任务完成）

每任务3次计时取中位数，再对10任务求均值：

| 方法 | 端到端秒/视频 | DiT秒/视频 | 峰值allocated GiB |
| --- | --- | --- | --- |
| 全局1步 | 0.850 | 0.434 | 34.48 |
| 全局10步 | 4.858 | 4.442 | 34.48 |
| 首步全局、后9步ROI刷新 | 4.007 | 3.590 | 35.98 |

整体端到端加速1.212倍，耗时减少约17.5%。后续步骤平均活跃token占77.4%；task01覆盖全部token，速度约0.99倍，其余约1.10–1.33倍。
全token路径与原推理最终latent最大/平均绝对误差均为0。
抽查task00、task02可见ROI结果较单步清晰，但姿态和运动结果与全局10步存在差异；尚不能声称无损或任务成功率不降。
这是每任务单个验证窗口的oracle可行性验证，未进行在线动作评测。

## Query head预测区域验证

入口增加 `--roi-source query --heads results/vpp2_roi_heads_train_v1/heads_000500.pt`，
视频权重仍为 `results/vpp2_focus_lora_train_v1/adapter_000500.pt`。
结果目录：`results/vpp2_query_ras_step500_v1/`。

直接复用本次生成的首次全局DiT前向，取最后一层self-attention经归一化和RoPE处理的K及V，交给冻结的Query500预测头；不额外运行一次DiT。
只输入当前RGB、文本和未来噪声，真实未来RGB、focus视频与标注框不参与区域选择。
预测归一化框映射为14×14相交token网格，向外扩1个token，复制到左右画面，且第一latent时间层全局保持活跃；后9步固定使用此区域。
因此`active_fraction`包含网格取整、halo和首时间层，不能直接当作预测框的像素面积比例。
真实标注仅用于计算离线误差和`oracle_active_fraction`参考值；`token_box`字段仍是参考真实框网格，预测框在`predicted_box`。
三组、种子、验证窗口、计时方式与上面的真实框实验一致。计时包含Query head和缓存管理。

早期batch/显存/恢复短测已移至`artifacts/training_probes/`，保留少量日志与统计；不参与正式推理。

### Query500结果（10任务完成）

| 方法 | 端到端秒/视频 | DiT秒/视频 | 峰值allocated GiB |
| --- | --- | --- | --- |
| 全局1步 | 0.850 | 0.434 | 34.49 |
| 全局10步 | 4.851 | 4.435 | 34.49 |
| Query预测框，首步全局、后9步ROI刷新 | 4.294 | 3.877 | 35.99 |

端到端整体加速1.130倍、耗时减少11.5%；平均后续活跃token为86.0%，高于真实框对照的77.4%，因此低于其1.212倍加速。
task01、task07覆盖全部token（约0.99倍），其余任务约1.10–1.28倍。
CUDA峰值reserved为37.02 GiB；allocated与reserved不等同于整卡进程占用。
全token一致性最大/平均绝对误差均为0，全部10任务的trace均确认首步1960token、后9步固定预测区域。
抽查task00和task02的三个时间点，ROI生成结果较单步清晰；与全局10步仍有姿态、位置和局部纹理差别，不能据此声称无损。
相对全局10步的逐任务平均MAE，真实ROI内2.84、外1.28（0–255尺度）；只作像素差异参考。
这是离线视频生成验证，每任务一个窗口，尚未评测在线动作成功率。完整统计见结果目录`summary.json`、`metrics.json`。

## 完整轨迹条件预测视频

入口：`python -m training.vpp2_focus.visualize_ras_episodes`，实现保留在GazeWAM。
使用相同的Video LoRA500、Query500、sigma_shift=3和seed42，对验证集每任务demo45的完整轨迹进行三组视频生成。
不把生成帧反馈成下一窗口的条件，不运行仿真动作：每3.2秒从原始轨迹读取新的当前真实RGB作为条件。
Query head只读取此窗口首次全局前向的深层K/V；真实focus只用于对比视频中的GT栏。

每次生成17帧，通常拼接前16帧，下一窗口从下一个3.2秒边界开始。
如果最后只剩一个采样帧，则使用前一窗口的第17帧，避免一次无意义的生成；其他不足整窗的尾部只显示真实轨迹范围内的帧。
输出严格覆盖原始20Hz轨迹的第0、4、8……帧，保持5fps时间轴，不重复、不漏帧。
每个窗口沿用相同seed42，三组使用相同条件和初始噪声。

结果：`results/vpp2_query_ras_full_episodes_v1/index.html`。
每任务一个MP4，四栏为GT、全局1步、全局10步、Query ROI-RAS；每栏内部均为RGB | focus。
橙色边框标记重新接入真实观测的帧，顶部标明轨迹时刻、窗口、条件时刻和预测时间偏移。
重置帧中生成栏两半均为当前RGB，而GT右半始终显示真实focus，这是输入条件与监督目标的正常区别。
逐窗口JSON保留源帧索引、预测框、实际刷新网格、trace、生成耗时和显存。
生成前每组预热一次，此后每窗口每组仅计时一次；与上面每窗口重复3次取中位数的短片基准口径不同。
只保存完整对比视频及一个封面，不额外保存各窗口或各方法的独立MP4。

从GazeWAM目录启动（路径可按迁移后的目录调整，续跑加`--resume`）：

```bash
../video-prediction-policy-2/.venv/bin/python -u -m training.vpp2_focus.visualize_ras_episodes \
  --vpp2-repo ../video-prediction-policy-2 \
  --weights ../../models/VPP2/checkpoints \
  --dataset ../../datasets/libero10_focus_v2 \
  --adapter results/vpp2_focus_lora_train_v1/adapter_000500.pt \
  --heads results/vpp2_roi_heads_train_v1/heads_000500.pt \
  --output results/vpp2_query_ras_full_episodes_v1
```

### 完整轨迹结果

10任务、47个生成窗口，输出705帧（5fps），每条视频9.8–18.8秒。
所有视频的帧数、时间轴覆盖、窗口刷新trace和网页资源链接已验证；各任务首窗口的预测框与此前短片验证完全一致。
验证清单见`results/vpp2_query_ras_full_episodes_v1/verification.json`。

| 方法 | 平均秒/预测窗口 | 峰值allocated GiB |
| --- | --- | --- |
| 全局1步 | 0.848 | 34.49 |
| 全局10步 | 4.863 | 34.49 |
| Query ROI-RAS | 3.986 | 35.99 |

47窗口整体加速1.220倍、耗时减少18.0%，后9步平均刷新78.35%的token。
这些耗时指一次17帧生成，包含尾部未展示的预测帧，不是整条10–19秒视频的生成耗时。
峰值reserved为37.02 GiB。视频编码与模型加载不计入生成耗时。
此处覆盖完整轨迹的更多操作阶段，与之前只取每任务开头窗口的1.130倍结果不直接等价。
抽查task00、task02、task08和观测重置边界可正常展示；视频清晰度不代表运动准确度或动作成功率，尚无在线控制结论。
