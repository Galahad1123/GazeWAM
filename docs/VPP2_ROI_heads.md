# 深层K/V的ROI head实验

核心代码在 `training/vpp2_focus/roi_heads.py` 和 `train_roi.py`。冻结原始LIBERO Video DiT及第500步focus LoRA；不改变视频模型参数。

## 特征与标签

输入只有当前RGB（复制左右两份）、任务文本缓存和纯噪声future latent。只执行首个全局DiT前向，跳过VAE解码。
从block39的self-attention读取归一化且已应用RoPE的K，以及V，均detach。没有使用最终flow输出作为head输入。
head独立LayerNorm和K/V线性降维至256维，再给key加显式时空位置嵌入；新query不直接沿用DiT的Q坐标体系。
不读取未来RGB、focus RGB或alpha；未来标注框只在损失中出现。
标签沿用上一轮oracle定义：当前帧及16个未来帧（0–3.2秒）的最小包围框。输出坐标归一化；RAS边界扩张留在推理端，不叠加进回归标签。

## 两个独立实验共享一次冻结模型前向

- Query head：1个可学习query，单层cross-attention，残差+LayerNorm+两层MLP，预测有序xyxy框。损失5×L1+2×(1−GIoU)。
- Mask head：独立K/V投影，将相同位置的左右分支平均、时间维平均，逐token MLP输出14×14概率图。标签为与并集框相交的token；损失BCE+Dice。
- 两个head不共享可训练参数；总loss反传相当于各自训练，分别裁剪梯度。仅冻结特征提取共享。

第一轮500个优化步，有效batch16，通过逐样本提特征/反传累积实现。AdamW学习率1e-4，weight_decay0.01，warmup20步后恒定，随机种子42。每个训练样本重新抽取noise seed。
训练轨迹449条、验证50条，划分沿用数据集。验证使用每条验证轨迹中间的完整窗口，固定seed42；报告50样例的框IoU、框覆盖率、框面积、mask IoU/召回率/面积。Mask阈值固定0.5，尚未调阈值或接入RAS。
绿色框是真值，红色框是预测，叠加在当前观测仅用于显示未来并集位置。不能用验证框IoU代替真实RAS质量和速度评估。

## 运行与迁移

```bash
python -m training.vpp2_focus.train_roi \
 --vpp2-repo /path/to/video-prediction-policy-2 \
 --weights /path/to/VPP2/checkpoints \
 --dataset /path/to/libero10_focus_v2 \
 --adapter /path/to/adapter_000500.pt \
 --output results/vpp2_roi_heads_train_v1 --steps 500 --batch 16
```

预检加 `--probe --steps 3`，使用新的output目录。恢复加 `--resume /path/to/resume.pt`，steps表示目标总步数。
每100步和结束时保存head权重与完整optimizer/scheduler/抽样RNG；head无dropout，训练随机抽样与噪声seed均由记录的NumPy generator决定。
逐步日志steps.jsonl，验证validation_*.json，最终DONE.json。原始focus视频LoRA训练继续保持暂停。

## 本机预检与首轮启动

query head 3,211,780参数，mask head 3,177,729参数。两者共同预检3步，有效batch16，稳态7.43秒/步；allocated峰值33.39GiB，reserved33.69GiB。两组梯度均非零且有限，基础模型始终冻结。预检仅验证链路，3个验证片段不足以评估泛化。
正式训练从新head初始化，500步，输出 `results/vpp2_roi_heads_train_v1`，后台日志 `results/vpp2_roi_heads_launch_v1/train.log`；预计65–80分钟，具体以实际日志为准。Video DiT原训练不恢复。

## 完整验证轨迹可视化

入口 `training/vpp2_focus/visualize_roi.py`。选每任务验证demo45，整条轨迹每隔4个原始帧预测一次，5fps展示，保持原始时间尺度。
使用query500、mask300、video LoRA500；固定噪声seed42，不进行时序平滑。
三栏都是实际RGB观测：左为真实未来并集框（绿），中为预测框（红）+真值（绿），右为mask概率≥0.5区域（青）+真值（绿）。
预测目标依然是当前起0–3.2秒的关注区域并集，不是当前物体检测框；结尾不足完整窗口时不画GT，只显示预测并标注GT不可用。
`results/vpp2_roi_full_episodes_v1/index.html` 为浏览入口，每任务完整MP4及逐预测时刻JSON保存来源帧、时间、预测框、mask概率和真值是否可用。
