# Action-aware Selective Refinement：VPP2 实施与验证方案

> **文档用途**：作为 Codex 在当前 VPP2
> 项目仓库中执行代码审查、实现、实验和验证的任务说明。\
> **核心目标**：在保持全局视频预测能力的前提下，将额外的视频去噪计算分配给真正有助于动作预测的时空区域。\
> **推荐路线**：先实现可观测性和离线反事实评估，再训练轻量级 Utility
> Predictor，最后实现真正的稀疏局部多步去噪。\
> **重要原则**：先检查仓库中的真实实现和
> checkpoint，不要假设模块名称、张量形状、去噪参数化或 KV Cache
> 接口与论文描述完全一致。

------------------------------------------------------------------------

## 1. 问题定义与研究目标

标准的全局单步 Video Prediction 将所有视频 tokens
以相同计算预算处理。但在机器人操作中，不同区域对动作决策的价值不同：

-   机械臂末端、目标物体、接触区域和目标容器通常与动作高度相关；
-   某些背景区域虽然纹理复杂或运动明显，却未必影响动作；
-   某些关键区域即使外观变化不大，也可能对抓取、插入或放置精度非常重要。

本项目拟研究：

**Action-aware Selective Refinement (ASR)**

先对整个未来视频进行一次全局粗预测，再估计每个时空区域的额外去噪收益，只对高收益区域进行局部多步细化，其他区域保留单步预测结果或缓存特征。

核心流程：

``` text
Observation + Language + Robot State
                 |
                 v
       Global One-step Video DiT
                 |
       Coarse Video Latent / KV
                 |
       +---------+----------+
       |                    |
       v                    v
 Action-to-Video       Temporal Latent
 Attention             Difference
       |                    |
       +---------+----------+
                 |
                 v
       Action Utility Predictor
                 |
          Spatiotemporal
          Region Selection
                 |
       +---------+----------+
       |                    |
       v                    v
 Active Regions        Inactive Regions
 Local Multi-step      Keep One-step
 Refinement            Cache / Features
       |                    |
       +---------+----------+
                 |
                 v
        Updated Video KV Cache
                 |
                 v
              Action DiT
                 |
                 v
             Action Chunk
```

### 1.1 研究问题

本项目不是简单判断"哪里运动最大"或"哪里 Attention 最大"，而是估计：

> **对某个时空区域增加去噪计算，是否能够降低当前样本的动作预测误差？**

需要区分三个概念：

  --------------------------------------------------------------------------------
  概念                    含义                             可能的信号
  ----------------------- -------------------------------- -----------------------
  Task/Action Relevance   区域是否与当前动作有关           Action-to-Video
                                                           Attention

  Prediction Change /     单步预测在该区域是否可能不充分   相邻帧 latent
  Difficulty                                               差异、Student-Teacher
                                                           差异

  Refinement Utility      细化该区域能否改善动作预测       局部 KV 替换后的 Action
                                                           Loss Improvement
  --------------------------------------------------------------------------------

其中第三项是最终希望学习和预测的目标。

------------------------------------------------------------------------

## 2. 方法总览：A + C 为主，B 作为可选辅助

### 2.1 A：Action Attention + Temporal Latent Difference

A 是低成本启发式方案，不需要额外训练模型。

#### Action Attention

如果 VPP2 的 Action DiT 在 MoT 或 cross-attention 中直接读取 Video DiT
的 Key/Value，则提取 Action Query 对 Video Key 的注意力权重：

\[ A\_{a`\rightarrow `{=tex}v}\^{(l,h)} = `\operatorname{Softmax}`{=tex}
`\left`{=tex}( `\frac{Q_a^{(l,h)}K_v^{(l,h)\top}}{\sqrt d}`{=tex} +M
`\right`{=tex})\_{`\text{video columns}`{=tex}} \]

其中： - (l)：Transformer layer； - (h)：attention head； -
(Q_a)：Action Queries； - (K_v)：Video Keys； - (M)：仓库中原有的
attention mask。

对选定层、head 和 action query 聚合，得到 token 级分数：

\[ S_i\^{attn} = `\operatorname{Aggregate}`{=tex}*{l,h,j}
A*{j,i}\^{(l,h)} \]

建议先实现简单 mean aggregation，同时保留逐层、逐 head 和逐 action-query
的原始分数，便于后续分析。不要在未检查 attention mask 的情况下把被 mask
的位置纳入分数。

注意： - 必须确认 Action Query 确实能够访问 Video Tokens。 - 如果是
joint attention，需要从真实 attention matrix 中取 Action Query × Video
Key 子矩阵。 - 如果是 cross-attention，则从对应 cross-attention
权重提取。 - 如果使用 FlashAttention 等 fused kernel 不返回 attention
weights，可先在少数指定层实现仅用于分析的 attention-weight
重算/调试路径，不要为了可视化长期关闭所有高效 attention。 -
不要假设所有层的 attention 都同样有意义。先可视化不同层、不同 action
denoising step 的差异。

#### Temporal Latent Difference

从单步预测得到的 clean/predicted video latent
中，计算相邻时间位置的差异：

\[ D\_{t,h,w} = `\left`{=tex}\| z\_{t,h,w}-z\_{t-1,h,w}
`\right`{=tex}\|\_2 \]

要求： - 必须确认 Video Latent 的真实时间维度和空间维度； - 在相同空间
token 位置上比较相邻 latent 帧； - 对 channel 维度求范数； -
记录是否需要按样本或通道归一化； - 如果有多个 camera view，先按 view
分开计算，再按明确规则合并； -
对第一个时间位置没有前一帧的情况，按实现约定置零或不参与统计。

**解释边界**：latent difference 是动态变化代理信号，不等价于 optical
flow，也不等价于预测不确定性。相机运动、遮挡、VAE 表征和 latent
时间压缩都可能影响该指标。

#### A 的启发式分数

先将 Attention 和 Difference 在每个样本内部做稳定归一化（例如
percentile/rank normalization 或带 epsilon 的
min-max/z-score；需要通过可视化确认无异常值），然后比较：

\[ S_i\^{A} = `\widetilde `{=tex}S_i\^{attn}
`\left`{=tex}(1+`\lambda`{=tex}`\widetilde `{=tex}D_i`\right`{=tex}) \]

同时保留以下 ablation： - Attention only； - Latent Difference only； -
Attention + Difference； - Random selection。

不要只报告组合分数，必须报告各个单独信号的表现。

### 2.2 B：Student-Teacher Prediction Difference（可选）

如果仓库中已有可用的多步 Teacher 和单步 Student，可以计算：

\[ E_i = `\left`{=tex}\| z_i^{teacher}-z_i^{student}
`\right`{=tex}\|\_2\^2 \]

它表示 Student 与 Teacher
在该区域的预测差异，可作为"单步预测可能不充分"的代理标签。

可选训练一个轻量 Error Predictor：

\[ `\hat `{=tex}E_i = f\_`\phi`{=tex}(H_i\^{student}) \]

或使用更丰富的输入：

\[ `\hat `{=tex}E_i = f\_`\phi`{=tex}(H_i^{student},S_i^{attn},D_i) \]

注意： - 计算 Teacher 标签会增加离线成本； - 训练 Error Predictor
会增加额外训练成本； - Student-Teacher 差异不等于动作收益； - Teacher
不一定在每个区域都比 Student 更准确； - 若 Teacher 和 Student
来自不同权重，必须检查特征空间和 KV Cache 是否兼容。

因此，B **不是第一阶段必需项**。先完成 A 和 C 的核心验证。只有当 B 对 C
的 Utility 预测有明确增益时，再将它纳入最终方法。

### 2.3 C：Local KV Replacement + Action Loss Improvement（核心监督）

C 不需要真实环境成功率，也不需要每个候选区域都执行机器人 rollout。

使用数据集中已有的 Ground-truth Action Chunk，直接测量局部 KV
替换是否改善 Action DiT 的预测损失。

对同一条训练样本，固定： - Observation； - Language instruction； -
Robot proprioception/state； - Ground-truth Action Chunk； - Action
diffusion timestep/noise（若 Action DiT 使用扩散/Flow Matching）； -
其他随机变量和推理配置。

先得到单步 Video KV Cache：

\[ `\mathcal `{=tex}C\^{S} \]

再得到兼容的多步细化 KV Cache：

\[ `\mathcal `{=tex}C\^{R} \]

其中 (S) 表示 single/coarse，(R) 表示 refined。

基线 Action Loss：

\[ `\mathcal `{=tex}L\_{base} = `\mathcal `{=tex}L\_{action}
`\left`{=tex}( `\pi`{=tex}\_`\psi`{=tex}(`\mathcal `{=tex}C^S),a^\*
`\right`{=tex}) \]

对第 (i) 个时空 block，构造只替换该 block 的 KV Cache：

\[ `\mathcal `{=tex}C\^{(i)} =
(1-M_i)`\odot`{=tex}`\mathcal `{=tex}C\^S +
M_i`\odot`{=tex}`\mathcal `{=tex}C\^R \]

这里的 (M_i) 必须正确映射到每一层 K/V 中对应的 Video Token
位置；不要替换文本 tokens、Action tokens 或其他非目标 token。

替换后的 Action Loss：

\[ `\mathcal `{=tex}L_i = `\mathcal `{=tex}L\_{action} `\left`{=tex}(
`\pi`{=tex}\_`\psi`{=tex}(`\mathcal `{=tex}C^{(i)}),a^\* `\right`{=tex})
\]

定义局部细化收益：

\[ `\boxed{
R_i=\mathcal L_{base}-\mathcal L_i
}`{=tex} \]

解释： - (R_i\>0)：细化该区域降低了动作预测损失； -
(R_i\<0)：细化该区域增加了动作预测损失； -
(R_i`\approx 0`{=tex})：细化收益不明显。

**关键要求：复用仓库真实的 Action Training Loss。** 如果当前 Action DiT
训练的是 noise/velocity prediction，就使用对应的训练 target 和
loss；不要擅自改成原始动作坐标 MSE。

这只是离线的 action-prediction proxy，不等同于真实任务成功率。最终仍需用
benchmark rollout success rate 验证，但不需要在 Router 的每次推理中计算
reward。

------------------------------------------------------------------------

## 3. C 的实现前置检查：KV Cache 是否可比较

在实现局部替换之前，Codex 必须确认以下问题。

### 3.1 Multi-step KV Cache 从哪里来？

优先检查： 1. 仓库是否保留原始 multi-step Teacher checkpoint； 2.
Teacher 是否能输出与 Action DiT 接口一致的逐层 K/V； 3. 单步 Student
与多步 Teacher 的 Video Token 排列、hidden dimension、head
数、RoPE/position encoding 和 layer 对应关系是否一致； 4. Action DiT
是否曾在相同分布的 Video KV 上训练。

如果 Teacher 与 Student 是不同权重，直接替换可能产生 feature
distribution mismatch。必须通过以下对照判断： - 全部使用 Student KV 的
Action Loss； - 全部使用 Teacher refined KV 的 Action Loss； -
只替换单个 block 的混合 KV Action Loss； -
如果可行，使用同一个可多步采样的模型，比较它的 coarse/one-step 与
refined/multi-step KV，以减少权重差异带来的混淆。

**不要默认不同 checkpoint 的 KV 可以直接混合。**
如果无法证明接口和表征兼容，先将 C 标记为 blocked，并报告原因。

### 3.2 KV Cache 的提取时机

检查 VPP2 原始实现中： - Video DiT 在哪个 timestep/sigma 产生供 Action
DiT 使用的 K/V； - K/V 是每层的输入投影结果、输出缓存，还是其他形式； -
是否包含 timestep embedding、RoPE 或其他位置处理； - 多步采样时，Action
DiT 应读取哪一个 denoising step 的 K/V； - 每个 camera view、latent
frame 和 spatial token 的顺序。

单步和多步 K/V 必须遵守同一个 Action DiT 消费接口。不能仅因为 tensor
shape 相同就认为语义兼容。

### 3.3 Block-level 替换

不要第一版就做 token-level 全量扫描。将时空 tokens 分成 block，例如： -
时间维度：按 latent frame 或相邻 latent frames 分组； -
空间维度：固定大小的 (h_b`\times `{=tex}w_b) patch； - 多视角：每个 view
独立分组，之后再比较是否需要跨 view 联合选择。

具体 block 大小应从真实 latent/token shape
推导，并通过配置设置，不能硬编码假设。

候选 block 建议使用： - Action Attention Top-K； - Latent Difference
Top-K； - 两者并集； - 少量 Random blocks（用于减少只测试 Attention
候选带来的 selection bias）。

这样既能控制离线计算成本，也能检查低 Attention
区域是否存在被漏掉的高收益区域。

### 3.4 局部替换的正确性测试

必须实现以下测试： 1. 空 mask 替换后，结果与纯单步 KV 完全一致； 2. 全 1
mask 替换后，结果与纯 refined KV 完全一致； 3. 单 block mask 只修改目标
Video Token 的 K/V； 4. 文本、Action 和非目标 Video Token 不被修改； 5.
每层 K/V 的 batch、head、token 和 head-dimension 对齐； 6. 替换前后没有
NaN/Inf； 7. 固定随机种子后，Action Loss 对照可复现。

------------------------------------------------------------------------

## 4. Action Utility Predictor

C 得到每个候选 block 的离线收益标签 (R_i)。训练一个轻量级
Predictor，推理时估计局部细化收益。

### 4.1 输入特征

第一版建议使用：

\[ x_i= \[ `\operatorname{Pool}`{=tex}(H_i\^{video}),
`\widetilde `{=tex}S_i\^{attn}, `\widetilde `{=tex}D_i\] \]

其中： - (H_i\^{video})：单步 Video DiT 的对应 token hidden states； -
(S_i\^{attn})：Action-to-Video Attention； - (D_i)：Temporal Latent
Difference； - Pool：对 block 内 tokens 做 mean pooling，必要时增加 max
pooling。

先实现简单 MLP，不要引入大型额外网络。

可选地，后续再加入： - Student-Teacher Error (`\hat `{=tex}E_i)； -
Robot state embedding； - Language/task embedding； - Camera-view
embedding； - timestep/frame-position embedding。

### 4.2 预测目标

基础版本采用回归：

\[ `\hat `{=tex}R_i=f\_`\phi`{=tex}(x_i) \]

\[ `\mathcal `{=tex}L\_{utility} =
`\operatorname{SmoothL1}`{=tex}(`\hat `{=tex}R_i,R_i) \]

同时报告： - Spearman rank correlation； - Top-K positive-utility
precision/recall； - 正收益 block 的识别率； - 不同 task、object、camera
view 下的泛化。

可选增强： - 对正/负收益 block 做分类； - 使用 pairwise ranking
loss，让高收益 block 的预测分数高于低收益 block； - 对不同样本的 Action
Loss Improvement 做适当归一化，避免不同样本 loss scale 差异主导训练。

第一版不要同时加入过多目标，先用 SmoothL1 regression 跑通。

### 4.3 训练数据划分

必须按 trajectory、episode 或 task 做 train/validation/test
隔离，不能把同一条轨迹的相邻帧随机分到训练集和测试集，避免数据泄漏。

Utility 标签生成和 Predictor 训练只使用训练集。验证集用于调节 Router 和
Top-K；测试集只用于最终报告。

------------------------------------------------------------------------

## 5. 推理阶段：Selective Refinement

推理阶段目标：

1.  全部 Video Tokens 先经过一次全局粗预测；
2.  提取单步 Video Hidden States、Action Attention 和 Latent
    Difference；
3.  Utility Predictor 为每个 block 输出 (`\hat `{=tex}R_i)；
4.  选择 Top-K 或满足预算约束的 block；
5.  对选中 block 做局部多步 refinement；
6.  未选中 block 保留单步结果；
7.  形成与原 VPP2 Action DiT 接口兼容的更新后 KV Cache；
8.  运行原 Action DiT 得到 Action Chunk。

### 5.1 第一版选择策略

使用固定 active ratio，便于消融：

\[
`\mathcal `{=tex}M=`\operatorname{TopK}`{=tex}(`\hat `{=tex}R,rN\_{blocks})
\]

建议先测试 active ratio： - 10%； - 20%； - 30%； - 50%； - 100%。

同时实现： - Random Top-K； - Action Attention Top-K； - Latent
Difference Top-K； - A heuristic； - Learned Utility Top-K； - Oracle
Utility Top-K（仅离线评估上限）。

不要把 100% active 当作加速方案；它是 full-refinement 质量上限对照。

### 5.2 真正的局部多步计算

注意：**只在输出端用 mask 替换 KV，不会自动降低 Video DiT
的实际计算量。**

要获得真实加速，需要在多步 refinement 中： - 只对 active Video Tokens
计算新的 Q/K/V 和 FFN； - active queries 可以 attend 到 active K/V
和缓存的 inactive K/V； - inactive tokens 的 K/V 在 refinement
过程中保持缓存； - active tokens 每个 refinement step 更新其 hidden
states/K/V； - 正确维护 timestep/noise embedding、RoPE、attention mask
和 token position； - 对所有需要更新的 Video DiT blocks/layers
保持一致。

第一阶段可以先用 dense multi-step Teacher 生成 refined KV，离线构造 C
的标签；这只是离线评估，不代表已经实现稀疏加速。

如果当前 Video DiT 的结构或 fused attention 不支持高效 active-query +
cached-KV 计算，先报告工程限制，不要把 dense 计算包装成 selective
speedup。

### 5.3 局部时空一致性

局部 token 独立更新可能产生空间/时间边界不连续。建议： - block
选择时加入相邻 block 扩张或 halo tokens； - 让 active query 可以读取全局
inactive K/V； - 评估不同 block size 和 halo size； - 对相邻 latent
frames 的关联区域做联合选择； - 可视化 refinement 前后的
latent/video，检查边界和时序抖动。

------------------------------------------------------------------------

## 6. 实验计划

按以下阶段推进，不要跳过阶段性验证。

### Phase 0：仓库审查与 baseline

任务： - 定位模型和配置； - 确认单步/多步 checkpoint； - 确认 Action
Loss； - 跑通少量样本的原始 VPP2； - 保存 baseline prediction、Action
Loss、推理延迟和显存。

交付： - `docs/asr_repo_audit.md`； - baseline 配置和日志； -
一条可复现命令。

### Phase 1：Importance Signal 可视化

实现： - Action-to-Video Attention 提取； - Temporal Latent
Difference； - 两种信号的时空 map 可视化； - 按 view/frame 展示； - 与
observation/future frame 对齐。

实验： - 不同 Transformer layers； - 不同 attention heads； - 不同
action denoising steps（若适用）； - Attention only、Motion only、A
combination。

交付： - 可复现可视化脚本； - 若干样本的热力图； - token-index 到
frame/height/width/view 的映射测试。

### Phase 2：离线局部 KV 替换与 Utility 标签

实现： - single/coarse KV 导出； - refined/multi-step KV 导出； - block
mask 构造； - 局部 K/V 替换； - 复用原 Action Loss 计算
(`\mathcal `{=tex}L\_{base}) 和 (`\mathcal `{=tex}L_i)； -
保存每个样本、每个 block 的 (R_i)。

控制成本： - 先用少量样本； - 只评估 Attention/Motion 候选的 Top-K
并集； - 加入少量随机 block； - 支持 batch/chunk 方式计算； - 记录每个
block 的评估次数和 wall-clock time。

交付： - KV replacement 单元测试； - utility label 数据文件； - 不同
block 的 Action Loss Improvement 统计； - C 是否可行的兼容性报告。

### Phase 3：验证 A 指标是否能预测 C 的收益

计算： - Action Attention 与 (R_i) 的 Spearman correlation； - Latent
Difference 与 (R_i) 的 Spearman correlation； - A combined score 与
(R_i) 的 Spearman correlation； - Top-K positive-utility precision； -
不同任务/视角/区域的分组统计。

决策： - 如果 A 已能稳定预测高收益区域，先用 A heuristic 做简单版本； -
如果 A 表现不足，再训练 Utility Predictor； - 如果 Teacher/Student KV
不兼容，先解决表征兼容问题，不进入 Router 训练。

### Phase 4：训练 Utility Predictor

实现： - block feature extraction； - regression dataset； - MLP； -
train/validation/test； - rank correlation 和 Top-K 指标； - checkpoint
保存和加载。

交付： - Router config； - 训练日志； - validation/test 指标； -
预测分数与真实 (R_i) 的可视化。

### Phase 5：稀疏局部多步 refinement

在 Utility Predictor 通过离线验证后再实现。

实现： - active/inactive token 路由； - active query 对 cached inactive
K/V 的 attention； - active K/V 的多步更新； - 原始 VPP2
推理路径保持可用； - 真实 FLOPs、延迟、显存测量。

交付： - selective inference config； - 与 dense/full refinement
的一致性检查； - 延迟和计算量报告。

### Phase 6：Benchmark 验证

在项目现有 benchmark（例如仓库已支持的 LIBERO/LIBERO-Pro/LIBERO-OOD
等）上测试，不要假设所有 benchmark 都已配置好。

至少比较： 1. Original VPP2 one-step； 2. Uniform
multi-step（若可运行）； 3. Random selective refinement； 4. Action
Attention Top-K； 5. Latent Difference Top-K； 6. A heuristic； 7.
Learned Utility Top-K； 8. Full refinement（质量上限）。

指标： - Task Success Rate； - Action Prediction Loss； - Action
error（若项目有该指标）； - Video/latent consistency（辅助指标）； -
Video DiT FLOPs 或 active token update count； - end-to-end latency； -
peak GPU memory。

必须在相同硬件、相同 batch size、相同采样设置下报告延迟。分开报告 Video
DiT 时间、Action DiT 时间和端到端时间。不要仅根据 token 数量推断实际
speedup。

------------------------------------------------------------------------

## 7. 必须完成的消融实验

### 7.1 Importance Signal

  -----------------------------------------------------------------------
  方法                    输入信号                目的
  ----------------------- ----------------------- -----------------------
  Random                  无                      随机基线

  Attention only          (S\^{attn})             检验动作注意力

  Latent Difference only  \(D\)                   检验动态变化

  A heuristic             Attention + Difference  检验简单组合

  Utility Predictor       Hidden + Attention +    检验学习式收益预测
                          Difference              

  Oracle Utility          离线真实 (R_i)          估计选择上限
  -----------------------------------------------------------------------

### 7.2 Active Ratio

    Active Ratio 目的
  -------------- ----------------------
             10% 极低计算预算
             20% 低计算预算
             30% 中等计算预算
             50% 较高计算预算
            100% 全局 refinement 上限

### 7.3 Block Size / Halo

改变 block 的时空大小，验证： - 细粒度选择是否更准确； -
粗粒度选择是否更稳定； - halo 是否改善局部边界； - 实际 kernel/attention
实现是否因过细粒度而失去效率。

------------------------------------------------------------------------

## 8. 关键风险与防护措施

### 8.1 Action Attention 不等于因果重要性

Attention 是模型内部相关性信号，不是严格因果解释。必须通过 C 的局部替换
Action Loss Improvement 验证其有效性。

### 8.2 Latent Difference 不等于不确定性

它可能受相机运动、遮挡、VAE
编码和时间压缩影响。必须作为辅助特征/启发式，不应直接称为 uncertainty。

### 8.3 Action Loss 不等于真实任务成功率

Action Loss Improvement 是离线代理目标，可以低成本构造 Router
标签，但最终需要 benchmark rollout success rate 验证。

### 8.4 单区域收益可能存在交互

两个区域分别细化可能都没有收益，但一起细化可能有收益；也可能出现单独有效、联合无效。因此： -
第一版先测单 block； - 对高收益 block 组合做少量联合替换实验； -
报告单区域 utility 的非加性误差； - 不要假设多个 (R_i) 可以简单相加。

### 8.5 Student/Teacher KV 分布不一致

如果两种 checkpoint 的 KV 表征不同，局部混合可能产生不自然的 hybrid
cache。必须先做全量替换和单块替换对照，并检查 Action Loss 与 feature
statistics。

### 8.6 Dense 计算不能声称为加速

离线用 dense Teacher 构造标签可以接受；推理时如果仍然计算所有 tokens
的所有去噪步骤，就没有实现预期的计算节省。最终必须有 active-token sparse
execution 或其他真实减少 FLOPs 的机制，并测量实际延迟。

### 8.7 局部细化的时空边界

需要通过邻域扩张、halo tokens 或相邻 block
联合选择，避免空间边缘伪影和跨帧不一致。

------------------------------------------------------------------------

## 9. 建议的配置接口

请根据仓库现有配置系统适配，不要强行引入另一套配置框架。建议提供等价配置项：

``` yaml
action_aware_refinement:
  enabled: false

  importance:
    use_action_attention: true
    use_temporal_latent_difference: true
    use_teacher_student_error: false
    attention_layers: null       # null 表示先由审查/实验决定
    attention_aggregation: mean
    score_normalization: percentile

  utility:
    mode: heuristic              # heuristic | learned
    predictor_checkpoint: null
    target: action_loss_improvement
    regression_loss: smooth_l1

  selection:
    unit: spatiotemporal_block
    active_ratio: 0.20
    top_k: null
    block_time: 1
    block_height: null
    block_width: null
    halo: 0
    include_random_candidates: true

  refinement:
    coarse_steps: 1
    active_steps: 4
    inactive_mode: cache
    sparse_execution: false

  offline_labels:
    enabled: false
    max_candidates_per_sample: 10
    fixed_action_noise: true
    fixed_action_timestep: true
```

以上只是配置建议。Codex
应按仓库已有配置风格映射，并在审查报告中说明实际字段。

------------------------------------------------------------------------

## 10. 验收标准

### 最低可验收版本（MVP）

必须完成： - \[ \] 找到并记录 VPP2 的真实 Video/Action/MoT/KV 接口； -
\[ \] 原始 baseline 可以复现； - \[ \] 提取 Action-to-Video
Attention（若架构支持）； - \[ \] 计算 Temporal Latent Difference； - \[
\] 将 token 分数正确映射回时空位置； - \[ \] 生成可视化； - \[ \] 实现
block-level KV replacement； - \[ \] 完成空 mask、全 mask、单 block 和
shape 对齐测试； - \[ \] 使用原 Action Loss 计算局部替换收益 (R_i)； -
\[ \] 报告 A 指标与 (R_i) 的相关性。

### 完整方法验收

在 MVP 基础上完成： - \[ \] 训练 Utility Predictor； - \[ \] 验证 Top-K
Utility 选择优于 Random 和单一启发式； - \[ \] 实现 active-token
局部多步 refinement； - \[ \] 验证 inactive K/V 被正确缓存； - \[ \]
报告真实 FLOPs/延迟/显存； - \[ \] 在项目 benchmark 上评估 Success
Rate； - \[ \] 与 Original One-step、Uniform Multi-step 和 Full
Refinement 对比。

**如果 MVP 结果显示 Action Attention + Latent Difference
已经足以预测局部 Action Loss Improvement，可以先保留 heuristic
版本，不必为了复杂度而强行训练 Router。**

------------------------------------------------------------------------

## 11. 推荐的 Codex 执行顺序

请按以下顺序执行，并在每一步结束时给出修改文件、运行命令、测试结果和未解决问题：

1.  **Audit**：只读检查仓库，输出
    `docs/asr_repo_audit.md`，不要修改核心模型。
2.  **Baseline**：跑通原始 VPP2 小样本推理和 Action Loss。
3.  **Instrumentation**：增加 Attention/Latent Difference
    提取和可视化，保持默认推理不变。
4.  **KV Compatibility**：确认 coarse/refined KV
    的来源、形状、语义和兼容性。
5.  **Counterfactual Evaluation**：实现 block-level KV replacement 和
    (R_i) 计算。
6.  **Correlation Study**：评估 Attention、Latent Difference 与 (R_i)
    的相关性。
7.  **Utility Predictor**：只有在简单启发式不足时才训练。
8.  **Sparse Refinement**：实现真正的 active-token 多步计算和 inactive
    KV reuse。
9.  **Benchmark**：完成 success/latency/FLOPs/ablation 报告。

每一步都应优先复用现有代码，尽量新增独立模块和配置开关。不要在没有测试的情况下重构原始
VPP2 主干。

------------------------------------------------------------------------

## 12. 本项目的核心结论与优先级

建议的优先级：

1.  **先做 A 的 Attention 和 Latent Difference 可视化。**
    成本最低，能够快速理解模型关注哪些区域。
2.  **尽早验证 C 的 KV 兼容性和局部替换实验。**
    这是判断"额外去噪是否真的有动作价值"的关键。
3.  **用 C 生成的 Action Loss Improvement 作为 Utility 监督目标。**
    不需要真实环境 reward，也不需要在线 rollout。
4.  **B 暂时作为可选项。** Student-Teacher
    差异可补充预测误差信息，但不应成为第一阶段的主要工程负担。
5.  **最后实现真正的稀疏局部去噪。** 只有在离线收益和 Router
    预测都成立后，才投入优化 KV Cache 和 sparse attention 的工程成本。

最终方法可以概括为：

> **Global One-step Prediction + Action-aware Utility Estimation + Local
> Multi-step Refinement.**

最重要的研究假设是：

> **在固定或相近的计算预算下，把额外去噪计算分配给能够降低 Action
> Prediction Loss
> 的时空区域，能够比均匀多步去噪获得更好的动作预测质量---计算量折中，并最终改善机器人操作成功率。**

这个假设需要通过上述离线反事实实验和最终 benchmark rollout 共同验证。
