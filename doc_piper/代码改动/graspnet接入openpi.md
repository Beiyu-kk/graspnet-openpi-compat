我觉得你这个方向 **比接到 state 里更有潜力**，尤其是你不只是 top-1 grasp，而是想把 GraspNet 的候选抓取集合当成一种新的“感知模态”。

我的判断是：

**小数据 / 快速验证：state concat 更稳。**  
**想要更好效果 / 更符合 OpenPI 架构：grasp encoder token 接入 action expert 更好。**

如果你明确不想接 state，我会推荐这个方案：

```text
GraspNet top-K grasp candidates
    ↓
Grasp Pose Encoder
    ↓
grasp tokens
    ↓
append 到 action expert suffix tokens 里
    ↓
action tokens attend grasp tokens
```

也就是不要把 grasp 当作 robot proprioception，而是当作 **action expert 的几何条件 token**。

**为什么我觉得这个效果更好**

GraspNet 输出的是“动作先验”而不是普通状态。它不是机器人自身状态，而是：

```text
哪里可以抓
从哪个方向抓
夹爪开多大
置信度如何
```

这些信息和 action generation 的关系非常直接。把它塞进 state，模型会把它和关节角、夹爪位置混在同一个低维向量里，能用，但语义有点糊。

如果做成 encoder token，模型可以学到：

```text
当前图像 + 语言目标 + grasp candidate → 应该靠近哪个抓取姿态
```

尤其是 top-K 候选时，token 形式明显更自然。state concat 很难优雅表达“多个候选”。

**我推荐的具体接法**

不要接到 image/text prefix 那边，优先接到 **action expert suffix**：

当前 pi0 结构大致是：

```text
prefix: image tokens + language tokens
suffix: state token + noisy action tokens
```

我建议变成：

```text
prefix: image tokens + language tokens
suffix: grasp tokens + state token + noisy action tokens
```

或者：

```text
suffix: state token + grasp tokens + noisy action tokens
```

这样 action tokens 可以直接 attend 到 grasp tokens。

grasp encoder 可以先很简单：

```text
top-K grasp candidates: [K, D]
    ↓
MLP / small Transformer / Set Encoder
    ↓
grasp tokens: [K or M, action_expert_width]
```

第一版我会用 **MLP + candidate positional/rank embedding**，不用上复杂 Transformer：

```text
candidate feature =
[
  valid,
  score,
  width,
  center_xyz_ee,
  rotation_6d_ee,
  approach_dir_ee
]
```

K 可以先取 8 或 16。候选不足就 padding，并加 mask。

**和 image/text 一样接 prefix 好不好？**

可以，但我不首推。

如果接到 prefix：

```text
prefix: image tokens + language tokens + grasp tokens
suffix: action tokens
```

优点是推理时 prefix 可以缓存，比较省。缺点是 grasp tokens 会走 PaliGemma/prefix stream，更像“感知语义信息”；但 grasp pose 本质上更接近 action conditioning。我觉得它应该更靠近 action expert。

所以我的排序是：

1. **grasp encoder → action expert suffix tokens**：我最推荐，效果潜力最好。
2. **grasp encoder → prefix tokens**：工程更温和，推理缓存更自然，但几何动作条件弱一点。
3. **grasp feature concat 到 state**：最简单、最稳的 baseline，但不是你想要的模态级接入。
4. **每层 cross-attention adapter 接 action expert**：理论最强，但改动太大，第一版不建议。

**一个关键提醒**

如果你用的是 `pi05`，它对 state 的处理和 `pi0` 不完全一样，`pi05` 更依赖 tokenized/discrete state input。这个情况下，**grasp tokens 接 suffix/action expert 反而更有吸引力**，因为它不需要把 grasp pose 硬塞进语言/state tokenization 里。

**我的建议实验路线**

第一阶段做两个实验：

```text
A: state concat baseline
B: grasp encoder → action expert suffix tokens
```

即使你最终不想用 state concat，也建议保留它当 ablation。否则你不知道 encoder 变好到底是不是因为结构好，还是只是多给了 grasp 信息。

如果数据量不大，比如只有几十到几百条示教，A 可能赢。  
如果你有较多数据，或者 GraspNet top-K 稳定，B 大概率更好。

我会押注的最终方案是：

```text
Top-K GraspNet candidates
→ EEF-relative pose representation
→ small grasp token encoder
→ append before action tokens in action expert
→ fine-tune OpenPI
```

这个设计最符合你的想法，也最像真正给 OpenPI 加了一个新的 observation modality。