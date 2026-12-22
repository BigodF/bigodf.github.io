---
title: Qwen3.6-35B-A3B 训练实战
date: 2026-12-17T21:02:55+0800
lastmod: 2026-12-22T22:27:24+0800
author:
- Bigodf
tags:
- LLM
- MoE
- Megatron
- Qwen
- 训练
- 实战
description: Qwen3.6-35B-A3B MoE 模型 16 卡全参 SFT 实战
summary: ''
weight: null
slug: ''
draft: false
comments: true
showToc: true
TocOpen: true
autonumbering: true
hidemeta: false
disableShare: true
searchHidden: false
showbreadcrumbs: true
mermaid: true
cover:
  image: ''
  caption: ''
  alt: ''
  relative: false
---

Qwen3.6-35B-A3B 是个 MoE 模型，全参 SFT 比同级 dense 麻烦不少。这次从 8 卡单机一路踩到 16 卡两节点。把过程记下来。

模型配置：

```text
model_type              qwen3_5_moe
hidden_size             2048
num_hidden_layers       40
attention_heads         16
num_key_value_heads     2
head_dim                256
layer_types             30 层 linear_attention + 10 层 full_attention
num_experts             256
num_experts_per_tok     8
moe_intermediate_size   512
shared_expert           512
vocab_size              248320
# 还有 vision_config 和 1 层 MTP
```

## 坑 1：TP=8/EP=1 放不下

最开始按 dense 的思路配了单机 8 卡：

```text
TP=8, PP=1, EP=1, ETP=1
```

启动后在 `wrap_model` 建 DDP 梯度 buffer 时 OOM：

```text
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 62.12 GiB.
```

日志里的模型参数量是：

```text
MultimodalGPTModel: 33794.1383M Params
```

也就是每卡背了约 33.8B 参数。

原因很简单：**TP 只切 attention 和 dense，不切 expert**。ETP 默认又是 1，所以 256 个专家在每张卡上都是完整一份。33.8B 参数光 bf16 权重就约 67.6 GB，再加 fp32 梯度约 135 GB，80GB 卡肯定放不下。

优化器 CPU offload 也救不了这个，offload 只挪 optimizer state，fp32 梯度 buffer 还在 GPU。

结论：MoE 必须切 expert，EP/ETP 不能省。

## 坑 2：TP=1/EP=8，CE loss 又炸了

把专家切开启探索：

```text
TP=1, PP=1, EP=8, ETP=1
```

这次 DDP 能过了，模型参数量降到：

```text
model_parameter_info: 7061.4568M Params
```

每卡约 7B，固定权重 + fp32 梯度大约 42 GiB，看起来能跑。

但第一个前向在 loss 处 OOM：

```text
File "megatron/core/fusions/fused_cross_entropy.py", line 104, in forward
    calculate_predicted_logits(...)
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 19.84 GiB.
```

日志显示这一步每张卡的序列长度在 21447～29010 之间，词表是 248320。

TP=1 时词表完全不切，每卡 logits 是 `[seq, 248320]`：

- bf16 logits：约 29010 × 248320 × 2 ≈ 14.4 GB。
- CE 里的 fp32 临时张量：约 26.8 GiB。

单这一块就 40+ GiB，加上固定的 42 GiB，必爆。

还试了 `cross_entropy_fusion_impl=te`，期望省掉 fp32 拷贝。结果 TE 的 `parallel_cross_entropy` 里同样会分配 fp32 的 grad_input：

```python
grad_input = torch.empty_like(_input, dtype=torch.float32)
```

一样是 26.84 GiB。而且 Megatron 提示 TE cross entropy 有已知稳定性问题，后来还是回到默认 `native`。

另外这次配置里还带着 `mtp_num_layers=1`。MTP 也会有一份 logits。主 LM 和 MTP 两份 logits 会一起保留到反向，峰值更高。先把 MTP 关了。

## 坑 3：TP=2/EP=4

继续换并行：

```text
TP=2, PP=1, EP=4, CP=1, ETP=1
```

参数量变成：

```text
model_parameter_info: 9734.4271M Params
```

固定占用：

- bf16 权重：约 18.1 GiB。
- fp32 梯度：约 36.3 GiB。
- 固定合计：约 54.4 GiB。

TP=2 把词表切成两半，CE 的 fp32 临时张量变成：

- seq=21474：9.93 GiB。
- seq=29010：13.42 GiB。

但这时 GPU 已经用了 73～79 GiB，还是 OOM。

从日志反推，每 token 还要占大约 1.3 MiB，包括激活、MoE dispatch buffer 等。21k 的样本就已经很紧，29k 必爆，更别说 `max_length=51200`。

## 解法：16 卡 + CP + ETP

到这里瓶颈清楚了：

1. 专家权重需要切得更细 → 加 ETP。
2. 每卡 token 太多 → 加 CP。
3. 两件事同时要 → 8 卡不够，需要 16 卡。

最终并行：

```text
TP=2, PP=1, EP=4, ETP=2, CP=2, SP=true
```

配合：

```text
micro_batch_size=1, global_batch_size=32
max_length=51200
recompute full / uniform / num_layers=1
MTP 关闭
optimizer_cpu_offload=true, offload_fraction=1
```

几个关键点：

- **ETP=2**：专家切分从 EP4×ETP1=4 份变成 EP4×ETP2=8 份。按实测参数量推算，每卡参数从 9.73B 降到约 5.6B，固定占用从 54 GiB 降到约 31 GiB（估算，以实际 `model_parameter_info` 为准）。
- **CP=2**：每个 rank 只算半条序列。51200 的样本变成 25600 token/rank，logits 和激活都减半。
- **TP=2**：词表切成 124160，logits 再降一半。
- **SP=true**：TP 组内激活按序列切，减少激活显存。
- **MTP 关闭**：少一份 logits，先保证能跑。
- **offload fraction=1**：先最大化省 GPU 显存，稳定后再考虑性能。

算一下 51200 样本的估算账：

- 固定权重 + fp32 梯度：约 31 GiB。
- CE logits 峰值：`25600 × 124160 × (2+4) ≈ 17.8 GiB`。
- 激活/通信 buffer：按之前实测估算十几 GiB。
- 总计约 60～70 GiB，80GB 卡有余量。

29k 的样本更轻松，约 50 GiB 左右。

## 16 卡在节点上怎么放的

按 8 卡一个节点，rank0～7 在 node0，rank8～15 在 node1。

**Dense 部分**

`TP=2 × CP=2 × DP=4 = 16`：

- TP 对：`(0,1) (2,3) (4,5) (6,7)`，node1 同理。都在节点内。
- CP 对：`(0,2) (1,3) (4,6) (5,7)`，node1 同理。也都在节点内。
- 每个 dense 模型组 4 张卡：node0 有 `0-3`、`4-7` 两组，node1 有 `8-11`、`12-15` 两组。每个组处理一条不同样本，序列按 CP=2 切。
- 两个节点的 dense 权重相同，梯度跨节点同步；它们处理的是不同样本，不是同一条序列的前后两半。

**MoE 部分**

MoE 的并行组和 dense 分离（parallel folding）：

- 一个 node 的 8 张卡正好组成 `EP=4 × ETP=2 = 8` 份专家切分，没有额外副本。
- 两个节点各有一份完整专家权重副本，权重一致，专家梯度跨节点同步。
- 节点内的 EP all-to-all 通信留在 NVLink 域内。

**为什么一条样本不经过所有 16 卡，还是会 OOM**

因为显存是按单卡算的。

处理一条 51200 样本的 dense 组只有 4 张卡，但每张卡都要放：

- 自己的参数分片 + fp32 梯度；
- 自己负责的 25600 token 的 logits 和 fp32 CE 临时量；
- 自己那部分层的激活、通信 buffer。

其他 rank 显存再空，也借不过来。所以峰值看单卡。只要最长的样本落到某张卡上超了，整个任务就挂。

**为什么 8 卡不行**

8 卡没法同时做到“专家切 8 份”和“CP=2”：

- 保 EP4×ETP2，就只能 CP=1，51200 序列的 logits 变成约 35.5 GiB，加固定 34 GiB 和激活，必爆。
- 保 CP=2，EP 最多只能给 2，专家切分变回 EP2×ETP2=4 份，固定回到约 54 GiB，加 logits 18 GiB 和激活，也爆。

16 卡就是为了这两项同时成立。

## 其它踩过的配置

### MoE 相关参数

参考官方 Qwen3.5-35B-A3B 示例，把这几项加上：

```bash
--moe_permute_fusion true
--moe_shared_expert_overlap true
--moe_aux_loss_coeff 1e-6
```

含义：

- `moe_permute_fusion`：token 分发时的重排/还原融合成一个 kernel。
- `moe_shared_expert_overlap`：shared expert 计算和 dispatcher 通信重叠。
- `moe_aux_loss_coeff`：路由负载均衡辅助 loss 系数，官方示例给 `1e-6`。

`moe_grouped_gemm` 默认就是 true，不用改。

其他几个别乱动：

- `moe_router_dtype=fp32`：默认，256 experts 时数值稳定性需要，保持。
- `moe_token_dispatcher_type=alltoall`：默认，适合 MoE。
- `moe_expert_capacity_factor`：设了会丢 token，不设。
- `moe_enable_deepep`：需要 flex dispatcher 和 DeepEP 库，暂不碰。

注意 `config.json` 里的 `router_aux_loss_coef=0.001` 在当前 Megatron 路径没有映射到 `moe_aux_loss_coeff`。日志里实际是 0。要生效必须显式传参数。

## EP/ETP/DP 的关系

EP 不是额外占卡的维度，而是从 DP 里划出来的：

```text
world = TP × PP × CP × DP
DP = EP × EDP
EP ≤ DP
```

专家层和 dense 共用同一批卡，EP 不是独立维度；DP 里被 EP 用掉的部分放不同专家，剩下的 EDP 才是完整的专家副本。

本例 16 卡的样本维度并行：

- dense 侧：`DP = 16/(TP2×CP2) = 4`，4 条样本并行，每个 dense 组一步处理 8 个 micro-step（`global_batch=32`）。
- MoE 侧：`EDP = 16/(EP4×ETP2) = 2`，两份完整专家副本，每份服务 2 条样本；parallel folding 让 8 卡的 EP 组横跨 2 个 dense 组，所以 dense 看到 4、expert 看到 2。

两个备选的并行配置：

| 配置 | 卡数 | 每卡固定占用 | logits 峰值（mbs=1） | 代价 |
| --- | --- | --- | --- | --- |
| TP2 CP2 EP4 ETP2（当前） | 16 | ~31 GiB | 17.8 GiB | — |
| TP4 CP2 EP4 ETP2 | 16 | 约省 2 GiB（dense 切分更细） | 8.9 GiB | DP 从 4 降到 2；TP 通信翻倍；`num_key_value_heads=2` 不能整除 TP=4，KV 头在组内复制 |
| TP2 CP2 EP2 ETP4 | 8（单节点） | ~31 GiB（专家同为 8 份） | 17.8 GiB | 要求框架允许 `ETP > TP`；expert 中间维 `512/4=128` 很窄，效率低 |

结论：`TP4 CP2 EP4 ETP2` 显存更省但损失样本并行和 TP 效率；`TP2 CP2 EP2 ETP4` 单节点显存上可行但依赖框架支持且 expert GEMM 效率差。

## MoE 显存速查

经验公式：

$$
P_{rank} \approx \frac{P_{dense}}{TP \times PP} + \frac{P_{expert}}{EP \times ETP}
$$

$$
M_{fixed} \approx 6 \times P_{rank} \quad (\text{bf16 权重 + fp32 梯度})
$$

$$
M_{logits} \approx \frac{seq}{CP} \times \frac{vocab}{TP} \times 6
$$

6 是 bf16 logits（2）+ fp32 CE 临时量（4）。如果有 MTP，还要再留一份 bf16 logits。

判断并行是否生效，最快的办法是看启动日志里的：

```text
[INFO:swift] [rank0] model_parameter_info: MultimodalGPTModel: XXXXM Params
```

X 变小了说明切分生效了。数字不对，先查 ETP 是不是还是默认 1。

## Checklist

1. MoE 模型先看总参数，再看每卡参数量。expert 占比大就要用 EP/ETP。
2. 记住 `expert_shards = EP × ETP`，ETP 默认 1 是最常见的坑。
3. 词表大 + 长序列时，单独算 CE logits：`tokens × vocab/TP × 6 B`。
4. MTP 会多一份 logits，显存紧时先关掉。
5. `TP/CP/EP` 尽量留在节点内，跨节点只做 DP/EDP 梯度同步。
6. 离线环境关掉 `check_model`，少一堆重试日志。
7. 别直接套别的 MoE 模型的计算器结果。架构、vocab、expert 数、ETP 假设都可能不一样。
8. 算卡数先按 `TP×CP×DP = world`，再验 `EP ≤ DP`；EP 吃的是 DP 维，不是额外维度。

## 参考

1. [Qwen3.5/3.8 Best Practice](https://swift.readthedocs.io/)
2. [Megatron-SWIFT Command-line parameters](https://swift.readthedocs.io/)
3. [Megatron-Core documentation](https://docs.nvidia.com/megatron-core/)
4. [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)
