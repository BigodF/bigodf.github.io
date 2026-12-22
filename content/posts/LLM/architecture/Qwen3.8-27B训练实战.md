---
title: Qwen3.8-27B 训练实战
date: 2026-12-17T21:02:55+0800
lastmod: 2026-12-22T21:50:12+0800
author:
- Bigodf
tags:
- LLM
- Qwen
- Megatron
- SFT
- A800
- 实战
description: 8 卡 A800 训 Qwen3.8-27B Megatron 全参 SFT 实战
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

上周把 Qwen3.8-27B 的全参 SFT 放到单机 8 卡 A800（80GB），`max_length=34816`，把这次训练遇到的问题记下来。

环境：`megatron-core 0.16.0`、`mcore-bridge 1.6.x`、`transformer_engine 2.20.2`，ms-swift 的 megatron 后端，bf16 训练。

## 模型结构

Qwen3.8-27B 的 config 里有几个数字直接决定并行策略：

```text
num_hidden_layers      64
hidden_size            5120
num_attention_heads    24
num_query_groups       4        # GQA
head_dim               256
ffn_hidden_size        17408
vocab_size             248320
linear_attention_freq  [1,1,1,0, ...]   # 48 层 GatedDeltaNet + 16 层 full attention
```

三个结论：

1. `num_query_groups=4`，原生最大 TP=4。想 TP=8 需要 `megatron-core >= 0.16` 解除限制，代价是复制 KV head，只有 16 层 full attention 用到，影响很小。
2. 64 层里有 48 层是线性注意力，只有 16 层做 $O(seq^2)$。所以 CP 对这个模型意义不大——大部分层没有二次复杂度。
3. GDN 的 CP 支持需要 `megatron-core` main 分支，0.16 正式版不支持。单机基本也不用考虑 CP。

模型约 27B 参数。按 18 B/参数算，总账 486 GB。8 卡平摊，每卡固定 60.75 GB。

下面解释 18 是怎么来的。

## 显存估计

一开始按“bf16 权重 2B + bf16 梯度 2B + fp32 master/m/v 12B = 16 B/参数”算，27B/TP8 得到 54 GB。

实际跑起来对不上。翻 args dump 才发现：

```text
bf16=True
main_grads_dtype=torch.float32
accumulate_allreduce_grads_in_fp32=True
use_precision_aware_optimizer=False
```

梯度是 fp32 的，不是 bf16。

### 为什么梯度是 fp32

一步要累加 `global_batch_size / (micro × DP)` 个 micro-batch。这里是 32 个。

bf16 只有 8 位尾数，相对精度约 $2^{-8} \approx 0.4\%$。连续加 32 次，后面的小梯度会被舍入掉，等效于后面的样本没参与训练。

所以 Megatron 默认 `accumulate_allreduce_grads_in_fp32=True`：wgrad 用 bf16 算，但累加进 fp32 buffer。DP=1 时虽然没有跨卡归约，micro-batch 累加这一步还在。

### 为什么还要 fp32 master 权重

Adam 更新量相对权重很小：

$$
lr = 2\times 10^{-5} \Rightarrow \Delta w / w \approx 10^{-5}
$$

bf16 的 ULP 约 $2^{-8} \approx 4\times 10^{-3}$，比更新量大两个数量级。直接 `w += Δw` 时，如果 $\Delta w$ 小于能表示的最小间隔，结果就是 `w` 不变。

训练看着在跑，loss 也动，但权重可能根本没更新。这就是 swamping。

所以标准做法是：bf16 一份给前反向计算，fp32 一份 master 给优化器更新，更新完再 cast 回 bf16。

### 为什么 m/v 也是 fp32

- $v$ 是梯度平方的滑动平均，平方会放大动态范围，bf16 容易失真。
- `eps=1e-8` 在 bf16 里表示不出来，分母的 $\epsilon$ 会消失。
- $m/\sqrt{v}$ 对两者的相对误差很敏感。

### 18 B 的组成

| 张量 | dtype | 字节/参数 | 27B / TP=8 每卡 |
|---|---|---|---|
| 权重 | bf16 | 2 | 6.75 GB |
| 梯度 `main_grad` | fp32 | 4 | 13.5 GB |
| master 权重 | fp32 | 4 | 13.5 GB |
| Adam 一阶矩 $m$ | fp32 | 4 | 13.5 GB |
| Adam 二阶矩 $v$ | fp32 | 4 | 13.5 GB |
| 合计 | | **18** | **60.75 GB** |

优化器那三项（master + m + v）12 B/参数，是能被 distributed optimizer 按 DP 切的部分。

### 激活怎么估

开全量重算后，只保存每个重算分块的入口：

$$
A_{layer} = micro \times seq \times hidden \times dtype\_bytes
$$

$$
A_{stored} = \frac{A_{layer} \times layers}{recompute\_num\_layers \times TP_{sp} \times CP}
$$

这里 `seq=34816, hidden=5120, bf16, recompute_num_layers=2`：

- 单层入口：$34816 \times 5120 \times 2 \approx 356$ MB。
- 64 层 / 每 2 层一组 = 保存 32 份。
- 不开 SP：$356 \times 32 \approx 11.4$ GB/卡。
- 开 SP（TP=8）：约 $1.43$ GB/卡。

差了 10 GB。重算时还有一层的前向临时量，MLP 中间激活等，量级 1～2 GB，也要算进去。

顺便说，`recompute_num_layers` 是“每个重算分块包含几层”。它是公式的分母，越大越省、越慢：

| num_layers | 保存份数 | 相对激活 |
|---|---|---|
| 1 | 64 | 1× |
| 2 | 32 | 0.5× |
| 4 | 16 | 0.25× |
| 8 | 8 | 0.125× |

要求每 stage 层数能被 `recompute_num_layers` 整除。

### logits 也是大头

如果没开融合交叉熵，logits 是：

$$
micro \times seq \times vocab \times 4
$$

代入：$1 \times 34816 \times 248320 \times 4 \approx 34.6$ GB。

所以 `cross_entropy_loss_fusion` 必须开（swift默认开）。

### 完整一张账

27B / TP=8 / PP=1 / DP=1 / micro=1 / seq=34816 / SP=on / recompute=2：

| 项 | 大小 |
|---|---|
| 权重 | 6.75 GB |
| 梯度（fp32） | 13.5 GB |
| 优化器状态 | 40.5 GB |
| 激活（分块入口） | 1.43 GB |
| 重算临时 + 视觉塔 + 通信 buffer | 约 2～3 GB |
| CUDA context / 碎片 | 约 1 GB |
| 合计 | **约 65～67 GB** |

80GB 卡只剩十几 GB 余量。能跑，但没有余量给长样本、多图样本和碎片，所以最后开了 offload。

如果换成 2 机 16 卡（TP=8, DP=2），优化器状态按 DP 切成 20.25 GB，每卡固定占用变成 40.5 GB，加上激活约 45 GB，offload 可以直接关掉。

### 速算表

| 卡数 | TP | PP | DP | 每卡固定占用 | 备注 |
|---|---|---|---|---|---|
| 8 | 8 | 1 | 1 | 60.75 GB | 单机唯一可行，要 offload |
| 8 | 4 | 2 | 1 | 60.75 GB | 一样，还多气泡 |
| 8 | 4 | 1 | 2 | 81 GB | 超了 |
| 16 | 8 | 1 | 2 | 40.5 GB | 舒服 |
| 16 | 4 | 1 | 4 | 60.75 GB | 可选，MFU 略好 |
| 32 | 8 | 1 | 4 | 30.4 GB | 很宽裕 |

## 优化手段

按实际使用的顺序说。

### 1. SP：先开

```bash
--sequence_parallel true
```

TP>1 时必开。前面算过，10 GB 的差别，代价接近零。`TP=1` 时它会被自动忽略。

### 2. 重算

```bash
--recompute_granularity full
--recompute_method uniform
--recompute_num_layers 2
```

用算力换显存。一开始用 2，开了 offload 之后显存富余，降到 1 换速度。

### 3. distributed optimizer

`megatron-core` 默认 `--use_distributed_optimizer true`，不用手动开。它把优化器状态按 DP 切（ZeRO-1）。

DP=1 时等于没切，这也是单机 8 卡优化器状态高达 40.5 GB 的原因。所以卡多的时候，优先加 DP，比加 TP 划算。

### 4. CPU offload

```bash
--use_precision_aware_optimizer true
--optimizer_cpu_offload true
--optimizer_offload_fraction 0.7
```

原理很直接：把优化器状态（fp32 master + m + v）按 fraction 放到 CPU pinned memory。每个 optimizer step：

1. 梯度分片经 PCIe 下到 CPU；
2. 用 CPU 侧状态做更新；
3. 更新后的参数传回 GPU，替换 bf16 权重。

配置里每卡卸载 $40.5 \times 0.7 \approx 28.4$ GB，GPU 固定占用从 60.75 降到 32.4 GB。

开销也很好算：每步搬运约 $2 \times 28.4 \approx 57$ GB。A800 的 PCIe Gen4 x16 有效带宽大概 20～25 GB/s，一步多花约 2.5 秒。

关键在于这个开销按 optimizer step 摊，不按 micro-batch 摊：

| 每步 micro-batch 数 | 每步计算耗时 | 搬运占比 |
|---|---|---|
| 32 | 70～90 s | 约 3% |
| 8 | 约 20 s | 约 12% |
| 1 | 约 3 s | 约 45% |

这里是 32，所以 3%，可以接受。如果 gbs 调到 4，offload 就变成负优化，别用。

两个前提：

- 主机内存要够。$0.7 \times 40.5 \times 8 \approx 227$ GB 常驻，还要 pinned，节点最好 512 GB 以上。
- 必须同时开 `use_precision_aware_optimizer`。这个坑后面讲。

### 5. 状态降精度

precision-aware optimizer 还能改状态精度：

```bash
--main_grads_dtype bf16
--main_params_dtype fp16
--exp_avg_dtype bf16
--exp_avg_sq_dtype bf16
```

每参数能从 18 B 降到 10 B。但 27B 全参、3 个 epoch，数值稳定性比省那 20 GB 重要，没有开。如果非要开，建议只降梯度或只降 moments，不要全降。

### 6. 序列侧

- `padding_free`：batch 内展平，不做 padding。
- `packing`：多条拼进定长序列，有效 token 率最高，和 `padding_free` 互斥。
- `group_by_length`：长度相近的放一起，省 padding，但 loss 会抖。
- 降 `max_length`：最直接，激活线性下降。
- 多模态限制图像/视频 token 数，视觉 token 经常是大头。

## 踩坑记录

### 坑 1：SP 忘了开

第一次跑，显存比算的高了将近 10 GB，一直以为泄漏。

最后发现 `sequence_parallel` 默认是 false。

**教训**：算显存时确认 SP 的实际值，别按“应该开了”算。

### 坑 2：offload 配了，precision-aware 没配

```json
"optimizer_cpu_offload": true,
"use_precision_aware_optimizer": false
```

启动直接断言失败。

offload 需要“状态张量归优化器所有、类型和位置可配置”，这套关系只在 precision-aware optimizer（TE 的 FusedAdam）里有，老路径没有。

### 坑 3：checkpoint 380 GB

默认会连优化器状态一起存。27B + TP=8 + DP=1 时，每卡优化器状态 40.5 GB，8 卡就是 324 GB，加权重接近 380 GB。存一次要几分钟，磁盘压力也大。

大模型全参训练一般加：

```bash
--no_save_optim true
--no_save_rng true
```

只存权重，一份约 54 GB。代价是 checkpoint 不能续训，真要续训得配 `--no_load_optim true`。

### 坑 4：手填梯度累积步数

Megatron 后端只认 `global_batch_size`，`num_microbatches` 是除出来的：

$$
num\_microbatches = \frac{gbs}{micro \times DP}
$$

配置里写的 `gradient_accumulation_steps` 根本没传下去，白写。

## 训练动态

这几个数最好开跑前算清楚。

```text
DP            = world / (TP × PP × CP)
microbatches  = gbs / (micro × DP)
每 epoch 步数 = len(train) // (micro × DP) × (micro × DP) / gbs
总步数        = 每 epoch 步数 × epochs
eval_iters    = len(val) // gbs
```

这里的配置：`DP=1`、`microbatches=32`、每 epoch 143 步、总 429 步。

## 为什么 TP 别太大

Transformer 里 95% 以上 FLOPs 是 GEMM：

| 位置 | 形状 |
|---|---|
| QKV 投影 | `[tokens, 5120] × [5120, 8192]` |
| attention out | `[tokens, 6144] × [6144, 5120]` |
| MLP gate/up | `[tokens, 5120] × [5120, 17408]` |
| MLP down | `[tokens, 17408] × [17408, 5120]` |
| lm_head | `[tokens, 5120] × [5120, 248320]` |

TP 切完之后，每张卡的 GEMM 变成 `[tokens, h/TP] × [h/TP, f/TP]`。TP=8 时 MLP 是 `[tokens, 640] × [640, 2176]`。

矩阵越小，tensor core tile 利用率越低，kernel launch 和 all-reduce 占比越高，MFU 就掉下来了。hidden=5120 这个量级，TP=4/8 还可以，TP=16 就不划算了。

一句话：能靠 DP 扩规模就别靠 TP。

粗估训练耗时：

$$
FLOPs \approx 6 \times P \times tokens
$$

$$
每步耗时 \approx \frac{FLOPs}{单卡峰值 \times MFU \times 卡数}
$$

## 最终配置

单机 8 卡：

```bash
--tensor_model_parallel_size 8
--pipeline_model_parallel_size 1
--sequence_parallel true
--micro_batch_size 1
--global_batch_size 32
--recompute_granularity full --recompute_method uniform --recompute_num_layers 1
--use_precision_aware_optimizer true
--optimizer_cpu_offload true --optimizer_offload_fraction 0.7
--no_save_optim true --no_save_rng true
--save_steps 100 --eval_steps 100 --save_total_limit 2
```

显存：$60.75 - 28.35 + 3.8 \approx 36$ GB，比较宽松。

两机 16 卡：

```bash
--tensor_model_parallel_size 8
--pipeline_model_parallel_size 1
--sequence_parallel true
--global_batch_size 32
```

固定占用 40.5 GB，offload 可以关，速度更好。TP 仍然是 8，正好一个节点，不会跨节点 all-reduce。

别做的几件事：

| 做法 | 原因 |
|---|---|
| 单机 TP=4/DP=2 | 固定占用 81 GB，必 OOM |
| 单机开 PP | TP×PP 相同时显存一样，白加气泡 |
| 上 CP | GDN 的 CP 要 main 分支，0.16 不支持 |
| offload 不配 precision-aware | 启动断言 |
| SP 保持 false | 白吃约 10 GB 激活 |
| gbs 很小还开 offload | 搬运摊不开，反而更慢 |

## 估算脚本

针对dense模型，可以使用一下函数估计显存：

```python
def footprint_gb(params, tp, pp=1, dp=1,
                 w_bytes=2, g_bytes=4, opt_bytes=12,
                 offload_fraction=0.0):
    """返回每卡各部分的 GB 占用"""
    shard = tp * pp
    w = w_bytes * params / shard / 1e9
    g = g_bytes * params / shard / 1e9
    opt = opt_bytes * params / (shard * dp) / 1e9
    opt_gpu = opt * (1 - offload_fraction)
    return {
        "weights": w,
        "grads": g,
        "optimizer_total": opt,
        "optimizer_on_gpu": opt_gpu,
        "fixed_total": w + g + opt_gpu,
    }


def activation_gb(micro, seq, hidden, layers, tp,
                  sp=True, recompute_layers=2, cp=1, dtype_bytes=2):
    per_layer = micro * seq * hidden * dtype_bytes
    if sp and tp > 1:
        per_layer /= tp
    return per_layer * layers / recompute_layers / cp / 1e9


print(footprint_gb(27e9, tp=8, dp=1, offload_fraction=0.7))
print(activation_gb(1, 34816, 5120, 64, tp=8, recompute_layers=2))
```

跑完拿 `nvidia-smi` 对一下，差得不多说明配置和你想的一致。差得多，通常是 SP、重算或 offload 没生效。

## 参考

1. [Megatron-SWIFT Quick-start](https://swift.readthedocs.io/)
2. [Megatron-SWIFT Command-line parameters](https://swift.readthedocs.io/)
3. [Megatron-Core documentation](https://docs.nvidia.com/megatron-core/)
4. [DeepSpeed ZeRO](https://www.deepspeed.ai/tutorials/zero/)
