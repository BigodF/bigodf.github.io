---
title: Adam 和 AdamW 的区别
date: 2026-05-07T14:17:10+0800
lastmod: 2026-12-22T17:40:39+0800
author:
- Bigodf
tags:
- LLM
- 优化器
- Adam
- AdamW
description: Adam 中 L2 正则与 AdamW 解耦权重衰减的数学形式与区别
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

下面从原理、数学形式、问题背景和实际使用等方面，**详细**介绍 Adam 与 AdamW 的区别。

---

## 1. 背景：Adam 中的“权重衰减”实现方式

在经典 SGD 中，权重衰减（weight decay）等价于 L2 正则化：  
$$
\theta_{t+1} = (1 - \lambda \eta) \theta_t - \eta \nabla L(\theta_t)
$$
其中 $\lambda$ 是权重衰减系数，$\eta$ 是学习率。等价于在损失函数中加入 $\frac{\lambda}{2}\|\theta\|^2$。

但在 Adam 中，每个参数有**自适应学习率**：  
$$
\begin{align}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \\
\hat{m}_t &= \frac{m_t}{1-\beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1-\beta_2^t} \\
\theta_{t+1} &= \theta_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} \\
\end{align} \tag{1}
$$

为了让 Adam 也具有“权重衰减”效果，原始实现采用 **L2 正则化**：  
在每一步计算梯度 $g_t$ 时，先对损失函数加上 $\frac{\lambda}{2}\|\theta\|^2$，等效于向梯度直接添加 $\lambda \theta_t$：
$$
g_t = \nabla L_t(\theta_t) + \lambda \theta_t
$$
然后这个 $g_t$ 送入 Adam 的一阶矩和二阶矩。

---

## 2. Adam 中 L2 正则化的问题

Adam 的参数更新公式中，**有效权重衰减值**依赖于该参数的自适应学习率。  
对于梯度变化较小的参数，$\sqrt{\hat{v}_t}$ 很小 → 有效学习率大 → L2 正则化项被 **放大**；  
对于梯度变化较大的参数，$\sqrt{\hat{v}_t}$ 很大 → 有效学习率小 → L2 正则化项被 **缩小**。

这与**真正的权重衰减**（与梯度大小无关、直接按比例衰减权重）完全不匹配。  
导致的结果是：
- 正则化强度与参数的历史梯度幅度挂钩，容易出现调节复杂、泛化性能不稳定的情况。
- 在很多大模型（Transformer）训练中，Adam+L2 的表现不如 SGD 的权重衰减。

---

## 3. AdamW 的核心思想：解耦权重衰减

2017 年，Loshchilov & Hutter 提出 **AdamW**。核心修改：**将权重衰减从自适应学习率机制中分离出来**。

更新步骤为：

1. 正常计算梯度 $g_t = \nabla L_t(\theta_t)$ （不加 L2 正则项）。
2. 用该梯度更新 Adam 的一阶二阶动量：
$$
\begin{align}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2
\end{align} \tag{2}
$$
3. 计算自适应更新方向：
   $$
   \Delta \theta_t^{\text{Adam}} = - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
   $$
4. **先进行权重衰减，再加上自适应更新**：
   $$
   \theta_{t+1} = (1 - \lambda \eta) \theta_t + \Delta \theta_t^{\text{Adam}}
   $$

其中 $\lambda$ 是权重衰减系数，$\eta$ 是全局学习率。

---

## 4. 数学对比

| 方法        | 更新公式                                                                                                                                      |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Adam + L2 | $\theta_{t+1} = \theta_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$<br> 其中 $m_t, v_t$ 基于 $g_t = \nabla L_t + \lambda \theta_t$ |
| AdamW     | $\theta_{t+1} = (1 - \lambda\eta)\theta_t - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}$<br> 其中 $m_t, v_t$ 基于 $g_t = \nabla L_t$     |

**直观理解**：  
AdamW 中的权重衰减不经过任何自适应缩放，每个参数无论梯度历史如何，都独立地乘以 $(1-\lambda\eta)$。  
Adam 中的 L2 正则化经过了 $\frac{1}{\sqrt{\hat{v}_t}+\epsilon}$ 的调制，导致不同参数的衰减率不同。

---

## 5. 效果与实验结论

论文及大量后续工作证明：

- **泛化性能**：AdamW 在图像分类（ResNet）、语言模型（BERT、GPT）、ViT 等任务上 **显著优于** Adam+L2。
- **训练稳定性**：AdamW 对超参数（如 $\lambda, \eta$）更鲁棒，学习率预热后更好收敛。
- **与学习率解耦**：调参时可以独立调整学习率和权重衰减，而 Adam 中二者耦合。

**示例**（BERT 训练经验）：  
使用 AdamW 时，权重衰减常设为 0.01，学习率 1e-4~2e-4；如果使用 Adam+L2，相同设置下效果下降。

---

## 6. 代码实现差异（PyTorch）

PyTorch 中：

- `torch.optim.Adam` 的 `weight_decay` 参数实际上实现的是 **L2 正则化**（加到梯度上），**不是真正解耦的权重衰减**。  
  （注意：早期版本如此，后来为了兼容性保留行为；但官方推荐如果需要 AdamW 直接用 `AdamW` 类）

- `torch.optim.AdamW` 实现了正确的解耦权重衰减。

```python
# Adam with L2 (weight_decay 参数用的是旧式实现)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=0.01)

# AdamW (解耦权重衰减)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
```

注意：如果使用 TensorFlow 的 `Adam` + `decoupled_weight_decay` 参数，或者 Keras 的 `AdamW`，也类似。

---

## 7. 总结

| 特性 | Adam | AdamW |
|------|------|-------|
| 衰减方式 | L2 正则化 (伪权重衰减) | 真正的权重衰减 |
| 衰减与自适应学习率关系 | 耦合（衰减值受历史梯度影响） | 解耦（直接按比例衰减，与梯度无关） |
| 实现复杂度 | 简单，无额外操作 | 多一次权重衰减项 |
| 泛化性能 | 较差（尤其大模型、Transformer） | 更好（成为主流） |
| 推荐使用场景 | 小规模、传统网络 | 现代深度学习（尤其是大规模模型） |

**一句话结论**：AdamW 通过将权重衰减从自适应梯度中解耦，修正了 Adam 中 L2 正则化的缺陷，成为现代深度学习训练的实际标准。