# 3. 多头注意力

## 学习目标

- 说明一个注意力头为什么不够用。
- 写出多头注意力的完整公式与四个投影矩阵的形状。
- 追踪带 batch 维时从 `(B, T, D)` 到 `(B, H, T, T)` 的每一步。
- 推导参数量与计算量，说明多头为什么不增加总计算量。
- 用 NumPy 实现带 batch 与因果掩码的多头注意力。

## 3.1 一个头的局限

单头自注意力只用一组 Q、K、V 计算一次相似度，softmax 之后做一次加权平均。它只能表达一种「怎样比较 token」的方式。

语言中的关系不止一种：

- 相邻 token 的搭配。
- 动词与宾语之间的依存。
- 代词与它指代的名词。
- 标点与句子边界。

一个 softmax 分布很难同时容纳这些关系。多头注意力的做法是把隐藏维度切成 `H` 份，每份维度 `d = D/H`，每个头独立做一次注意力，最后拼接。

每个头有自己的投影子矩阵，因此可以在不同的子空间里学习不同的比较方式。

## 3.2 形式定义

**定义 3.1** 设输入 `X` 的形状为 `(T, D)`，头数为 `H`，每个头的维度为 `d = D/H`。四个投影矩阵为：

```
W_q, W_k, W_v, W_o ∈ R^(D×D)
```

先做投影：

```
Q = X W_q
K = X W_k
V = X W_v
```

把每个矩阵的最后一维切成 `H` 份：

```
Q_i, K_i, V_i ∈ R^(T×d)      i = 1, ..., H
```

每个头独立计算：

```
scores_i = Q_i K_i^T / √d
A_i = softmax(mask(scores_i))
O_i = A_i V_i
```

拼接所有头，再乘输出投影：

```
O = [O_1, O_2, ..., O_H] W_o
```

`[O_1, ..., O_H]` 表示沿最后一维拼接，形状从 `H` 个 `(T, d)` 变回 `(T, D)`。

**例 3.1** `D = 4096`、`H = 32` 时，每个头的维度是多少？

解：`4096 / 32 = 128`。

**例 3.2** 如果 `D = 4096`、`H = 64`，每个头多少维？会出现什么问题？

解：`4096 / 64 = 64`。每个头只有 64 维，单个头的表达能力下降。头数不是越多越好。

## 3.3 形状追踪

带 batch 维时，形状变化如下：

| 步骤 | 形状 |
|---|---|
| 输入 `X` | `(B, T, D)` |
| `Q`、`K`、`V` | `(B, T, D)` |
| reshape | `(B, T, H, d)` |
| transpose | `(B, H, T, d)` |
| 分数 `Q K^T` | `(B, H, T, T)` |
| softmax 后 `A` | `(B, H, T, T)` |
| `A V` | `(B, H, T, d)` |
| transpose + reshape | `(B, T, D)` |
| 乘 `W_o` | `(B, T, D)` |

**例 3.3** `B = 2`、`T = 5`、`D = 16`、`H = 4`，追踪形状。

解：`d = 4`。

```
X                 (2, 5, 16)
reshape           (2, 5, 4, 4)
transpose(0,2,1,3)(2, 4, 5, 4)
Q @ K^T           (2, 4, 5, 5)
A @ V             (2, 4, 5, 4)
transpose + reshape (2, 5, 16)
```

reshape 的语义需要说清楚：`(B, T, D)` 变成 `(B, T, H, d)` 时，最后一维 `D` 被切成 `H` 个连续的块，不是交错分配。

**例 3.4** 一个 token 的向量是 `[1, 2, 3, 4]`，`H = 2`，切分后两个头分别是什么？

解：`d = 2`，reshape 成 `(2, 2)`：

```
头 0：[1, 2]
头 1：[3, 4]
```

如果错误地按 `(H, T, d)` 直接 reshape 一个 `(T, D)` 矩阵，头与 token 的位置会错位。正确顺序是先 `reshape(B, T, H, d)`，再 `transpose(0, 2, 1, 3)`。

## 3.4 参数量与计算量

**性质 3.1** 多头注意力的参数量约为 `4D^2`。

四个矩阵 `W_q`、`W_k`、`W_v`、`W_o`，每个 `D × D`。这不是 `H` 个独立的 `D × D` 矩阵，而是把一个大矩阵的输出维度切成 `H` 份。

**例 3.5** `D = 4096` 时，注意力参数量是多少？

解：

```
4 × 4096^2 = 67,108,864 ≈ 6.7 × 10^7
```

约 6700 万。前馈网络约 `8D^2`，是它的两倍。

计算量分四部分：

```
Q、K、V 投影：3 × 2 × B × T × D^2
分数 Q K^T：  2 × B × H × T^2 × d = 2 × B × T^2 × D
加权 A V：    2 × B × H × T^2 × d = 2 × B × T^2 × D
输出投影：    2 × B × T × D^2
```

**性质 3.2** 把头数从 1 增加到 `H`，投影与注意力的总计算量基本不变，因为 `H × d = D`。变化的是表示能力与并行方式，不是总浮点运算数。

**例 3.6** `B = 1`、`T = 1024`、`D = 4096` 时，分数计算量是多少？

解：

```
2 × 1 × 1024^2 × 4096 ≈ 8.59 × 10^9
```

约 8.6 GFLOP，只算分数矩阵，不含投影与 `A V`。

序列长度翻倍，这一项变为 4 倍。长序列推理的瓶颈通常在这里。

## 3.5 完整实现

```python
import numpy as np

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def multi_head_attention(X, Wq, Wk, Wv, Wo, H):
    B, T, D = X.shape
    d = D // H

    def split(t):
        # (B, T, D) -> (B, T, H, d) -> (B, H, T, d)
        return t.reshape(B, T, H, d).transpose(0, 2, 1, 3)

    Q, K, V = split(X @ Wq), split(X @ Wk), split(X @ Wv)

    scores = Q @ K.transpose(0, 1, 3, 2) / np.sqrt(d)   # (B, H, T, T)
    mask = np.tril(np.ones((T, T), dtype=bool))
    scores = np.where(mask, scores, -np.inf)

    out = softmax(scores) @ V                            # (B, H, T, d)
    out = out.transpose(0, 2, 1, 3).reshape(B, T, D)     # (B, T, D)
    return out @ Wo
```

逐行说明：

1. `split` 先切分最后一维，再把头维移到 batch 维后面。
2. `K.transpose(0, 1, 3, 2)` 把 `(B, H, T, d)` 变成 `(B, H, d, T)`，使内维对齐。
3. 每个头独立算分数与 softmax。
4. `out.transpose(0, 2, 1, 3)` 把头维移回序列维后面，再合并。
5. 最后乘 `W_o` 混合各头的信息。

**例 3.7** 上面的实现中，`scores` 与 `mask` 的形状分别是什么？为什么能直接比较？

解：`scores` 是 `(B, H, T, T)`，`mask` 是 `(T, T)`。NumPy 广播把 `mask` 扩展到最后两维，所有 batch 与所有头共用同一张因果掩码。

## 3.6 头在学习什么

不同头可能关注不同现象：前一个 token、句法依存、标点、重复模式。这种分工是训练后涌现的，不是人为指定。

需要注意两点：

1. 头的分工并不严格，很多头功能重叠。剪掉一部分头，模型往往还能工作。
2. 头数增加时每个头维度变小，单头容量下降。头数、维度、层数需要一起权衡。

**例 3.8** 把 32 个头剪成 24 个，参数量会怎么变？

解：如果保持 `D` 不变，投影矩阵仍是 `D × D`，参数量不变。被剪掉的头对应的输出通道不再使用，但矩阵形状通常不改；真正省参数需要重新定义投影维度。

## 3.7 常见错误

- reshape 与 transpose 的顺序写反，导致头之间数据错位。
- 忘记除以 `√d`，用的是 `√D`。
- 拼接后忘记乘 `W_o`。
- 头数不能整除 `D`。
- 把 `(B, T, H, d)` 直接 reshape 成 `(B, H, T, d)`，没有做 transpose。
- 把因果掩码只应用到第一个头。
- GQA 中 KV 头数少于 Q 头数，不能直接按同一方式切分。

## 练习

<Quiz question="D = 4096、头数 32 时，每个头的维度是多少？" :keywords="['128']">

`4096 / 32 = 128`。

</Quiz>

<Quiz question="多头注意力的参数量约为多少？" :any-keywords="['4d^2', '4d²']">

约 `4D^2`。

</Quiz>

<Quiz question="Q 的形状从 (T, D) 变成 (H, T, d) 经过哪两步？">

先 `reshape(T, H, d)`，再 `transpose(1, 0, 2)`。带 batch 时是 `reshape(B, T, H, d)` 再 `transpose(0, 2, 1, 3)`。

</Quiz>

<Quiz question="带 batch 时，多头注意力的分数矩阵形状是什么？">

`(B, H, T, T)`：每个 batch、每个头都有一张 `(T, T)` 的分数矩阵。

</Quiz>

<Quiz question="为什么多头注意力的缩放用 √d 而不是 √D？">

每个头独立做 softmax，分数的方差由该头的维度 `d` 决定，所以除以 `√d`。

</Quiz>

<Choice
  question="多头注意力中，不同头的作用是？"
  :options="['增加参数量', '学习不同的关注模式', '减少计算量', '替代位置编码']"
  :answer="1"
  explain="头之间可以分工，关注不同类型的关系。"
/>

<Choice
  question="拼接各头之后还需要做什么？"
  :options="['再 softmax', '乘 W_o', '再除以 √D', '加位置编码']"
  :answer="1"
  explain="输出投影 W_o 混合各头的信息。"
/>

<Choice
  question="把 (B, T, D) 变成 (B, H, T, d)，正确的顺序是？"
  :options="['直接 reshape(B, H, T, d)', 'reshape(B, T, H, d) 后 transpose(0,2,1,3)', 'transpose(0,2,1,3) 后 reshape', '只做 transpose']"
  :answer="1"
  explain="先切分最后一维，再移动头维，否则 token 与头会错位。"
/>

<Choice
  question="头数从 1 增加到 H，总计算量大致怎样变化？"
  :options="['变为 H 倍', '基本不变', '变为 1/H', '变为 H^2 倍']"
  :answer="1"
  explain="每个头维度变为 D/H，H 个头合起来仍是 D 维的计算量。"
/>

<CodeRunner
  title="追踪多头注意力的形状"
  :height="220"
  expected="(2, 4, 5, 4)&#10;(2, 4, 5, 5)"
  hint="先 reshape(B,T,H,d)，再 transpose(0,2,1,3)"
  code="import numpy as np&#10;B, T, D, H = 2, 5, 16, 4&#10;d = D // H&#10;x = np.random.randn(B, T, D)&#10;q = x.reshape(B, T, H, d).transpose(0, 2, 1, 3)&#10;print(q.shape)&#10;print((q @ q.transpose(0, 1, 3, 2)).shape)"
/>

## 下一节

→ [4. 位置编码与 RoPE](/transformer/rope)
