# 2. 自注意力

## 学习目标

- 用加权平均解释注意力的计算过程。
- 写出自注意力的五步公式，追踪带 batch 维的每一步形状。
- 手算一次两 token 的完整注意力。
- 从方差推导除以 `√D` 的原因。
- 区分因果掩码与 padding 掩码，说明为什么用 `−∞`。
- 说明注意力的计算复杂度与显存开销。

## 2.1 直觉：加权平均

每个 token 的输出，是所有 token 的 `V` 的加权平均。权重由当前 token 的 `Q` 与其他 token 的 `K` 的相似度决定。

三套投影分工不同：

| 名称 | 含义 |
|---|---|
| Query | 当前 token 想找什么信息 |
| Key | 每个 token 能提供什么信息 |
| Value | 每个 token 实际携带的内容 |

如果只用 `X` 与自身做点积，每个 token 只能按固定方式比较。投影到不同的子空间后，模型可以学习「用什么标准比较」和「比较后取什么内容」。

**例 2.1** 当前 token 的 query 与两个 key 的分数是 `[2, 0]`，对应的 value 是 `[10, 20]`。softmax 权重与输出是多少？

解：`e^2 ≈ 7.389`，`e^0 = 1`，和 `8.389`。

```
权重 = [7.389/8.389, 1/8.389] ≈ [0.881, 0.119]
输出 = 0.881×10 + 0.119×20 ≈ 11.19
```

分数高的位置权重更大，输出更接近它的 value。

## 2.2 定义与形状

**定义 2.1** 设输入 `X` 的形状为 `(T, D)`，自注意力为：

```
Q = X W_q
K = X W_k
V = X W_v

scores = Q K^T / √D
scores = mask(scores)
A = softmax(scores)
out = A V
```

`W_q`、`W_k`、`W_v` 的形状都是 `(D, D)`。

本节先看单头，所以把模型维度与每个头的维度都记作 `D`。多头时每个头的维度是 `d = D/H`，缩放要用 `√d`，不是 `√D`。

形状追踪：

| 步骤 | 形状 |
|---|---|
| `X` | `(T, D)` |
| `Q`、`K`、`V` | `(T, D)` |
| `Q K^T` | `(T, T)` |
| `A` | `(T, T)` |
| `A V` | `(T, D)` |

带 batch 与头数时，分数矩阵是 `(B, H, T, T)`。

**例 2.2** `T = 128`、`D = 4096` 时，分数矩阵有多少元素？

解：`128 × 128 = 16384`。每个头一张，多头的总量再乘头数。

分数矩阵的每一行对应一个 query，每一列对应一个 key。softmax 沿最后一维（key 方向）进行，使每个 query 对所有可见 key 的权重和为 1。

## 2.3 手算

取 `T = 2`，`D = 2`。

```
q = [[1, 0],      k = [[1, 0],      v = [[10, 20],
     [0, 1]]           [0, 1]]           [30, 40]]
```

**第一步：`q @ k.T`**

```
k.T = [[1, 0],
       [0, 1]]

q @ k.T = [[1, 0],
           [0, 1]]
```

**第二步：除以 `√2 ≈ 1.414`**

```
[[0.707, 0],
 [0, 0.707]]
```

**第三步：因果掩码**

```
[[0.707, −∞],
 [0, 0.707]]
```

**第四步：逐行 softmax**

```
第一行：e^0.707 = 2.028，e^(−∞) = 0
        归一化得 [1.000, 0.000]

第二行：e^0 = 1，e^0.707 = 2.028，和 = 3.028
        归一化得 [0.330, 0.670]
```

**第五步：`A V`**

```
第一行：1.000×[10,20] + 0×[30,40] = [10, 20]
第二行：0.330×[10,20] + 0.670×[30,40] = [23.4, 33.4]
```

第二行的输出混入了第一个 token 的 value，因为因果掩码允许它看到自己和前面的 token。

## 2.4 为什么除以 √D

设 `q` 与 `k` 的每个分量独立、均值 0、方差 1。点积是 D 个乘积之和：

```
s = Σ_{i=1}^{D} q_i k_i
```

每个乘积的期望为 0，方差为 1。独立随机变量相加，方差相加，所以：

```
E[s] = 0
Var(s) = D
标准差(s) = √D
```

**例 2.3** D = 128 时，分数的典型范围？

解：标准差 `√128 ≈ 11.3`，分数常落在 ±11。

softmax 要计算 `e^s`。`e^11 ≈ 59874`，接近 fp16 上限 65504，更大就溢出。

除以 `√D` 后：

```
Var(s / √D) = D / D = 1
标准差 = 1
```

分数落在 ±1，`e^1 ≈ 2.718`，安全。

**例 2.4** D = 256 时缩放系数是多少？

解：`1/√256 = 1/16 = 0.0625`。

缩放不只为了防溢出。分数差异过大时，softmax 会接近 one-hot，梯度接近 0，训练难以推进。除以 `√D` 让分布保持在可学习的范围。

## 2.5 因果掩码与 padding 掩码

生成任务中，位置 i 只能看 `≤ i` 的 token。把未来位置设为 `−∞`。

**性质 2.1** `e^(−∞) = 0`，所以 softmax 后被屏蔽位置的权重恰好为 0。

为什么不能乘 0：softmax 的分子是 `e^x`，乘 0 后 `e^0 = 1`，该位置仍会分到权重。只有 `−∞` 才真正屏蔽。

**例 2.5** 如果一整行都是 `−∞` 会怎样？

解：分子全为 0，分母为 0，得到 `0/0 = nan`。因果掩码的对角线保证每个位置至少能看到自己，因此不会出现整行 `−∞`。

实际 batch 中序列长度不同，需要 padding。pad 位置不应该被关注，所以要再加一张 padding 掩码：

```
causal[i,j] = j <= i
valid[j]    = j 不是 pad
mask[i,j]   = causal[i,j] and valid[j]
```

**例 2.6** 序列 `[A, B, PAD]`，位置 2 是 pad。位置 1 的 query 能看哪些 key？

解：因果允许 `0, 1`，padding 排除 `2`。位置 1 能看 `0, 1`，看不到 pad。

实现上通常把 mask 写成加性形式：允许的位置加 0，不允许的位置加 `−inf`。这样可以直接与分数相加，不需要额外的分支。

## 2.6 复杂度与显存

**性质 2.2** 分数矩阵是 `(T, T)`，计算需要 `O(T^2 D)` 次运算。

分解：

```
Q K^T：2 × T^2 × D
softmax：约 T^2 次指数
A V：  2 × T^2 × D
```

序列长度翻倍，注意力开销变为 4 倍。这是长序列推理昂贵的原因之一。

**例 2.7** T 从 1024 增加到 4096，注意力计算量变为几倍？

解：`(4096/1024)^2 = 16` 倍。

标准实现会显式存储 `(T, T)` 的权重矩阵，显存也是 `O(T^2)`（每个头、每个 batch 一份）。FlashAttention 一类算法把计算分块，不把完整权重矩阵写入显存，显存降到 `O(T)`，但计算量仍是 `O(T^2 D)`。

## 2.7 Python 实现

```python
import numpy as np

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def self_attention(X, Wq, Wk, Wv):
    T, D = X.shape
    Q = X @ Wq
    K = X @ Wk
    V = X @ Wv

    scores = Q @ K.T / np.sqrt(D)
    mask = np.tril(np.ones((T, T), dtype=bool))
    scores = np.where(mask, scores, -np.inf)

    return softmax(scores) @ V
```

逐行说明：

1. `X @ Wq` 得到查询，形状不变。
2. `K.T` 把键转置，使内维对齐。
3. 除以 `√D` 控制数值范围。
4. `np.tril` 生成下三角布尔矩阵，`True` 表示允许。
5. `np.where` 把不允许的位置设为 `−∞`。
6. softmax 后乘 V，得到加权和。

**例 2.8** 如果输入是 `(B, T, D)`，上面的代码需要改哪里？

解：投影仍是 `X @ Wq`，形状 `(B, T, D)`；`K.T` 要改成 `K.transpose(0, 2, 1)`；分数是 `(B, T, T)`；mask 仍是 `(T, T)`，通过广播作用到每个 batch。

## 常见错误

- 忘记转置 K，形状不匹配。
- 忘记除以 `√D`，softmax 溢出。
- 掩码用 0 而不是 `−∞`。
- 整行 `−∞`，得到 nan。
- 把 `A V` 写成 `V A`，形状或语义错误。
- softmax 沿错误维度做，变成对 query 归一化。
- 忘记 padding 掩码，模型关注到 pad token。
- 多头时用 `√D` 而不是 `√d`。

## 练习

<Quiz question="写出自注意力中 scores 的计算公式。" :keywords="['qk']">

`scores = Q K^T / √D`。

</Quiz>

<Quiz question="D = 64 时缩放系数是多少？" :any-keywords="['0.125', '1/8']">

`1/√64 = 1/8 = 0.125`。

</Quiz>

<Quiz question="为什么掩码用 −∞ 而不是乘 0？">

乘 0 后 `e^0 = 1`，仍会分到权重；`−∞` 的指数为 0，才真正屏蔽。

</Quiz>

<Quiz question="序列长度从 1024 增加到 4096，注意力计算量变为几倍？" :keywords="['16']">

`(4096/1024)^2 = 16` 倍。

</Quiz>

<Quiz question="带 batch 与多头时，分数矩阵的形状是什么？">

`(B, H, T, T)`。

</Quiz>

<Quiz question="padding 掩码解决什么问题？">

避免模型关注到补齐用的 pad token，pad 位置不携带真实内容。

</Quiz>

<Choice
  question="attention 的输出形状是？"
  :options="['(T, T)', '(T, D)', '(D, D)', '(1, T)']"
  :answer="1"
  explain="权重 (T,T) 乘 V (T,D)，结果为 (T,D)。"
/>

<Choice
  question="因果掩码的对角线为什么必须是 True？"
  :options="['为了计算方便', '否则整行 −∞ 导致 nan', '为了节省显存', '为了匹配形状']"
  :answer="1"
  explain="每个位置至少要能看到自己，否则 softmax 分母为 0。"
/>

<Choice
  question="softmax 应该沿哪个维度做？"
  :options="['query 维', 'key 维', 'batch 维', '头维']"
  :answer="1"
  explain="每个 query 对所有 key 的分数归一化，所以沿最后一维。"
/>

<Choice
  question="FlashAttention 主要节省了什么？"
  :options="['计算量', '权重矩阵的显存', '参数量', '词表大小']"
  :answer="1"
  explain="分块计算，不把完整的 (T,T) 权重写入显存；计算量仍是 O(T^2 D)。"
/>

<CodeRunner
  title="实现单头自注意力"
  :height="280"
  expected="(5, 16)"
  hint="计算 Q、K、V，除以 √D，应用掩码，softmax 后乘 V"
  code="import numpy as np&#10;&#10;def softmax(x):&#10;    x = x - x.max(axis=-1, keepdims=True)&#10;    e = np.exp(x)&#10;    return e / e.sum(axis=-1, keepdims=True)&#10;&#10;T, D = 5, 16&#10;X = np.random.randn(T, D)&#10;Wq, Wk, Wv = (np.random.randn(D, D) * 0.1 for _ in range(3))&#10;Q, K, V = X @ Wq, X @ Wk, X @ Wv&#10;mask = np.tril(np.ones((T, T), dtype=bool))&#10;scores = np.where(mask, Q @ K.T / np.sqrt(D), -np.inf)&#10;print((softmax(scores) @ V).shape)"
/>

<CodeRunner
  title="复现两 token 的手算结果"
  :height="280"
  expected="[[10.0, 20.0], [23.4, 33.4]]"
  hint="q、k 是单位矩阵，v 是 [[10,20],[30,40]]，加因果掩码"
  code="import numpy as np&#10;&#10;def softmax(x):&#10;    x = x - x.max(axis=-1, keepdims=True)&#10;    e = np.exp(x)&#10;    return e / e.sum(axis=-1, keepdims=True)&#10;&#10;q = np.eye(2)&#10;k = np.eye(2)&#10;v = np.array([[10., 20.], [30., 40.]])&#10;scores = q @ k.T / np.sqrt(2)&#10;mask = np.tril(np.ones((2, 2), dtype=bool))&#10;scores = np.where(mask, scores, -np.inf)&#10;out = softmax(scores) @ v&#10;print(np.round(out, 1).tolist())"
/>

## 下一节

→ [3. 多头注意力](/transformer/multi-head)
