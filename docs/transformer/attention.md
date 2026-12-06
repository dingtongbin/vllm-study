# 2. 自注意力

## 学习目标

- 写出自注意力的五步计算，追踪每一步的形状。
- 手算一次两 token 的完整注意力。
- 推导除以 `√D` 的原因。
- 说明因果掩码为什么用 `−∞`。

## 2.1 定义

**定义 2.1** 设输入 `X` 的形状为 `(T, D)`，自注意力为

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

本节先看单头，所以把模型维度与每个头的维度都记作 `D`。多头时每个头的维度是 `d = D/h`，缩放要用 `√d`，不是 `√D`。

## 2.2 形状追踪

| 步骤 | 形状 |
|---|---|
| `X` | `(T, D)` |
| `Q`、`K`、`V` | `(T, D)` |
| `Q K^T` | `(T, T)` |
| `A` | `(T, T)` |
| `A V` | `(T, D)` |

**例 2.1** `T = 128`、`D = 4096` 时，分数矩阵有多少元素？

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

## 2.4 为什么除以 √D

设 `q` 与 `k` 的每个分量独立、均值 0、方差 1。点积是 D 个乘积之和：

```
s = Σ_{i=1}^{D} q_i k_i
```

每个乘积的方差为 1，独立相加后方差为 D，标准差为 `√D`。

**例 2.2** D = 128 时，分数的典型范围？

解：标准差 `√128 ≈ 11.3`，分数常落在 ±11。

softmax 要计算 `e^s`。`e^11 ≈ 59874`，接近 fp16 上限 65504，更大就溢出。

除以 `√D` 后方差变为 1：

```
Var(s / √D) = D / D = 1
```

分数落在 ±1，`e^1 ≈ 2.718`，安全。

**例 2.3** D = 256 时缩放系数是多少？

解：`1/√256 = 1/16 = 0.0625`。

## 2.5 因果掩码

生成任务中，位置 i 只能看 `≤ i` 的 token。把未来位置设为 `−∞`。

**性质 2.1** `e^(−∞) = 0`，所以 softmax 后被屏蔽位置的权重恰好为 0。

为什么不能乘 0：softmax 的分子是 `e^x`，乘 0 后 `e^0 = 1`，该位置仍会分到权重。只有 `−∞` 才真正屏蔽。

**例 2.4** 如果一整行都是 `−∞` 会怎样？

解：分子全为 0，分母为 0，得到 `0/0 = nan`。因果掩码的对角线保证每个位置至少能看到自己，因此不会出现整行 `−∞`。

## 2.6 复杂度

**性质 2.2** 分数矩阵是 `(T, T)`，计算需要 `O(T^2 D)` 次运算。

序列长度翻倍，注意力开销变为 4 倍。这是长序列推理昂贵的原因之一。

**例 2.5** T 从 1024 增加到 4096，注意力计算量变为几倍？

解：`(4096/1024)^2 = 16` 倍。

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

## 常见错误

- 忘记转置 K，形状不匹配。
- 忘记除以 `√D`，softmax 溢出。
- 掩码用 0 而不是 `−∞`。
- 整行 `−∞`，得到 nan。
- 把 `A V` 写成 `V A`，形状或语义错误。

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

<CodeRunner
  title="实现单头自注意力"
  :height="280"
  expected="(5, 16)"
  hint="计算 Q、K、V，除以 √D，应用掩码，softmax 后乘 V"
  code="import numpy as np&#10;&#10;def softmax(x):&#10;    x = x - x.max(axis=-1, keepdims=True)&#10;    e = np.exp(x)&#10;    return e / e.sum(axis=-1, keepdims=True)&#10;&#10;T, D = 5, 16&#10;X = np.random.randn(T, D)&#10;Wq, Wk, Wv = (np.random.randn(D, D) * 0.1 for _ in range(3))&#10;Q, K, V = X @ Wq, X @ Wk, X @ Wv&#10;mask = np.tril(np.ones((T, T), dtype=bool))&#10;scores = np.where(mask, Q @ K.T / np.sqrt(D), -np.inf)&#10;print((softmax(scores) @ V).shape)"
/>

## 下一节

→ [3. 多头注意力](/transformer/multi-head)
