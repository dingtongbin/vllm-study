# 3. 多头注意力

## 学习目标

- 说明多头注意力如何切分与合并。
- 写出形状变化与参数量。
- 理解不同头的作用。
- 用 NumPy 实现多头注意力。

## 3.1 定义

**定义 3.1** 把隐藏维度 `D` 分成 `h` 份，每份维度为 `d = D/h`，每个头独立计算注意力，最后拼接并经过输出投影。

```
每个头的维度 d = D / h
```

**例 3.1** `D = 4096`、`h = 32` 时，每个头的维度是多少？

解：`4096 / 32 = 128`。

## 3.2 形状变化

```
输入 X              (T, D)
Q = X W_q           (T, D)
切分后               (h, T, d)
每个头算注意力        (h, T, d)
拼接回               (T, D)
乘 W_o              (T, D)
```

**例 3.2** `T = 5`、`D = 16`、`h = 4`，追踪形状。

解：`d = 4`。`Q` 从 `(5, 16)` reshape 成 `(5, 4, 4)`，再转置成 `(4, 5, 4)`。每个头做 `(5,4)@(4,5)` 得到 `(5,5)` 的分数，softmax 后乘 V 得 `(5,4)`。四个头拼回 `(5,16)`。

```python
import numpy as np

T, D, h = 5, 16, 4
d = D // h
X = np.random.randn(T, D)
Wq = np.random.randn(D, D) * 0.1
Q = X @ Wq
print(Q.reshape(T, h, d).transpose(1, 0, 2).shape)   # (4, 5, 4)
```

## 3.3 参数量

**性质 3.1** 多头注意力的参数量约为 `4D^2`。

四个矩阵 `W_q`、`W_k`、`W_v`、`W_o`，每个 `D × D`。这不是 h 个独立的 `D × D` 矩阵，而是把一个大矩阵的输出维度切成 h 份。

**例 3.3** `D = 4096` 时，注意力参数量是多少？

解：

```
4 × 4096^2 = 67,108,864 ≈ 6.7 × 10^7
```

约 6700 万。前馈网络约 `8D^2`，是它的两倍。

## 3.4 为什么需要多个头

单个头只能学习一种关注模式。多个头可以分别关注不同关系，例如语法依赖、位置邻近、指代关系。

**例 3.4** 头数增加会怎样？

解：每个头维度变小，单头表达能力下降，但头之间可以分工。总参数量基本不变。头数过多时，每个头维度太小，效果反而下降。

## 3.5 完整实现

```python
import numpy as np

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

def multi_head_attention(X, Wq, Wk, Wv, Wo, h):
    T, D = X.shape
    d = D // h

    def split(t):
        return t.reshape(T, h, d).transpose(1, 0, 2)   # (h, T, d)

    Q, K, V = split(X @ Wq), split(X @ Wk), split(X @ Wv)

    scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d)      # (h, T, T)
    mask = np.tril(np.ones((T, T), dtype=bool))
    scores = np.where(mask, scores, -np.inf)

    out = softmax(scores) @ V                            # (h, T, d)
    out = out.transpose(1, 0, 2).reshape(T, D)           # (T, D)
    return out @ Wo
```

逐行说明：

1. `split` 把 `(T, D)` 变成 `(h, T, d)`。
2. `K.transpose(0, 2, 1)` 把 `(h, T, d)` 变成 `(h, d, T)`，使内维对齐。
3. 每个头独立算分数与 softmax。
4. `out.transpose(1, 0, 2).reshape(T, D)` 把各头拼回。
5. 最后乘 `W_o` 混合各头的信息。

## 3.6 常见错误

- reshape 与 transpose 的顺序写反，导致头之间数据错位。
- 忘记除以 `√d`，用的是 `√D`。
- 拼接后忘记乘 `W_o`。
- 头数不能整除 `D`。
- GQA 中 KV 头数少于 Q 头数，不能直接按同一方式切分。

## 练习

<Quiz question="D = 4096、头数 32 时，每个头的维度是多少？" :keywords="['128']">

`4096 / 32 = 128`。

</Quiz>

<Quiz question="多头注意力的参数量约为多少？" :any-keywords="['4d^2', '4d²']">

约 `4D^2`。

</Quiz>

<Quiz question="Q 的形状从 (T, D) 变成 (h, T, d) 经过哪两步？">

先 `reshape(T, h, d)`，再 `transpose(1, 0, 2)`。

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

<CodeRunner
  title="追踪多头注意力的形状"
  :height="200"
  expected="(4, 5, 4)&#10;(4, 5, 5)"
  hint="先 split 成 (h,T,d)，再算 Q@K.T"
  code="import numpy as np&#10;T, D, h = 5, 16, 4&#10;d = D // h&#10;Q = np.random.randn(T, D).reshape(T, h, d).transpose(1, 0, 2)&#10;print(Q.shape)&#10;print((Q @ Q.transpose(0, 2, 1)).shape)"
/>

## 下一节

→ [4. 位置编码与 RoPE](/transformer/rope)
