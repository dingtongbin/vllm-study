# 4. 位置编码与 RoPE

## 学习目标

- 说明注意力为什么需要位置编码。
- 从二维旋转推导 RoPE 的公式。
- 说明 RoPE 为什么表示相对位置。
- 用 NumPy 实现 RoPE 并验证点积只依赖位置差。

## 4.1 为什么需要位置编码

注意力对输入顺序不敏感。把序列打乱，输出只是各行顺序改变，数值不变。

**例 4.1** 说明注意力对顺序不敏感。

解：`Q @ K.T` 的第 `[i,j]` 项只依赖第 i 个 query 与第 j 个 key。交换 token 的顺序，等于同时交换 Q、K、V 的行，结果矩阵只是行列重排，值不变。

因此必须显式加入位置信息。

## 4.2 绝对位置编码

为每个位置分配一个可学习向量，加到 token 的 Embedding 上。

```
x_i' = x_i + p_i
```

优点是实现简单。缺点是位置向量与绝对位置绑定，外推到训练时没见过的长度效果差。

## 4.3 RoPE 的旋转

RoPE 不加法，而是旋转。

**定义 4.1** 对向量中的一对分量 `(x, y)`，按角度 θ 旋转：

```
x' = x cos θ − y sin θ
y' = x sin θ + y cos θ
```

写成矩阵：

```
[x']   [cos θ  −sin θ] [x]
[y'] = [sin θ   cos θ] [y]
```

**例 4.2** θ = π/2，对 `(1, 0)` 旋转。

解：

```
x' = 1×0 − 0×1 = 0
y' = 1×1 + 0×0 = 1
```

结果 `(0, 1)`。

RoPE 只旋转 Q 与 K，不旋转 V。位置信息通过注意力分数进入；V 承载内容，不需要改变。

## 4.4 频率

**定义 4.2** 第 i 对维度的频率为

```
θ_i = 1 / base^(2i/d)
```

`base` 通常取 10000，`d` 是头维度。位置 `pos` 的旋转角是 `pos × θ_i`。

低维度的频率高，旋转快；高维度的频率低，旋转慢。这样不同维度覆盖不同的尺度。

**例 4.3** `d = 4`，base = 10000，计算两个频率。

解：

```
i = 0：θ_0 = 1 / 10000^0 = 1
i = 1：θ_1 = 1 / 10000^(2/4) = 1/100 = 0.01
```

## 4.5 为什么表示相对位置

设位置 m 的旋转角为 `mθ`，位置 n 的为 `nθ`。两个旋转后的向量做点积，结果只依赖夹角差 `(m−n)θ`。

**例 4.4** 说明位置差决定点积。

解：旋转矩阵是正交矩阵，保持长度与夹角。两个向量的夹角在旋转后变为 `原夹角 + (m−n)θ`。因此点积只与 `m−n` 有关，与绝对位置无关。

**性质 4.1** RoPE 使注意力分数只依赖相对位置，因此更容易外推到更长序列。

## 4.6 实现

```python
import numpy as np

def rope(x, position, base=10000.0):
    """x: (T, d)。把前一半与后一半的对应分量配对旋转。"""
    T, d = x.shape
    half = d // 2
    theta = base ** (-np.arange(half) / half)
    angles = np.outer(np.arange(T) + position, theta)
    cos, sin = np.cos(angles), np.sin(angles)

    x1, x2 = x[:, :half], x[:, half:]
    return np.concatenate([
        x1 * cos - x2 * sin,
        x1 * sin + x2 * cos,
    ], axis=1)
```

逐行说明：

1. `theta` 是每个维度的频率。
2. `angles` 是位置乘频率，形状 `(T, half)`。
3. 取 cos 与 sin。
4. 把向量切成前后两半，分别作为 `(x, y)`。
5. 用旋转公式组合。

这里采用 LLaMA 的 `rotate_half` 约定：`(x_i, x_{i+d/2})` 是一对，共用频率 `θ_i`。另一种常见写法是相邻两维配对 `(x_{2i}, x_{2i+1})`。两种写法只差一个维度排列，但读源码时必须保持「配对方式」与「频率顺序」一致，否则旋转的角度会对错维度。

**例 4.5** `T=4`、`d=8` 时，输出的形状？

解：仍是 `(4, 8)`。旋转不改变形状。

## 4.7 验证相对位置

```python
import numpy as np

x = np.random.randn(1, 8)
a = rope(x, position=0)
b = rope(x, position=5)
c = rope(x, position=8)
d = rope(x, position=13)

print(np.allclose(a @ b.T, c @ d.T))   # True
```

位置差都是 5，点积相同。这就是相对位置。

## 4.8 常见错误

- 把 RoPE 当成加法位置编码。
- 频率个数写成 d 个。每对分量只需要一个频率，共 d/2 个；`arange(0, d, 2)/d` 与 `arange(d/2)/(d/2)` 数值相同。
- 配对方式与频率顺序不一致：本页代码把前一半与后一半配对；若改成相邻两维配对，频率也要按相邻维重新排列。
- 旋转时前后两半没有对应。
- 忘记位置偏移，decode 时位置从 0 重新开始。
- 认为旋转会改变向量长度。它不改变。

## 练习

<Quiz question="RoPE 通过什么方式注入位置信息？" :keywords="['旋转']">

通过旋转查询与键向量，角度由位置决定。

</Quiz>

<Quiz question="为什么 RoPE 表示相对位置？">

旋转后的点积只依赖夹角差，即位置差。

</Quiz>

<Quiz question="base = 10000、d = 4 时，第一个频率是多少？" answer-key="1">

`θ_0 = 1 / 10000^0 = 1`。

</Quiz>

<Quiz question="本页 RoPE 实现把哪两个维度配成一对？">

前一半与后一半对应的维度，即 `x_i` 与 `x_{i+d/2}`。

</Quiz>

<Choice
  question="注意力为什么需要位置编码？"
  :options="['减少参数量', '注意力本身不区分顺序', '提高精度', '支持多语言']"
  :answer="1"
  explain="打乱输入只改变输出顺序，数值不变。"
/>

<Choice
  question="旋转操作会改变向量的什么？"
  :options="['长度', '方向', '维度', '数据类型']"
  :answer="1"
  explain="旋转保持长度，只改变方向。"
/>

<CodeRunner
  title="验证 RoPE 的相对位置性质"
  :height="240"
  expected="True"
  hint="同一向量旋转到位置 0/5 与 8/13，比较两组点积"
  code="import numpy as np&#10;&#10;def rope(x, pos, base=10000.0):&#10;    T, d = x.shape&#10;    half = d // 2&#10;    theta = base ** (-np.arange(half) / half)&#10;    ang = np.outer(np.arange(T) + pos, theta)&#10;    c, s = np.cos(ang), np.sin(ang)&#10;    x1, x2 = x[:, :half], x[:, half:]&#10;    return np.concatenate([x1*c - x2*s, x1*s + x2*c], axis=1)&#10;&#10;x = np.random.randn(1, 8)&#10;a, b = rope(x, 0), rope(x, 5)&#10;c, d = rope(x, 8), rope(x, 13)&#10;print(np.allclose(a @ b.T, c @ d.T))"
/>

## 下一节

→ [5. 前馈网络与残差](/transformer/ffn)
