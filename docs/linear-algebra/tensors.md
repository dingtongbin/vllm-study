# 1. 标量、向量、矩阵、张量

## 学习目标

- 区分标量、向量、矩阵、张量，读出它们的形状。
- 说明 `shape`、`size`、`nbytes`、`strides` 四个属性的含义。
- 用行优先存储计算元素的地址。
- 区分 `(3,)` 与 `(3, 1)`，说明 `reshape` 与转置是否复制数据。

## 1.1 四个层次

| 名称 | 维度 | 例子 | 形状 |
|---|---|---|---|
| 标量 | 0 | 3.14 | `()` |
| 向量 | 1 | `[1, 2, 3]` | `(3,)` |
| 矩阵 | 2 | 数表 | `(行, 列)` |
| 张量 | 3 及以上 | 多层矩阵 | `(d0, d1, d2)` |

```python
import numpy as np

print(np.array(3.14).shape)        # ()
print(np.array([1, 2, 3]).shape)   # (3,)
print(np.ones((2, 4)).shape)       # (2, 4)
print(np.ones((2, 3, 4)).shape)    # (2, 3, 4)
```

**定义 1.1** `shape` 是一个元组，从左到右表示各维长度。

**性质 1.1** 元素总数是各维长度之积；字节数是元素总数乘以每个元素的字节数。

**例 1.1** 形状 `(2, 3, 4)` 的 fp16 张量有多少元素、占多少字节？

解：

```
元素数 = 2 × 3 × 4 = 24
字节数 = 24 × 2 = 48
```

```python
x = np.ones((2, 3, 4), dtype=np.float16)
print(x.size)      # 24
print(x.nbytes)    # 48
```

## 1.2 行优先存储与步长

NumPy 默认按行优先（C 顺序）存储：最后一维变化最快，第一维变化最慢。

**定义 1.2** `strides` 表示沿每一维移动一个位置时，地址跳过多少字节。

**例 1.2** 形状 `(2, 3)` 的 fp32 数组，strides 是多少？

解：每个 float 占 4 字节。沿第 1 维（列）走一步跳 4 字节；沿第 0 维（行）走一步跳 3 个 float，即 12 字节。

```
strides = (12, 4)
```

```python
x = np.ones((2, 3), dtype=np.float32)
print(x.strides)      # (12, 4)
```

**例 1.3** 元素 `[1, 2]` 的地址是多少？

解：下标从 0 开始，`[1, 2]` 表示第 1 行第 2 列。从起始地址出发，跳过 1 行（12 字节）再跳过 2 列（8 字节），共 20 字节。

## 1.3 常见推理形状

| 用途 | 形状 | 含义 |
|---|---|---|
| 隐藏状态 | `(batch, seq, hidden)` | 每层输入输出 |
| 注意力分数 | `(batch, heads, seq, seq)` | token 两两相似度 |
| KV cache | `(blocks, block_size, kv_heads, head_dim)` | 分块缓存 |
| logits | `(batch, seq, vocab)` | 词表分数 |

**例 1.4** `(4, 128, 4096)` 表示什么？

解：4 条序列，每条 128 个 token，每个 token 是 4096 维向量。

## 1.4 一维与二维

`(3,)` 是一维向量，`(3, 1)` 是二维矩阵。元素个数相同，广播行为不同。

```python
a = np.array([1, 2, 3])        # (3,)
b = np.array([[1], [2], [3]])  # (3, 1)
print(a.shape, b.shape)        # (3,) (3, 1)
```

**例 1.5** 把 `(3,)` 变成 `(3, 1)`。

解：用 `a[:, None]` 或 `a.reshape(3, 1)`。

```python
print(a[:, None].shape)        # (3, 1)
```

## 1.5 视图与复制

`reshape` 与转置通常返回视图，不复制数据，只改变形状与步长。

```python
x = np.ones((2, 3), dtype=np.float32)
y = x.reshape(3, 2)
z = x.T
print(y.strides, z.strides)   # (8, 4) (4, 12)
```

`reshape` 只有在无法用新步长表示时才会复制。转置不复制。

**例 1.6** 判断 `x.T` 是否连续。

解：

```python
print(x.T.flags['C_CONTIGUOUS'])   # False
```

内存不连续会影响某些算子的性能，必要时用 `.copy()` 转成连续。

## 1.6 Python 检查清单

```python
import numpy as np

x = np.random.randn(4, 128, 4096)
print(x.shape)       # (4, 128, 4096)
print(x.ndim)        # 3
print(x.size)        # 2097152
print(x.dtype)       # float64
print(x.strides)     # 每维步长
```

调试时先打印这五项，再看是哪一维对不上。

## 常见错误

- 把 `(3,)` 当成 `(3, 1)` 去广播，报错。
- 认为转置会复制数据。它返回视图。
- 认为 `reshape` 永远不复制。无法用步长表示时会复制。
- 忽略 dtype，fp16 与 fp32 的字节数不同。
- 形状顺序写反：`(batch, seq, hidden)` 与 `(seq, batch, hidden)` 不同。

## 练习

<Quiz question="形状 (4, 128, 4096) 的张量，三个维度分别代表什么？">

`(batch, seq_len, hidden_dim)`：批次、序列长度、隐藏维度。

</Quiz>

<Quiz question="形状 (2, 3, 4) 的 fp16 张量占多少字节？" :keywords="['48']">

24 个元素，每个 2 字节，共 48 字节。

</Quiz>

<Quiz question="(3,) 与 (3, 1) 有什么区别？">

前者是一维向量，后者是二维矩阵。元素个数相同，广播行为不同。

</Quiz>

<Quiz question="形状 (2, 3) 的 fp32 数组，strides 通常是多少？" :keywords="['(12,4)', '12', '4']">

`(12, 4)`：每行 3 个 float 共 12 字节，每个元素 4 字节。

</Quiz>

<Choice
  question="NumPy 的 .T 会复制数据吗？"
  :options="['会', '不会，返回视图', '取决于 dtype', '取决于设备']"
  :answer="1"
  explain="转置只交换形状与步长，不复制内存。"
/>

<Choice
  question="关于 reshape，正确的是？"
  :options="['一定不复制', '一定复制', '能用步长表示时不复制，否则复制', '只对二维有效']"
  :answer="2"
  explain="能表示为新步长时返回视图，否则需要复制。"
/>

<CodeRunner
  title="检查张量属性"
  :height="190"
  expected="(2, 3, 4)&#10;24&#10;48"
  hint="分别打印 shape、size、nbytes"
  code="import numpy as np&#10;x = np.ones((2, 3, 4), dtype=np.float16)&#10;print(x.shape)&#10;print(x.size)&#10;print(x.nbytes)"
/>

## 下一节

→ [2. 点积](/linear-algebra/dot-product)
