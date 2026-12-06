# 5. 广播

## 学习目标

- 按规则判断两个形状能否广播。
- 说明 `keepdims` 如何影响广播。
- 在 softmax 中正确使用广播。
- 区分逻辑扩展与真实复制。

## 5.1 规则

**定义 5.1** 形状不同的数组在满足条件时可以扩展为同一形状后运算，称为广播。

规则：从右向左逐维比较。每一维要么相等，要么其中一个是 1。长度为 1 的维度会被复制成目标长度。

## 5.2 判断步骤

**例 5.1** `(4, 7)` 与 `(7,)`。

解：右对齐后比较 7 与 7，相等，可以广播。结果 `(4, 7)`。缺少的前导维视为 1。

**例 5.2** `(4, 7)` 与 `(4,)`。

解：右对齐比较 7 与 4，既不相等也没有 1，不能广播，报错。

**例 5.3** `(4, 7)` 与 `(4, 1)`。

解：比较 7 与 1，其中一个是 1，可以广播。`(4, 1)` 被复制成 `(4, 7)`。

**例 5.4** `(2, 3, 4)` 与 `(4,)`。

解：右对齐比较 4 与 4，可以广播。结果 `(2, 3, 4)`。

## 5.3 常见组合

| A | B | 结果 | 说明 |
|---|---|---|---|
| `(4, 7)` | `(4, 1)` | `(4, 7)` | 列方向复制 |
| `(4, 7)` | `(7,)` | `(4, 7)` | 自动补前导 1 |
| `(4, 7)` | `(1, 7)` | `(4, 7)` | 行方向复制 |
| `(4, 7)` | `(4,)` | 报错 | 7 与 4 不匹配 |

## 5.4 keepdims

**定义 5.2** 归约操作会删除被归约的维度。`keepdims=True` 保留该维度，长度设为 1。

```python
import numpy as np

x = np.random.randn(4, 7)
print(x.max(axis=-1).shape)                 # (4,)
print(x.max(axis=-1, keepdims=True).shape)  # (4, 1)
```

**例 5.5** 从每一行减去该行最大值。

```python
x = np.random.randn(4, 7)
row_max = x.max(axis=-1, keepdims=True)   # (4, 1)
y = x - row_max                            # (4, 7)
```

不加 `keepdims` 时得到 `(4,)`，与 `(4, 7)` 右对齐是 7 与 4，无法广播。

## 5.5 softmax 中的广播

数值稳定的 softmax 需要两个 `keepdims=True`：

```python
def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)   # (4, 1)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)  # (4, 1)
```

第一个用于减最大值，第二个用于归一化。两个都不能省略。

**例 5.6** 对 `(2, 3)` 的输入做 softmax，两个归约结果的形状是什么？

解：都是 `(2, 1)`，可以与 `(2, 3)` 广播。

## 5.6 逻辑扩展与真实复制

**性质 5.1** 广播在逻辑上扩展，通常不复制数据。长度为 1 的维度步长设为 0，读取时重复访问同一块内存。

```python
a = np.zeros((4, 1))
b = np.broadcast_to(a, (4, 7))
print(b.shape)      # (4, 7)
print(b.strides)    # 第 1 维步长为 0
```

但某些操作要求连续内存，会触发物化复制：

```python
c = b.copy()
print(c.flags['C_CONTIGUOUS'])   # True
```

## 5.7 Python 中的写法

```python
import numpy as np

a = np.arange(4).reshape(4, 1)
b = np.arange(7).reshape(1, 7)
print((a + b).shape)       # (4, 7)
```

每一行加上同一个向量：

```python
x = np.ones((4, 7))
v = np.arange(7)
print((x + v).shape)       # (4, 7)
```

## 5.8 读广播报错

形状不匹配时，NumPy 的报错会直接写出两个形状：

```
ValueError: operands could not be broadcast together with shapes (4,7) (4,)
```

读法是：从右向左对齐，`7` 与 `4` 不相等，也没有 `1`，所以失败。

如果本意是每行减去一个长度为 4 的向量，应该先把 `(4,)` 变成 `(4, 1)`：

```python
v = np.arange(4)
print((x - v[:, None]).shape)   # (4, 7)
```

`v[:, None]` 在末尾加一个长度为 1 的维度，形状从 `(4,)` 变为 `(4, 1)`，再与 `(4, 7)` 广播。`v.reshape(4, 1)` 效果相同，但 `[:, None]` 更短，也更明确地表示「加一维」。

## 常见错误

- 把 `(4, 7)` 减 `(4,)`，以为按行广播。
- 归约后忘记 `keepdims=True`。
- 误以为广播会复制内存，担心显存占用。
- 对多维张量只考虑最后一维，忽略前面的维度。
- 用 `reshape` 代替 `None` 加维，导致形状语义错误。

## 练习

<Quiz question="(4, 7) 减去 (4, 1) 的结果形状是什么？" :keywords="['(4,7)']">

`(4, 1)` 扩展为 `(4, 7)`，结果 `(4, 7)`。

</Quiz>

<Quiz question="为什么 (4, 7) 减去 (4,) 会报错？">

右对齐比较 7 与 4，不相等也没有 1，无法广播。

</Quiz>

<Quiz question="归约后加 keepdims=True 的作用是什么？">

保留被归约的维度为长度 1，使其能与原数组广播。

</Quiz>

<Quiz question="(2, 3, 4) 与 (4,) 能广播吗？结果形状是什么？" :keywords="['(2,3,4)']">

右对齐 4 与 4 相等，可以广播，结果 `(2, 3, 4)`。

</Quiz>

<Quiz question="要让 (4, 7) 减去 (4,) 按行进行，应把 (4,) 改成什么形状？">

改成 `(4, 1)`，例如用 `v[:, None]` 或 `v.reshape(4, 1)`。

</Quiz>

<Choice
  question="softmax 中 keepdims=True 的作用是？"
  :options="['加快计算', '保留维度以便广播', '减少显存', '改变精度']"
  :answer="1"
  explain="归约后保留长度 1 的维度，使 (4,7) 能减去 (4,1)。"
/>

<Choice
  question="广播会真实复制数据吗？"
  :options="['总是复制', '通常不复制，按步长 0 重复读取', '从不复制', '只在 CPU 上复制']"
  :answer="1"
  explain="逻辑扩展，长度 1 的维度步长为 0。"
/>

<CodeRunner
  title="验证 keepdims 与广播"
  :height="190"
  expected="(4,)&#10;(4, 1)&#10;(4, 7)"
  hint="分别打印不加 keepdims、加 keepdims、相减后的形状"
  code="import numpy as np&#10;x = np.random.randn(4, 7)&#10;print(x.max(axis=-1).shape)&#10;m = x.max(axis=-1, keepdims=True)&#10;print(m.shape)&#10;print((x - m).shape)"
/>

## 下一部分

→ [Transformer](/transformer/embedding)
