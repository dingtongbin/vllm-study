# 4. 转置

## 学习目标

- 计算矩阵的转置。
- 说明三维及以上张量 `.T` 的行为。
- 说明注意力中为什么需要转置。
- 理解视图、步长与内存连续性。

## 4.1 定义

**定义 4.1** 把矩阵的行与列互换，称为转置，记作 `A^T`。形状 `(m, n)` 变为 `(n, m)`。

**例 4.1** 求转置。

```
A = [[1, 2, 3],
     [4, 5, 6]]          形状 (2, 3)

A^T = [[1, 4],
       [2, 5],
       [3, 6]]           形状 (3, 2)
```

```python
import numpy as np

A = np.array([[1., 2., 3.], [4., 5., 6.]])
print(A.T)
```

## 4.2 三维张量的 .T

NumPy 的 `.T` 会把所有维度逆序，不只是交换最后两维。

```python
x = np.ones((2, 3, 4))
print(x.T.shape)      # (4, 3, 2)
```

推理代码中通常只想交换两个指定维度，应使用 `transpose`：

```python
print(x.transpose(0, 2, 1).shape)   # (2, 4, 3)
print(x.swapaxes(1, 2).shape)       # (2, 4, 3)
```

只交换两维时，`swapaxes` 比写完整的 `transpose` 参数更清楚。

**例 4.2** 把 `(B, T, H, D)` 变成 `(B, H, T, D)`。

解：

```python
x = np.ones((2, 5, 4, 8))
print(x.transpose(0, 2, 1, 3).shape)   # (2, 4, 5, 8)
```

`transpose(0, 2, 1, 3)` 表示新形状的第 0 维来自原第 0 维，第 1 维来自原第 2 维，依此类推。

**常见错误**：对四维张量使用 `.T`，以为只交换最后两维，结果形状完全错乱。

## 4.3 注意力中的转置

`q` 与 `k` 的形状都是 `(T, D)`，无法直接相乘。转置后内维对齐：

```
(T, D) @ (D, T) → (T, T)
```

```python
import numpy as np

T, D = 3, 4
q = np.random.randn(T, D)
k = np.random.randn(T, D)

print((q @ k.T).shape)                     # (3, 3)
print((q @ k.T)[0, 1], np.dot(q[0], k[1])) # 相等
```

结果的 `[i, j]` 是 `q[i]` 与 `k[j]` 的点积。

## 4.4 视图与步长

`.T` 与 `transpose` 返回视图，不复制数据，只交换形状与步长。

```python
import numpy as np

A = np.ones((2, 3), dtype=np.float32)
print(A.strides)     # (12, 4)
print(A.T.strides)   # (4, 12)
```

**例 4.3** 判断转置后的数组是否连续。

解：

```python
print(A.T.flags['C_CONTIGUOUS'])   # False
```

某些操作要求连续内存，会触发复制：

```python
B = A.T.copy()
print(B.flags['C_CONTIGUOUS'])     # True
```

高性能算子通常直接按步长读取，避免复制。

## 4.5 Python 中的写法

```python
import numpy as np

A = np.ones((2, 3))
print(A.T.shape)                    # (3, 2)
print(np.transpose(A).shape)        # (3, 2)
print(A.transpose(1, 0).shape)      # (3, 2)
```

批量转置：

```python
x = np.ones((4, 2, 3))
print(x.transpose(0, 2, 1).shape)   # (4, 3, 2)
```

## 常见错误

- 认为 `.T` 对三维张量只交换最后两维。
- 认为转置会复制数据。
- 转置后继续做要求连续内存的操作，触发隐式复制。
- 混淆 `transpose` 的参数顺序。
- 在注意力里忘记转置 K，形状不匹配。

## 练习

<Quiz question="形状 (2, 5) 的矩阵转置后形状是什么？" :keywords="['(5,2)']">

交换行列，得 `(5, 2)`。

</Quiz>

<Quiz question="形状 (2, 3, 4) 的张量用 .T 后形状是什么？" :keywords="['(4,3,2)']">

`.T` 逆序所有维度，得 `(4, 3, 2)`。

</Quiz>

<Quiz question="q 与 k 的形状都是 (T, D)，q @ k.T 的结果形状是什么？" :keywords="['(t,t)']">

`k.T` 为 `(D, T)`，相乘得 `(T, T)`。

</Quiz>

<Quiz question="如何把 (B, T, H, D) 变成 (B, H, T, D)？" :keywords="['transpose(0,2,1,3)', 'transpose']">

使用 `transpose(0, 2, 1, 3)`。

</Quiz>

<Choice
  question="NumPy 的 .T 会复制数据吗？"
  :options="['会', '不会，返回视图', '取决于 dtype', '取决于设备']"
  :answer="1"
  explain="只交换形状与步长，不复制内存。"
/>

<Choice
  question="转置后的数组通常？"
  :options="['内存连续', '内存不连续', '变成一维', '丢失数据']"
  :answer="1"
  explain="步长交换后不再是 C 连续。"
/>

<CodeRunner
  title="验证三维张量的转置"
  :height="180"
  expected="(2, 3, 4)&#10;(4, 3, 2)&#10;(2, 4, 3)"
  hint="打印原形状、.T 形状、transpose(0,2,1) 形状"
  code="import numpy as np&#10;x = np.ones((2, 3, 4))&#10;print(x.shape)&#10;print(x.T.shape)&#10;print(x.transpose(0, 2, 1).shape)"
/>

## 下一节

→ [5. 广播](/linear-algebra/broadcast)
