# 3. 采样策略

## 学习目标

- 从 logits 计算概率分布。
- 说明 temperature、top-k、top-p 的作用。
- 手算裁剪与重新归一化。
- 说明为什么裁剪后必须归一化。

## 3.1 从 logits 到概率

**定义 3.1** softmax 把任意实数转成概率：

```
softmax(x)_i = e^(x_i) / Σ_j e^(x_j)
```

**例 3.1** 对 `[2, 1, 0]` 计算 softmax。

解：

```
e^2 = 7.389
e^1 = 2.718
e^0 = 1
和 = 11.107
结果 = [0.665, 0.245, 0.090]
```

**例 3.2** 对 `[0, 0, 0]` 计算 softmax。

解：三项相等，各为 `1/3`。

## 3.2 Temperature

**定义 3.2**

```
probs = softmax(logits / T)
```

| T | 效果 |
|---|---|
| 0.5 | 更尖锐，更确定 |
| 1.0 | 原始分布 |
| 2.0 | 更平缓，更随机 |

**例 3.3** `logits = [2,1,0]`，T = 0.5。

解：除以 0.5 得 `[4,2,0]`。

```
e^4 = 54.598
e^2 = 7.389
e^0 = 1
和 = 62.987
结果 = [0.867, 0.117, 0.016]
```

**例 3.4** T = 2。

解：除以 2 得 `[1,0.5,0]`。

```
e^1 = 2.718
e^0.5 = 1.649
e^0 = 1
和 = 5.367
结果 = [0.506, 0.307, 0.186]
```

T 越大，最大值占比越小。T → 0 等价于取最大值。

## 3.3 top-k

只保留概率最高的 k 个候选，其余置零，再归一化。

**例 3.5** `probs = [0.5, 0.3, 0.15, 0.05]`，k = 2。

解：保留 `[0.5, 0.3]`，和为 0.8。

```
归一化后：[0.625, 0.375, 0, 0]
```

```python
import numpy as np

def top_k(probs, k):
    idx = np.argsort(-probs)[:k]
    out = np.zeros_like(probs)
    out[idx] = probs[idx]
    return out / out.sum()
```

## 3.4 top-p

按概率从大到小累加，累到超过 p 时截断，再归一化。

**例 3.6** `probs = [0.5, 0.3, 0.15, 0.05]`，p = 0.8。

解：累积为 `0.5, 0.8, 0.95, 1.0`。达到 0.8 时保留前两个，归一化后 `[0.625, 0.375, 0, 0]`。

**例 3.7** 同一分布，p = 0.9。

解：累积到 0.95 才超过 0.9，保留前三个：

```
[0.5, 0.3, 0.15] / 0.95 = [0.526, 0.316, 0.158, 0]
```

```python
def top_p(probs, p):
    order = np.argsort(-probs)
    cum = np.cumsum(probs[order])
    keep = order[: np.searchsorted(cum, p) + 1]
    out = np.zeros_like(probs)
    out[keep] = probs[keep]
    return out / out.sum()
```

## 3.5 为什么必须重新归一化

裁剪把部分候选置零，剩余概率之和小于 1。不归一化时，按累积和采样会出错，实际分布被扭曲。

**例 3.8** 不归一化时，按 `[0.5, 0.3]` 采样会怎样？

解：总和为 0.8。若随机数落在 0.8 到 1 之间，没有候选被选中，采样失败或回退到其他逻辑。

## 3.6 其他策略

- 重复惩罚：降低已出现 token 的分数。
- beam search：保留多条候选路径，推理服务中较少使用。
- 贪心：直接取最大值，等价于 T = 0。

**例 3.9** 贪心与采样的区别？

解：贪心每次都取最大概率的 token，输出确定；采样按概率随机选择，输出多样。

## 3.7 Python 完整演示

```python
import numpy as np

def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

logits = np.array([2.0, 1.0, 0.5, 0.0])

for T in [0.5, 1.0, 2.0]:
    print(T, softmax(logits / T).round(3))

p = softmax(logits)
print("top-k", top_k(p, 2).round(3))
print("top-p", top_p(p, 0.9).round(3))
```

## 常见错误

- 裁剪后忘记归一化。
- 同时使用 top-k 与 top-p 时顺序不当。
- 把 temperature 当成概率阈值。
- 在 fp16 上直接 softmax，未减最大值导致溢出。
- 认为 temperature 会改变概率顺序。它只改变差距。

## 练习

<Quiz question="调高 temperature 会使输出更确定还是更随机？" :keywords="['随机']">

更随机。

</Quiz>

<Quiz question="probs=[0.5,0.3,0.15,0.05]，top-k=2 归一化后第一个是多少？" :keywords="['0.625']">

`0.5 / 0.8 = 0.625`。

</Quiz>

<Quiz question="top-k 与 top-p 的区别？">

top-k 固定保留前 k 个；top-p 按累积概率截断，数量随分布变化。

</Quiz>

<Quiz question="为什么裁剪后必须归一化？">

剩余概率之和小于 1，不归一化会导致采样错误。

</Quiz>

<Choice
  question="T → 0 时，采样等价于？"
  :options="['均匀采样', '取最大值', '随机打乱', 'top-p']"
  :answer="1"
  explain="分布趋于 one-hot，只剩最大项。"
/>

<Choice
  question="softmax 前为什么要减最大值？"
  :options="['提高精度', '防止指数溢出', '减少计算', '改变分布']"
  :answer="1"
  explain="减最大值后最大项为 1，不会溢出。"
/>

<CodeRunner
  title="实现 top-k 并归一化"
  :height="240"
  expected="[0.625 0.375 0.    0.   ]"
  hint="排序取前 k，其余置零，再除以总和"
  code="import numpy as np&#10;p = np.array([0.5, 0.3, 0.15, 0.05])&#10;k = 2&#10;idx = np.argsort(-p)[:k]&#10;out = np.zeros_like(p)&#10;out[idx] = p[idx]&#10;print((out / out.sum()).round(3))"
/>

## 下一节

→ [4. 性能模型](/inference/roofline)
