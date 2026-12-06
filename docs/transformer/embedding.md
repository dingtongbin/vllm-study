# 1. Token 与 Embedding

## 学习目标

- 说明文本如何变成 token id，再变成向量。
- 计算 Embedding 的参数量与显存占用。
- 理解查表操作的计算特点。
- 说明权重共享的含义。

## 1.1 从文本到 id

模型不直接处理文字。文本先由分词器切成 token，每个 token 对应词表中的一个整数 id。

```
"你好世界" → ["你", "好", "世界"] → [1024, 2048, 30001]
```

词表大小记作 `V`。LLaMA-2 的 `V = 32000`，Qwen 的词表更大。

**定义 1.1** 分词器把字符串映射为整数序列，逆过程把 id 序列还原为字符串。

## 1.2 从 id 到向量

id 本身没有大小意义。模型需要的是连续向量，因此用一张查找表把每个 id 映射为 `D` 维向量。

**定义 1.2** Embedding 是一个形状为 `(V, D)` 的矩阵。第 i 行是 id 为 i 的 token 的向量。

```
token id → 查表 → D 维向量
```

**例 1.1** 词表 6、维度 4 的玩具例子。

```python
import numpy as np

V, D = 6, 4
embed = np.array([
    [ 0.1,  0.2, -0.1,  0.0],
    [ 0.3, -0.2,  0.4,  0.1],
    [-0.1,  0.0,  0.2, -0.3],
    [ 0.5,  0.1, -0.4,  0.2],
    [-0.2,  0.3,  0.0,  0.1],
    [ 0.0, -0.1,  0.3,  0.4],
])

ids = np.array([2, 0, 5])
x = embed[ids]
print(x.shape)      # (3, 4)
print(x[0])         # embed 的第 2 行
```

`embed[ids]` 按 id 取行，得到 `(3, 4)`。序列长度是 3，每个 token 是 4 维。

## 1.3 参数量与显存

**性质 1.1** Embedding 的参数量为 `V × D`。

**例 1.2** `V = 32000`、`D = 4096` 时，参数量是多少？

解：

```
32000 × 4096 = 131,072,000 ≈ 1.31 × 10^8
```

约 1.31 亿参数。用 fp16 存储需要 `1.31e8 × 2 ≈ 262 MB`。

**例 1.3** 一个批次 `(4, 128)` 的 id，Embedding 输出的形状与字节数？

解：输出 `(4, 128, 4096)`，元素数 `4 × 128 × 4096 = 2,097,152`，fp16 占 `4,194,304` 字节，约 4 MB。

## 1.4 计算特点

查表没有浮点运算，只是一次按索引的随机访存。

**定义 1.3** 随机访存的性能取决于数据是否在缓存中。词表很大时，每次查表都可能是一次显存读取。

因此在推理中，Embedding 属于访存操作，不是计算操作。它的耗时与词表大小、缓存命中率有关。

**例 1.4** 为什么 Embedding 不适合用矩阵乘法实现？

解：用 one-hot 向量乘 Embedding 矩阵在数学上等价，但 one-hot 中绝大多数是 0，会做大量无效的乘加。直接按索引取行是 O(D)，矩阵乘是 O(V×D)。

## 1.5 权重共享

部分模型让 Embedding 与输出层 `lm_head` 共用同一个矩阵。

**定义 1.4** 权重共享指 `lm_head.weight` 与 `embed_tokens.weight` 是同一块参数。

好处是省下 `V × D` 个参数。是否共享由配置决定，例如 `tie_word_embeddings`。GPT-2 等模型共享；LLaMA 默认 `tie_word_embeddings=False`，`lm_head` 与 `embed_tokens` 是两份独立参数。读代码时先看配置，不要凭模型名假设。

**例 1.6** 看到 `_tied_weights_keys` 是否就表示已经共享？

解：不是。它只列出「如果开启共享，哪些键会被绑定」。是否真正共享仍取决于 `tie_word_embeddings`。

**例 1.5** 共享能省多少参数？

解：以 `V=32000`、`D=4096` 为例，省下 1.31 亿参数，fp16 约 262 MB。

## 1.6 Python 实现

```python
import numpy as np

class Embedding:
    def __init__(self, vocab_size, dim, seed=0):
        rng = np.random.default_rng(seed)
        self.weight = rng.standard_normal((vocab_size, dim)) * 0.02

    def __call__(self, ids):
        return self.weight[ids]

emb = Embedding(32000, 4096)
ids = np.array([[1, 2, 3], [4, 5, 6]])
print(emb(ids).shape)     # (2, 3, 4096)
```

输入可以是任意形状的整数数组，输出在最后增加一维 `D`。

## 常见错误

- 认为 id 可以直接参与运算。id 只是索引，没有数值意义。
- 混淆词表大小 `V` 与隐藏维度 `D`。
- 认为 Embedding 是计算密集型操作。它是访存型。
- 忽略权重共享，重复计算参数量。
- 用浮点数作为索引。索引必须是整数。

## 练习

<Quiz question="Embedding 的参数量如何计算？V=32000、D=4096 时约为多少？" :any-keywords="['1.31', '131072000', '1.31e8', '1.31亿']">

`V × D = 32000 × 4096 ≈ 1.31 × 10^8`，约 1.31 亿。

</Quiz>

<Quiz question="Embedding 查表在推理中属于哪类操作？" :keywords="['访存']">

随机访存，没有浮点运算。

</Quiz>

<Quiz question="权重共享能省下多少参数？">

省下 `V × D` 个参数，即输出层与 Embedding 共用一份。

</Quiz>

<Choice
  question="id 为 5 的 token 对应 Embedding 矩阵的哪一行？"
  :options="['第 4 行', '第 5 行', '第 6 行', '任意一行']"
  :answer="1"
  explain="id 从 0 开始，id=5 对应第 5 行（下标从 0 计）。"
/>

<Choice
  question="为什么不用 one-hot 乘矩阵实现查表？"
  :options="['精度不够', '会做大量无效乘加', '不支持批量', '会改变形状']"
  :answer="1"
  explain="one-hot 大部分是 0，矩阵乘浪费计算。"
/>

<CodeRunner
  title="实现一个 Embedding 查表"
  :height="200"
  expected="(2, 3, 4)"
  hint="用权重矩阵按 id 取行"
  code="import numpy as np&#10;V, D = 10, 4&#10;w = np.arange(V * D).reshape(V, D)&#10;ids = np.array([[1, 2, 3], [4, 5, 6]])&#10;print(w[ids].shape)"
/>

## 下一节

→ [2. 自注意力](/transformer/attention)
