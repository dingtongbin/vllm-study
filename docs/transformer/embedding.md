# 1. Token 与 Embedding

## 学习目标

- 说明文本如何变成 token id，再变成向量。
- 写出 Embedding 矩阵的形状，计算参数量与显存占用。
- 说明查表为什么是访存操作，而不是计算操作。
- 理解权重共享的含义，以及如何从配置判断是否共享。
- 说明 Embedding 在模型输入与输出两端的位置。

## 1.1 从文本到 id

模型不直接处理文字。文本先由分词器切成 token，每个 token 对应词表中的一个整数 id。

```
"你好世界" → ["你", "好", "世界"] → [1024, 2048, 30001]
```

分词器通常使用子词算法，例如 BPE。一个词可能被切成多个 token，一个汉字也可能对应一个或多个 token，具体取决于分词器的词表。

词表大小记作 `V`。不同模型的词表差别很大：

| 模型 | 词表大小 |
|---|---|
| LLaMA-2 | 32000 |
| LLaMA-3 | 128256 |
| Qwen2 | 151936 |

**定义 1.1** 分词器把字符串映射为整数序列，逆过程把 id 序列还原为字符串。

除普通 token 外，词表还包含特殊 token，例如句子开始、句子结束、填充、工具调用标记。它们同样占用 id。

**例 1.1** 一句话被切成 6 个 token，batch 为 2，输入 id 的形状是什么？

解：`(2, 6)`。如果两条序列长度不同，需要 padding 到同一长度。

## 1.2 从 id 到向量

id 本身没有大小意义。id 为 5 的 token 不比 id 为 3 的 token「更大」。模型需要的是连续向量，因此用一张查找表把每个 id 映射为 `D` 维向量。

**定义 1.2** Embedding 是一个形状为 `(V, D)` 的矩阵。第 i 行是 id 为 i 的 token 的向量。

```
token id → 查表 → D 维向量
```

**例 1.2** 词表 6、维度 4 的玩具例子。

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

带 batch 时，输入 `(B, T)` 的 id 得到输出 `(B, T, D)`。最后一维永远是隐藏维度。

## 1.3 参数量与显存

**性质 1.1** Embedding 的参数量为 `V × D`。

**例 1.3** `V = 32000`、`D = 4096` 时，参数量是多少？

解：

```
32000 × 4096 = 131,072,000 ≈ 1.31 × 10^8
```

约 1.31 亿参数。用 fp16 存储需要 `1.31e8 × 2 ≈ 262 MB`。

**例 1.4** `V = 128256`、`D = 4096`，fp16 占多少？

解：

```
128256 × 4096 × 2 = 1,050,673,152 字节 ≈ 1.05 GB
```

词表扩大 4 倍，Embedding 的显存也接近 4 倍。词表不是免费的。

**例 1.5** 一个批次 `(4, 128)` 的 id，Embedding 输出的形状与字节数？

解：输出 `(4, 128, 4096)`，元素数 `4 × 128 × 4096 = 2,097,152`，fp16 占 `4,194,304` 字节，约 4 MB。

注意区分两个量：

- Embedding 矩阵本身的参数量是 `V × D`，与 batch 无关。
- 每次前向输出的激活是 `B × T × D`，与 batch 有关。

## 1.4 计算特点

查表没有浮点运算，只是一次按索引的随机访存。

**定义 1.3** 随机访存的性能取决于数据是否在缓存中。词表很大时，每次查表都可能是一次显存读取。

因此在推理中，Embedding 属于访存操作，不是计算操作。它的耗时与词表大小、缓存命中率有关。

**例 1.6** 为什么 Embedding 不适合用矩阵乘法实现？

解：用 one-hot 向量乘 Embedding 矩阵在数学上等价，但 one-hot 中绝大多数是 0，会做大量无效的乘加。直接按索引取行是 `O(D)`，矩阵乘是 `O(V×D)`。

```
查表：读取 D 个元素
one-hot 矩阵乘：V×D 次乘加，绝大多数乘 0
```

**例 1.7** 一个 token 的 Embedding 是 4096 维 fp16，读取需要多少字节？

解：`4096 × 2 = 8192` 字节，约 8 KB。一个 batch 有 `B × T` 个 token，读取量按这个数乘。

Embedding 的算术强度很低：读很多字节，只做很少的计算。这类操作受显存带宽限制，而不是受算力限制。

## 1.5 权重共享

部分模型让 Embedding 与输出层 `lm_head` 共用同一个矩阵。

**定义 1.4** 权重共享指 `lm_head.weight` 与 `embed_tokens.weight` 是同一块参数。

`lm_head` 把隐藏状态映射到词表大小：

```
logits = hidden_states @ lm_head.weight.T
```

形状从 `(B, T, D)` 变成 `(B, T, V)`。

好处是省下 `V × D` 个参数。是否共享由配置决定，例如 `tie_word_embeddings`。GPT-2 等模型共享；LLaMA 默认 `tie_word_embeddings=False`，`lm_head` 与 `embed_tokens` 是两份独立参数。读代码时先看配置，不要凭模型名假设。

**例 1.8** 看到 `_tied_weights_keys` 是否就表示已经共享？

解：不是。它只列出「如果开启共享，哪些键会被绑定」。是否真正共享仍取决于 `tie_word_embeddings`。

**例 1.9** 共享能省多少参数？

解：以 `V=32000`、`D=4096` 为例，省下 1.31 亿参数，fp16 约 262 MB。

共享省的是参数与显存，不省输出层的计算。每次生成 token 仍然要算 `(B, T, D) @ (D, V)`。

## 1.6 在模型中的位置

Embedding 在模型最前面：

```
input_ids → embed_tokens → hidden_states → Transformer 层
```

输出层在最后：

```
hidden_states → lm_head → logits → softmax / 采样
```

prefill 阶段一次处理整段 prompt，输入 `(B, T, D)`。decode 阶段每次只处理一个新 token，输入 `(B, 1, D)`，但 `lm_head` 仍要对整个词表算一次。

**例 1.10** `B=1`、`T=1`、`D=4096`、`V=32000`，`lm_head` 一次前向多少乘加？

解：`1 × 1 × 4096 × 32000 ≈ 1.31 × 10^8` 次乘加。每个生成 token 都要做一次，词表越大越贵。

## 1.7 Python 实现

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

`self.weight[ids]` 等价于 `np.take(self.weight, ids, axis=0)`。后者在有些实现里更明确地表达「按索引取行」。

## 常见错误

- 认为 id 可以直接参与运算。id 只是索引，没有数值意义。
- 混淆词表大小 `V` 与隐藏维度 `D`。
- 认为 Embedding 是计算密集型操作。它是访存型。
- 把 Embedding 的参数量与每次前向的激活量混为一谈。
- 忽略权重共享，重复计算参数量。
- 看到 `_tied_weights_keys` 就认为一定共享。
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

<Quiz question="V=128256、D=4096，fp16 的 Embedding 约多少 GB？">

`128256 × 4096 × 2 ≈ 1.05 GB`。

</Quiz>

<Quiz question="LLaMA 默认是否共享 Embedding 与 lm_head？">

默认不共享，`tie_word_embeddings=False`。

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

<Choice
  question="Embedding 的参数量由什么决定？"
  :options="['batch 与序列长度', '词表大小与隐藏维度', '层数', '头数']"
  :answer="1"
  explain="矩阵形状是 (V, D)，与 batch、序列长度无关。"
/>

<Choice
  question="权重共享主要省下什么？"
  :options="['输出层的计算', 'Embedding 的参数', '注意力显存', '词表大小']"
  :answer="1"
  explain="共享的是同一块参数矩阵，省参数与显存，不省前向计算。"
/>

<CodeRunner
  title="实现一个 Embedding 查表"
  :height="200"
  expected="(2, 3, 4)"
  hint="用权重矩阵按 id 取行"
  code="import numpy as np&#10;V, D = 10, 4&#10;w = np.arange(V * D).reshape(V, D)&#10;ids = np.array([[1, 2, 3], [4, 5, 6]])&#10;print(w[ids].shape)"
/>

<CodeRunner
  title="计算 Embedding 的字节数"
  :height="200"
  expected="262144000"
  hint="V × D × 2"
  code="V, D = 32000, 4096&#10;print(V * D * 2)"
/>

## 下一节

→ [2. 自注意力](/transformer/attention)
