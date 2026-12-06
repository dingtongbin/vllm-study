# 6. GQA 与 MoE

## 学习目标

- 区分 MHA、MQA、GQA、MLA 四种注意力变体。
- 推导 KV cache 的字节数，计算 GQA 的节省倍数。
- 说明 `repeat_kv` 的作用与实现。
- 说明 MoE 的路由、top-k、负载均衡与工程难点。
- 区分 MoE 的参数量、激活计算量与显存占用。

## 6.1 四种注意力变体

| 变体 | KV 头数 | KV cache | 代表模型 |
|---|---|---|---|
| MHA | 等于查询头数 | 最大 | GPT-3 |
| MQA | 1 | 最小 | PaLM |
| GQA | 介于两者之间 | 中等 | LLaMA-2 70B、LLaMA-3、Qwen2 |
| MLA | 压缩为低秩潜变量 | 很小 | DeepSeek |

**定义 6.1** GQA 中查询头数为 `h`，KV 头数为 `g`，且 `g < h`。每 `h/g` 个查询头共享一组 KV。

**例 6.1** LLaMA-2 70B 的 `h = 64`、`g = 8`，每个 KV 头被几个查询头共享？

解：`64 / 8 = 8`。

MHA 的每个查询头都有独立的 K、V；MQA 所有查询头共享一组 K、V；GQA 在两者之间折中。

**例 6.2** 为什么 MQA 能省显存，但可能损失效果？

解：所有查询头共享同一组 K、V，KV cache 最小，但不同查询头无法再拥有各自的键值表示，表达能力下降。

GQA 保留少量 KV 头，让模型在显存与效果之间取平衡。

## 6.2 KV cache 公式

**性质 6.1** KV cache 的字节数为

```
2 × L × B × S × g × d_head × bytes
```

符号含义：

| 符号 | 含义 |
|---|---|
| `2` | 键和值各一份 |
| `L` | 层数 |
| `B` | batch |
| `S` | 序列长度 |
| `g` | KV 头数 |
| `d_head` | 每个头的维度 |
| `bytes` | 每个元素的字节数，fp16 为 2 |

**例 6.3** LLaMA-2 70B：`L = 80`、`g = 8`、`d_head = 128`、fp16、`S = 4096`、`B = 1`。

解：

```
2 × 80 × 1 × 4096 × 8 × 128 × 2
= 1.34 × 10^9 字节
≈ 1.34 GB
```

**例 6.4** 若改用 MHA，`g = 64`，占用是多少？

解：头数变为 8 倍，占用约 `10.7 GB`。GQA 省下 8 倍。

**例 6.5** batch 从 1 增到 8，GQA 的 KV cache 是多少？

解：`1.34 × 8 ≈ 10.7 GB`。KV cache 随 batch 线性增长。

这就是长上下文、高并发推理吃显存的原因：序列长度与 batch 都会线性放大 KV cache。

## 6.3 GQA 的实现

GQA 中 KV 头数少于查询头数。计算注意力前，需要把 KV 头扩展到与查询头数一致。

**定义 6.2** `repeat_kv` 把 `(B, g, T, d)` 扩展为 `(B, h, T, d)`，每个 KV 头重复 `h/g` 次。

```python
import numpy as np

B, g, T, d = 2, 2, 5, 4
n_rep = 4
kv = np.random.randn(B, g, T, d)

expanded = kv[:, :, None, :, :].repeat(n_rep, axis=2)
expanded = expanded.reshape(B, g * n_rep, T, d)
print(expanded.shape)   # (2, 8, 5, 4)
```

**例 6.6** `g = 8`、`h = 32` 时，重复次数是多少？

解：`32 / 8 = 4`。

**例 6.7** `repeat_kv` 会复制数据吗？

解：`expand` 只改变步长，不复制；`reshape` 之后如果需要连续内存，可能触发一次复制。扩展后的张量逻辑上是 `(B, h, T, d)`，但物理上可以共享同一份 KV。

高性能实现通常不真正复制 KV，而是在注意力 kernel 里按 `head // n_rep` 索引到对应的 KV 头。这样既保持 GQA 的显存优势，又避免扩展带来的带宽开销。

## 6.4 MLA 简述

MLA 不直接缓存完整的 K、V，而是缓存一个低秩潜变量，再在需要时投影出 K、V。

好处是 KV cache 更小，长上下文更有优势。代价是实现复杂，投影与缓存布局都不同于 MHA/GQA，推理框架需要专门支持。

**例 6.8** 为什么 MLA 的 cache 不能直接套用 GQA 公式？

解：MLA 缓存的不是每个头的完整 K、V，而是压缩后的潜变量，维度与布局都不同，必须按它的定义单独计算。

## 6.5 MoE

**定义 6.3** MoE 把前馈网络替换为多个「专家」，每个 token 只激活其中 top-k 个。

```
路由：为每个 token 计算 N 个分数，选出 top-k
输出：被选中专家的输出的加权和
```

**例 6.9** 8 个专家、top-k = 2，每个 token 使用几个专家？

解：2 个。参数量按 8 个计算，计算量按 2 个计算。

**例 6.10** 总参数 100B、每 token 激活 2/8 的专家，等效计算量约多少？

解：计算量约相当于 `100B × 2/8 = 25B` 参数的稠密模型，但显存仍需容纳全部 100B。

这里说的是专家部分的近似。注意力层、Embedding、共享层仍然始终激活，实际等效参数量会高于 25B。

**例 6.11** 为什么 MoE 推理对批处理不友好？

解：同一批中的 token 可能被路由到不同专家，每个专家只处理一部分 token，矩阵乘的规模变小，设备利用率下降。

## 6.6 路由与负载均衡

**定义 6.4** 路由是给每个 token 打分的线性层，输出 N 个分数，softmax 后取 top-k。

**性质 6.2** 路由容易不均衡：少数专家被大量 token 选中，其余专家空闲。

常见缓解方法：

- 容量因子：限制每个专家最多处理的 token 数。
- 辅助损失：训练时惩罚不均衡。
- 动态路由：根据负载调整。

**例 6.12** 8 个专家，容量因子 1.25，平均每个专家分到多少 token 容量？

解：如果一批有 `T` 个 token、top-k=2，总共有 `2T` 次专家分配。平均每个专家 `2T/8 = T/4`，容量因子 1.25 后约为 `1.25 × T/4`。

超过容量的 token 可能被丢弃或走残差路径，具体取决于实现。

## 6.7 工程难点

| 难点 | 原因 |
|---|---|
| 负载不均衡 | 路由分数集中 |
| 通信开销 | 专家分布在多设备，需要 all-to-all |
| 显存 | 全部专家权重都要驻留 |
| 批处理 | 不同 token 去不同专家，难以统一 |

**例 6.13** 专家并行为什么需要 all-to-all？

解：token 原本按 batch 分布在各设备上，路由后要发送到持有目标专家的设备，计算完再发回。这个交换是 all-to-all 通信。

**例 6.14** MoE 减少了什么，没减少什么？

解：减少每个 token 的专家计算量；没有减少专家总参数量，也没有减少全部专家的显存占用。

## 6.8 Python 演示

```python
import numpy as np

def moe_forward(x, experts, gate, top_k=2):
    scores = x @ gate                       # (T, N)
    probs = np.exp(scores - scores.max(-1, keepdims=True))
    probs = probs / probs.sum(-1, keepdims=True)

    out = np.zeros_like(x)
    for t in range(x.shape[0]):
        idx = np.argsort(-probs[t])[:top_k]
        w = probs[t, idx]
        w = w / w.sum()
        for i, wi in zip(idx, w):
            out[t] += wi * experts[i](x[t:t+1])[0]
    return out
```

这里对选中的 top-k 权重重新归一化，使权重和为 1。有些实现不归一化，直接使用原始 softmax 概率；读代码时要确认属于哪一种。

**例 6.15** 如果 top-k=2，两个权重是 `[0.6, 0.2]`，归一化后是多少？

解：和为 0.8，归一化后 `[0.75, 0.25]`。

## 常见错误

- 用查询头数计算 KV cache，GQA 下高估数倍。
- 忘记乘 2（键和值各一份）。
- 把 `repeat_kv` 的重复次数算成 `g/h`。应为 `h/g`。
- 认为 MoE 减少了显存。它只减少计算量。
- 认为 MoE 的等效参数量等于总参数乘激活比例，忽略共享层。
- 忽略专家负载不均衡。
- 把 MLA 的 cache 当成 GQA 的 cache 计算。

## 练习

<Quiz question="LLaMA-2 70B 的 h=64、g=8，每个 KV 头被几个查询头共享？" :keywords="['8']">

`64 / 8 = 8`。

</Quiz>

<Quiz question="GQA 主要节省了什么？" :keywords="['kv']">

节省 KV cache 显存。

</Quiz>

<Quiz question="repeat_kv 的重复次数怎么算？" :keywords="['h/g', 'h', 'g']">

`h / g`，即查询头数除以 KV 头数。

</Quiz>

<Quiz question="MoE 中 top-k=2、共 8 个专家，每个 token 使用几个专家？" :keywords="['2']">

2 个。

</Quiz>

<Quiz question="KV cache 公式里的 2 表示什么？">

键和值各一份。

</Quiz>

<Quiz question="batch 从 1 增到 8，KV cache 会怎样？">

线性增长 8 倍。

</Quiz>

<Choice
  question="MoE 减少了什么？"
  :options="['显存', '每 token 的计算量', '参数量', '通信量']"
  :answer="1"
  explain="参数量不变，每 token 只计算被选中的专家。"
/>

<Choice
  question="GQA 中 k_proj 的输出维度由什么决定？"
  :options="['num_attention_heads', 'num_key_value_heads', 'hidden_size', 'head_dim']"
  :answer="1"
  explain="KV 头数由 num_key_value_heads 决定。"
/>

<Choice
  question="repeat_kv 中 expand 的作用是？"
  :options="['复制数据', '改变步长，逻辑扩展', '改变 dtype', '转置']"
  :answer="1"
  explain="expand 不复制，按步长 0 重复读取。"
/>

<Choice
  question="MoE 的 all-to-all 通信发生在什么时候？"
  :options="['Embedding 之后', 'token 路由到专家与结果返回时', 'softmax 之后', '输出层']"
  :answer="1"
  explain="token 要发送到持有目标专家的设备，计算完再发回。"
/>

<CodeRunner
  title="计算 LLaMA-2 70B 的 KV cache"
  :height="220"
  expected="1342177280"
  hint="2 × L × B × S × g × d × 2"
  code="L, B, S, g, d = 80, 1, 4096, 8, 128&#10;print(2 * L * B * S * g * d * 2)"
/>

<CodeRunner
  title="实现 repeat_kv"
  :height="200"
  expected="(2, 8, 5, 4)"
  hint="先增加一维再重复，最后 reshape"
  code="import numpy as np&#10;B, g, T, d = 2, 2, 5, 4&#10;n_rep = 4&#10;kv = np.random.randn(B, g, T, d)&#10;out = kv[:, :, None, :, :].repeat(n_rep, axis=2).reshape(B, g * n_rep, T, d)&#10;print(out.shape)"
/>

## 下一节

→ [7. Llama 源码（上）](/transformer/llama-1)
