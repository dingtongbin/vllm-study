# 6. GQA 与 MoE

## 学习目标

- 区分 MHA、MQA、GQA、MLA 四种注意力变体。
- 计算 GQA 的 KV cache 与节省倍数。
- 说明 `repeat_kv` 的作用。
- 说明 MoE 的结构、路由与工程难点。

## 6.1 四种变体

| 变体 | KV 头数 | KV cache | 代表模型 |
|---|---|---|---|
| MHA | 等于查询头数 | 最大 | GPT-3 |
| MQA | 1 | 最小 | PaLM |
| GQA | 介于两者之间 | 中等 | LLaMA-2 70B、LLaMA-3、Qwen |
| MLA | 压缩为低秩潜变量 | 很小 | DeepSeek |

**定义 6.1** GQA 中查询头数为 `h`，KV 头数为 `g`，且 `g < h`。每 `h/g` 个查询头共享一组 KV。

**例 6.1** LLaMA-2 70B 的 `h = 64`、`g = 8`，每个 KV 头被几个查询头共享？

解：`64 / 8 = 8`。

## 6.2 KV cache 公式

**性质 6.1** KV cache 的字节数为

```
2 × L × g × d_head × bytes × seq_len × batch
```

其中 `2` 表示键和值各一份，`L` 是层数，`g` 是 KV 头数。

**例 6.2** LLaMA-2 70B：`L = 80`、`g = 8`、`d_head = 128`、fp16、`seq_len = 4096`、batch = 1。

解：

```
2 × 80 × 8 × 128 × 2 × 4096
= 1.34 × 10^9 字节
≈ 1.34 GB
```

**例 6.3** 若改用 MHA，`g = 64`，占用是多少？

解：头数变为 8 倍，占用约 `10.7 GB`。GQA 省下 8 倍。

## 6.3 repeat_kv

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

**例 6.4** `g = 8`、`h = 32` 时，重复次数是多少？

解：`32 / 8 = 4`。

## 6.4 MoE

**定义 6.3** MoE 把前馈网络替换为多个「专家」，每个 token 只激活其中 top-k 个。

```
路由：为每个 token 计算 N 个分数，选出 top-k
输出：被选中专家的输出的加权和
```

**例 6.5** 8 个专家、top-k = 2，每个 token 使用几个专家？

解：2 个。参数量按 8 个计算，计算量按 2 个计算。

**例 6.6** 总参数 100B、每 token 激活 2/8 的专家，等效计算量约多少？

解：计算量约相当于 `100B × 2/8 = 25B` 参数的稠密模型，但显存仍需容纳全部 100B。

## 6.5 路由与负载均衡

**定义 6.4** 路由是给每个 token 打分的线性层，输出 N 个分数，softmax 后取 top-k。

**性质 6.2** 路由容易不均衡：少数专家被大量 token 选中，其余专家空闲。

常见缓解方法：

- 容量因子：限制每个专家最多处理的 token 数。
- 辅助损失：训练时惩罚不均衡。
- 动态路由：根据负载调整。

## 6.6 工程难点

| 难点 | 原因 |
|---|---|
| 负载不均衡 | 路由分数集中 |
| 通信开销 | 专家分布在多设备，需要 all-to-all |
| 显存 | 全部专家权重都要驻留 |
| 批处理 | 不同 token 去不同专家，难以统一 |

**例 6.7** 为什么 MoE 推理对批处理不友好？

解：同一批中的 token 可能被路由到不同专家，每个专家只处理一部分 token，矩阵乘的规模变小，设备利用率下降。

## 6.7 Python 演示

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

## 常见错误

- 用查询头数计算 KV cache，GQA 下高估数倍。
- 忘记乘 2（键和值各一份）。
- 把 `repeat_kv` 的重复次数算成 `g/h`。应为 `h/g`。
- 认为 MoE 减少了显存。它只减少计算量。
- 忽略专家负载不均衡。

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

<CodeRunner
  title="实现 repeat_kv"
  :height="200"
  expected="(2, 8, 5, 4)"
  hint="先增加一维再重复，最后 reshape"
  code="import numpy as np&#10;B, g, T, d = 2, 2, 5, 4&#10;n_rep = 4&#10;kv = np.random.randn(B, g, T, d)&#10;out = kv[:, :, None, :, :].repeat(n_rep, axis=2).reshape(B, g * n_rep, T, d)&#10;print(out.shape)"
/>

## 下一节

→ [7. Llama 源码（上）](/transformer/llama-1)
