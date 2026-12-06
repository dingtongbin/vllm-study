# 2. KV Cache 与 PagedAttention

## 学习目标

- 推导 KV cache 的显存公式并计算实例。
- 说明 GQA 对 KV cache 的影响。
- 说明 PagedAttention 的块表结构。
- 说明前缀缓存的条件与收益。

## 2.1 为什么缓存

Decode 时历史 token 的键和值不会改变。如果不缓存，每生成一个 token 都要重算全部历史。

**定义 2.1** 缓存每一层、每个位置的键与值，称为 KV cache。

代价是显存。序列越长、批次越大，占用越高。

## 2.2 显存公式

**性质 2.1**

```
字节数 = 2 × L × H_kv × d_head × bytes × seq_len × batch
```

| 符号 | 含义 |
|---|---|
| 2 | 键与值各一份 |
| L | 层数 |
| H_kv | KV 头数 |
| d_head | 每个头的维度 |
| bytes | 每个元素字节数 |

**例 2.1** LLaMA-2 7B：`L=32`、`H_kv=32`、`d_head=128`、fp16、`seq=4096`、batch=1。

解：

```
2 × 32 × 32 × 128 × 2 × 4096
= 2.15 × 10^9 字节
≈ 2.15 GB
```

**例 2.2** 同一模型，`seq=8192`、`batch=4`。

解：序列与批次各翻倍，占用 4 倍，约 8.6 GB。

## 2.3 GQA 的影响

**例 2.3** LLaMA-2 70B：`L=80`、`H_kv=8`、`d_head=128`、`seq=4096`。

解：

```
2 × 80 × 8 × 128 × 2 × 4096 ≈ 1.34 GB
```

若使用 MHA（`H_kv=64`），约 10.7 GB，相差 8 倍。

**性质 2.2** KV cache 与 `H_kv` 成正比。GQA 减少 KV 头数，从而减少缓存。

## 2.4 PagedAttention

为每个请求预留一整块连续显存，长度不确定会造成浪费或不足。

PagedAttention 把 KV cache 切成固定大小的块，通常 16 个 token，按需分配，用块表记录映射。

**定义 2.2** 块表记录逻辑块编号到物理块编号的对应关系。

**例 2.4** 序列 35 个 token，块大小 16。

解：`ceil(35/16) = 3` 块。

```
逻辑块 0 → 物理块 7（t0..t15）
逻辑块 1 → 物理块 3（t16..t31）
逻辑块 2 → 物理块 9（t32..t35）
```

只有最后一块有剩余空间，最多浪费 15 个位置。

**例 2.5** 块大小改为 8，需要几块？

解：`ceil(35/8) = 5` 块，最后一块剩 5 个位置。

块越小浪费越少，但块表更长、索引开销更大。

## 2.5 前缀缓存

多个请求共享相同前缀时，前缀部分的 KV 只算一次。

**性质 2.3** 前缀缓存生效需要前缀完全相同，且按块对齐。最后一个不完整的块通常不共享。

**例 2.6** 两个请求共享 128 token 的系统提示词，块大小 16。

解：共享 `128/16 = 8` 个块。这部分 KV 只计算一次，两个请求的块表指向同一批物理块。

**性质 2.4** 即使全部命中，最后一个 token 仍要重算，因为需要它的 logits 来采样。

## 2.6 写时复制

并行采样或 beam search 时，多个分支共享同一前缀。某个分支写入新 token 时，不能直接修改共享块，而是复制一份再写。

**定义 2.3** 这种在写入时才复制的方式称为写时复制。引用计数为 1 时可直接写，大于 1 时先复制。

## 2.7 Python 演示

```python
import math

def blocks_needed(seq_len, block_size=16):
    return math.ceil(seq_len / block_size)

print(blocks_needed(35))     # 3
print(blocks_needed(4096))   # 256
```

计算显存：

```python
def kv_gb(layers, kv_heads, head_dim, seq, batch, bpe=2):
    return 2 * layers * kv_heads * head_dim * bpe * seq * batch / 1e9

print(f"{kv_gb(32, 32, 128, 4096, 1):.2f} GB")   # 2.15 GB
```

## 常见错误

- 用查询头数代替 KV 头数，GQA 下高估数倍。
- 忘记乘 2。
- 只按单请求估算，忽略并发。
- 认为前缀缓存无条件生效。
- 认为块必须物理连续。

## 练习

<Quiz question="写出 KV cache 的显存公式。">

`2 × L × H_kv × d_head × bytes × seq_len × batch`。

</Quiz>

<Quiz question="序列 35 token、块大小 16，需要几块？" :keywords="['3']">

`ceil(35/16) = 3`。

</Quiz>

<Quiz question="GQA 为什么能减少 KV cache？">

减少 KV 头数，多个查询头共享一组键值。

</Quiz>

<Quiz question="前缀缓存生效的两个条件？">

前缀完全相同，且按块对齐。

</Quiz>

<Choice
  question="PagedAttention 的主要收益是？"
  :options="['提高计算速度', '减少显存浪费与碎片', '减少参数量', '提高精度']"
  :answer="1"
  explain="按块分配，按需增长，支持共享。"
/>

<Choice
  question="写时复制在什么情况下触发？"
  :options="['引用计数为 1', '引用计数大于 1', '块为空', '块已满']"
  :answer="1"
  explain="共享块被写入前必须复制。"
/>

<CodeRunner
  title="计算 KV cache 占用"
  :height="200"
  expected="2.15 GB"
  hint="2 × 层数 × kv头数 × head_dim × 字节 × 序列 × batch / 1e9"
  code="L, H, D = 32, 32, 128&#10;seq, batch, bpe = 4096, 1, 2&#10;print(f'{2 * L * H * D * bpe * seq * batch / 1e9:.2f} GB')"
/>

## 下一节

→ [3. 采样策略](/inference/sampling)
