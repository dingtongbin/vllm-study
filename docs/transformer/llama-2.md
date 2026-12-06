# 8. Llama 源码（下）

## 学习目标

- 逐行理解 `LlamaAttention` 的投影、旋转、缓存与输出。
- 理解 `repeat_kv` 与 GQA。
- 理解 `LlamaDecoderLayer` 的 Pre-Norm 与残差。
- 理解 `LlamaModel` 与 `LlamaForCausalLM` 的职责划分。

## 8.1 LlamaAttention 的构造

```python
self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
self.scaling = self.head_dim ** -0.5

hidden_size = config.hidden_size
num_attention_heads = config.num_attention_heads
num_key_value_heads = config.num_key_value_heads
head_dim = self.head_dim

self.q_proj = nn.Linear(hidden_size, num_attention_heads * head_dim, bias=config.attention_bias)
self.k_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=config.attention_bias)
self.v_proj = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=config.attention_bias)
self.o_proj = nn.Linear(num_attention_heads * head_dim, hidden_size, bias=config.attention_bias)
```

关键点：`k_proj` 与 `v_proj` 的输出维度由 `num_key_value_heads` 决定，不是 `num_attention_heads`。这就是 GQA。

LLaMA 默认 `attention_bias=False`，所以通常看不到偏置项。`self.scaling` 在构造时算好，前向时直接传给注意力接口。

`num_key_value_groups = num_attention_heads // num_key_value_heads`，表示每个 KV 头被多少个查询头共享。

**例 8.1** `h = 32`、`g = 8`、`head_dim = 128`，写出四个投影的输出维度。

解：

```
q_proj：32 × 128 = 4096
k_proj：8 × 128 = 1024
v_proj：8 × 128 = 1024
o_proj：输入 4096，输出 hidden
```

## 8.2 前向

```python
query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

cos, sin = position_embeddings
query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

if cache is not None:
    key_states, value_states = cache.update(key_states, value_states, self.layer_idx)

attn_output, attn_weights = attention_interface(...)

attn_output = attn_output.reshape(*input_shape, -1).contiguous()
attn_output = self.o_proj(attn_output)
```

形状变化：

```
hidden_states        (B, T, H)
q_proj 输出          (B, T, h * d)
view + transpose     (B, h, T, d)
k/v                  (B, g, T, d)
apply_rotary         形状不变
cache.update         序列维变为 past + T
attention 内部输出   (B, h, T, d)
attention 接口之后   (B, T, h, d)
reshape              (B, T, h * d)
o_proj               (B, T, H)
```

`attention_interface` 内部已经做了 `transpose(1, 2)`，所以外面直接 `reshape`。如果自己实现注意力，不要漏掉这一步，否则会把头维和序列维混在一起。

**例 8.2** 为什么 k/v 转置后头数是 `g` 而不是 `h`？

解：`k_proj` 的输出是 `(B, T, g*d)`，`view` 成 `(B, T, g, d)`，转置后 `(B, g, T, d)`。

## 8.3 repeat_kv

```python
def repeat_kv(hidden_states, n_rep):
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
```

把 `(B, g, T, d)` 扩展为 `(B, h, T, d)`。`expand` 不复制数据，`reshape` 时才可能复制。

**例 8.3** `g=8`、`n_rep=4`，输出第二维是多少？

解：`8 × 4 = 32`。

## 8.4 LlamaDecoderLayer

```python
residual = hidden_states
hidden_states = self.input_layernorm(hidden_states)
hidden_states, _ = self.self_attn(...)
hidden_states = residual + hidden_states

residual = hidden_states
hidden_states = self.post_attention_layernorm(hidden_states)
hidden_states = self.mlp(hidden_states)
hidden_states = residual + hidden_states
```

Pre-Norm 结构：先归一化，再进子层，最后加残差。两个子层各一次。

## 8.5 LlamaModel

```python
inputs_embeds = self.embed_tokens(input_ids)

if position_ids is None:
    past_seen_tokens = cache.get_seq_length() if cache is not None else 0
    position_ids = torch.arange(inputs_embeds.shape[1], device=...) + past_seen_tokens
    position_ids = position_ids.unsqueeze(0)

causal_mask = create_causal_mask(...)

hidden_states = inputs_embeds
position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

for decoder_layer in self.layers:
    hidden_states = decoder_layer(...)

hidden_states = self.norm(hidden_states)
```

要点：

1. `position_ids` 加上 `past_seen_tokens`。decode 时缓存中已有若干 token，新 token 的位置必须接着排。
2. 因果掩码只创建一次，所有层共用。
3. cos/sin 只计算一次。
4. 最后一层之后还有一次 RMSNorm。

**例 8.4** 缓存已有 10 个 token，本步输入 1 个 token，position_ids 是多少？

解：`[10]`。不加上偏移会得到 `[0]`，位置错误。

## 8.6 LlamaForCausalLM

```python
outputs = self.model(...)
hidden_states = outputs.last_hidden_state
hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
logits = self.lm_head(hidden_states)

loss = None
if labels is not None:
    loss = self.loss_function(logits=logits, labels=labels, vocab_size=...)
```

`lm_head` 把隐藏状态映射到词表大小。`logits_to_keep` 用于推理时只计算最后一个 token 的 logits，避免对整个序列做词表投影。

`_tied_weights_keys` 只声明「若开启权重共享，哪些键绑定到哪些键」，它本身不改变参数是否共享。LLaMA 默认 `tie_word_embeddings=False`，所以 `lm_head` 与 `embed_tokens` 是两份独立参数。

**例 8.5** 序列长 100、词表 32000、hidden 4096，只算最后一个 token 能省多少？

解：原本要算 `100 × 32000 × 4096`，只算 1 个 token 后变为 `1 × 32000 × 4096`，省 99%。

## 8.7 常见错误

- 用 `h` 而不是 `g` 计算 k/v 的形状。
- 转置顺序写错，得到 `(B, T, h, d)`。
- 忘记 `past_seen_tokens`。
- 认为 `expand` 会复制数据。
- 推理时对整段序列计算 logits。

## 练习

<Quiz question="k_proj 的输出维度由哪个配置决定？" :keywords="['num_key_value_heads']">

由 `num_key_value_heads` 决定。

</Quiz>

<Quiz question="decode 时 position_ids 为什么要加 past_seen_tokens？">

缓存中已有若干 token，新 token 的位置必须接在后面。

</Quiz>

<Quiz question="repeat_kv 把 (B, g, T, d) 扩展成什么？" :keywords="['(b,h,t,d)', 'h']">

扩展成 `(B, h, T, d)`，其中 `h = g × n_rep`。

</Quiz>

<Choice
  question="LlamaDecoderLayer 的结构是？"
  :options="['Post-Norm', 'Pre-Norm + 残差', '只有注意力', '只有 FFN']"
  :answer="1"
  explain="先归一化再进子层，最后加残差。"
/>

<Choice
  question="logits_to_keep 的作用是？"
  :options="['减少层数', '只计算部分 token 的 logits', '减少词表', '压缩权重']"
  :answer="1"
  explain="推理时只保留最后一个 token 的 logits，节省输出层计算。"
/>

<CodeRunner
  title="验证 k_proj 的形状"
  :height="200"
  expected="(2, 8, 5, 128)"
  hint="先 reshape 成 (B,T,g,d)，再转置成 (B,g,T,d)"
  code="import numpy as np&#10;B, T, g, d = 2, 5, 8, 128&#10;k = np.zeros((B, T, g * d))&#10;print(k.reshape(B, T, g, d).transpose(0, 2, 1, 3).shape)"
/>

## 下一部分

→ [vLLM](/vllm/architecture)
