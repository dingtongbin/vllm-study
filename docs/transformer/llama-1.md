# 7. Llama 源码（上）

## 学习目标

- 按正确顺序阅读 `modeling_llama.py`。
- 逐行理解 RMSNorm 的计算，说明为什么要转 fp32。
- 理解 RoPE 的逆频率、cos/sin 缓存、旋转与广播。
- 理解 SwiGLU 的三个投影与参数量。
- 能用小例子验证源码中的形状与数值。

## 7.1 阅读顺序

不要从头读到尾。先看 `LlamaModel.forward` 了解主流程，再进入子模块：

```
LlamaRMSNorm
LlamaRotaryEmbedding
LlamaMLP
LlamaAttention
LlamaDecoderLayer
LlamaModel
LlamaForCausalLM
```

本文对应 transformers 主分支的 `modeling_llama.py`。源码会随版本变化，读的时候以当前文件为准。

读源码时准备三样东西：

1. 一张纸，画形状。
2. 一个终端，打印 `shape`、`dtype`、`stride`。
3. 模型配置，确认 `hidden_size`、`num_attention_heads`、`num_key_value_heads`、`head_dim`。

**例 7.1** 配置里 `hidden_size=4096`、`num_attention_heads=32`、没有 `head_dim`，每个头多少维？

解：`4096 / 32 = 128`。源码用 `getattr(config, "head_dim", hidden_size // num_attention_heads)` 处理这两种情况。

## 7.2 RMSNorm

```python
class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)
```

数学公式：

```
RMSNorm(x) = x / sqrt(mean(x^2) + eps) * weight
```

逐行说明：

1. 记录输入类型，通常是 fp16 或 bf16。
2. 转为 fp32 计算，避免平方溢出、提高累加精度。
3. 沿最后一维求均方值。
4. `rsqrt(x) = 1/sqrt(x)`，除以均方根。
5. 乘可学习的缩放参数，再转回原类型。

与 LayerNorm 的区别：不减均值，因此计算量与访存量更少。`weight` 是可学习的逐通道缩放，初始化为 1。

**例 7.2** 输入 `[3, 4]`，eps = 0，weight = 1，输出是多少？

解：

```
均方 = (9 + 16) / 2 = 12.5
均方根 = √12.5 ≈ 3.536
输出 = [3/3.536, 4/3.536] ≈ [0.849, 1.131]
```

**例 7.3** 输入是 `[300, 400]`，fp16 直接平方会怎样？

解：`300^2 = 90000`，超过 fp16 最大有限值 65504，溢出为 `inf`。转 fp32 后可以正常计算。

**例 7.4** eps 的作用是什么？

解：防止均方为 0 时除以 0。即使输入全 0，`sqrt(0 + eps)` 仍然是一个很小的正数，结果不会变成 `nan`。

## 7.3 RoPE

### 逆频率

```python
base = config.rope_parameters["rope_theta"]
dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
```

`dim` 优先取 `config.head_dim`；没有这个字段时，用 `hidden_size // num_attention_heads`。不能直接写 `config.head_dim or ...`，因为属性不存在时会先抛出 `AttributeError`。

`arange(0, dim, 2)` 生成长度为 `dim/2` 的序列，第 i 个值是 `1/base^(2i/dim)`。低维频率高，高维频率低。

不同版本的 transformers 字段名可能不同，例如旧版用 `config.rope_theta`；以读到的源码为准。

**例 7.5** `dim = 4`、base = 10000，写出 `inv_freq`。

解：`arange(0,4,2) = [0, 2]`，除以 4 得 `[0, 0.5]`，所以 `inv_freq = [1, 1/100] = [1, 0.01]`。

### 生成 cos 与 sin

```python
freqs = position_ids[..., None].float() * self.inv_freq
emb = torch.cat((freqs, freqs), dim=-1)
cos = emb.cos() * self.attention_scaling
sin = emb.sin() * self.attention_scaling
```

`position_ids` 形状 `(B, T)`，扩展后与 `inv_freq` 相乘，得到 `(B, T, dim/2)`。拼接两次得到 `(B, T, dim)`，与 head_dim 对齐。

`attention_scaling` 默认是 1；使用 YaRN 等 RoPE 缩放方案时会调整它，用来补偿频率变化后的数值范围。

**例 7.6** `B=2`、`T=5`、`dim=8`，`cos` 的形状是什么？

解：`freqs` 是 `(2,5,4)`，拼接后 `(2,5,8)`，所以 `cos` 是 `(2,5,8)`。

### 旋转

```python
def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)
```

把后半部分取负放到前面，前半部分放到后面。

```python
cos = cos.unsqueeze(1)
sin = sin.unsqueeze(1)
q_embed = (q * cos) + (rotate_half(q) * sin)
k_embed = (k * cos) + (rotate_half(k) * sin)
```

这是二维旋转公式。`unsqueeze(1)` 让 cos/sin 能广播到 `(B, H, T, dim)`。

**例 7.7** 对 `(1, 0)` 应用 90 度旋转。

解：`rotate_half([1,0])` 的前后两半是 `[1]` 与 `[0]`，结果为 `[-0, 1]`。

```
[1,0] × cos(π/2) + [0,1] × sin(π/2) = [0,0] + [0,1] = [0,1]
```

**例 7.8** `q` 的形状是 `(B, H, T, d)`，`cos` 是 `(B, T, d)`。广播后 `cos` 的形状是什么？

解：`unsqueeze(1)` 后是 `(B, 1, T, d)`，广播到 `(B, H, T, d)`。每个头共用同一份位置编码。

`cos/sin` 在一次前向中只算一次，所有层共用。它们不改变形状，也不改变向量长度。

## 7.4 LlamaMLP

```python
class LlamaMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

这是 SwiGLU。`gate_proj` 过激活后作为门控，与 `up_proj` 逐元素相乘，再经 `down_proj` 降维。

**例 7.9** `hidden = 4096`、`intermediate = 11008`，三个矩阵的参数量。

解：每个 `4096 × 11008 ≈ 4500 万`，三个约 1.35 亿。

**例 7.10** `x` 的形状是 `(2, 5, 4096)`，`intermediate=11008`，`gate_proj(x)` 的形状？

解：`(2, 5, 11008)`。`down_proj` 之后回到 `(2, 5, 4096)`。

## 7.5 如何验证自己读懂了

读完一个模块，做三件事：

1. 写出输入输出形状。
2. 用一个小数组手算一次。
3. 找出一个会出错的边界条件。

**例 7.11** RMSNorm 的边界条件是什么？

解：输入全 0、输入含 `inf`、fp16 大值、`weight` 不是 1。全 0 时靠 eps；fp16 大值靠转 fp32。

**例 7.12** RoPE 的边界条件是什么？

解：位置从 0 开始还是从 `past_seen_tokens` 开始；`dim` 是奇数时前后两半无法等分；cos/sin 的 dtype 与 q 不一致。

## 7.6 常见错误

- 把 RMSNorm 当成 LayerNorm，多减了均值。
- `arange` 的步长写成 1，导致频率数量翻倍。
- 忘记 `unsqueeze`，广播失败。
- 把 gate 与 up 的顺序弄反。
- 在 fp16 上直接计算平方，溢出。
- 用 `config.head_dim or ...` 读取可能不存在的属性。
- 每个 token 重新计算 cos/sin，浪费算力。
- 忘记位置偏移，decode 时从 0 开始。

## 练习

<Quiz question="RMSNorm 为什么先转 float32？">

平方后数值容易超出 fp16 范围，累加精度也不足。转 fp32 计算后再转回。

</Quiz>

<Quiz question="dim=4、base=10000 时，inv_freq 的两个值是多少？" :keywords="['1', '0.01']">

`[1, 0.01]`。

</Quiz>

<Quiz question="SwiGLU 中 gate_proj 的输出经过什么处理？" :keywords="['激活', '相乘']">

先过激活函数，再与 up_proj 的输出逐元素相乘。

</Quiz>

<Quiz question="RMSNorm 的 eps 作用是什么？">

防止均方为 0 时除以 0，避免 nan。

</Quiz>

<Quiz question="cos/sin 一次前向计算几次？">

只算一次，所有层共用。

</Quiz>

<Choice
  question="Llama 使用哪种归一化？"
  :options="['BatchNorm', 'LayerNorm', 'RMSNorm', 'GroupNorm']"
  :answer="2"
  explain="RMSNorm，不减均值。"
/>

<Choice
  question="rotate_half 的作用是？"
  :options="['减半维度', '把后半部分取负放前面', '排序', '转置']"
  :answer="1"
  explain="返回 cat((-x2, x1), dim=-1)。"
/>

<Choice
  question="为什么 cos 要 unsqueeze(1)？"
  :options="['减少显存', '广播到头维', '改变 dtype', '排序']"
  :answer="1"
  explain="cos 是 (B,T,d)，q 是 (B,H,T,d)，需要在头维插入长度 1。"
/>

<Choice
  question="LlamaMLP 中哪个投影先过激活？"
  :options="['gate_proj', 'up_proj', 'down_proj', '都不经过']"
  :answer="0"
  explain="gate 过激活后作为门控，与 up 相乘。"
/>

<CodeRunner
  title="手算 RMSNorm"
  :height="200"
  expected="[0.849 1.131]"
  hint="先求均方，再除以均方根"
  code="import numpy as np&#10;x = np.array([3.0, 4.0])&#10;variance = (x ** 2).mean()&#10;out = x / np.sqrt(variance)&#10;print(np.round(out, 3))"
/>

<CodeRunner
  title="生成 RoPE 的逆频率"
  :height="200"
  expected="[1.   0.01]"
  hint="base=10000，dim=4，arange(0,dim,2)/dim"
  code="import numpy as np&#10;base, dim = 10000.0, 4&#10;inv_freq = 1.0 / (base ** (np.arange(0, dim, 2) / dim))&#10;print(inv_freq)"
/>

## 下一节

→ [8. Llama 源码（下）](/transformer/llama-2)
