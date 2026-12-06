# 7. Llama 源码（上）

## 学习目标

- 按正确顺序阅读 `modeling_llama.py`。
- 逐行理解 RMSNorm 的计算。
- 理解 RoPE 的逆频率、旋转与广播。
- 理解 SwiGLU 的三个投影。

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

本文对应 transformers 主分支的 `modeling_llama.py`。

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

逐行说明：

1. 记录输入类型，通常是 fp16 或 bf16。
2. 转为 fp32 计算，避免平方溢出、提高累加精度。
3. 沿最后一维求均方值。
4. `rsqrt(x) = 1/sqrt(x)`，除以均方根。
5. 乘可学习的缩放参数，再转回原类型。

与 LayerNorm 的区别：不减均值，因此计算量与访存量更少。

**例 7.1** 输入 `[3, 4]`，eps = 0，weight = 1，输出是多少？

解：

```
均方 = (9 + 16) / 2 = 12.5
均方根 = √12.5 ≈ 3.536
输出 = [3/3.536, 4/3.536] ≈ [0.849, 1.131]
```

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

**例 7.2** `dim = 4`、base = 10000，写出 `inv_freq`。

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

**例 7.3** 对 `(1, 0)` 应用 90 度旋转。

解：`rotate_half([1,0])` 的前后两半是 `[1]` 与 `[0]`，结果为 `[-0, 1]`。

```
[1,0] × cos(π/2) + [0,1] × sin(π/2) = [0,0] + [0,1] = [0,1]
```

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

**例 7.4** `hidden = 4096`、`intermediate = 11008`，三个矩阵的参数量。

解：每个 `4096 × 11008 ≈ 4500 万`，三个约 1.35 亿。

## 7.5 常见错误

- 把 RMSNorm 当成 LayerNorm，多减了均值。
- `arange` 的步长写成 1，导致频率数量翻倍。
- 忘记 `unsqueeze`，广播失败。
- 把 gate 与 up 的顺序弄反。
- 在 fp16 上直接计算平方，溢出。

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

<CodeRunner
  title="手算 RMSNorm"
  :height="200"
  expected="[0.849 1.131]"
  hint="先求均方，再除以均方根"
  code="import numpy as np&#10;x = np.array([3.0, 4.0])&#10;variance = (x ** 2).mean()&#10;out = x / np.sqrt(variance)&#10;print(np.round(out, 3))"
/>

## 下一节

→ [8. Llama 源码（下）](/transformer/llama-2)
