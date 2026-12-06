# 5. 注意力后端接口

## 学习目标

- 说明 `AttentionBackend` 必须实现的三个方法。
- 说明能力声明与组合校验。
- 读懂 `CommonAttentionMetadata` 的关键字段。
- 列出昇腾后端至少需要实现的内容。

## 5.1 AttentionType

```python
class AttentionType(StrEnum):
    DECODER = "decoder"
    ENCODER = "encoder"
    ENCODER_ONLY = "encoder_only"
    ENCODER_DECODER = "encoder_decoder"
```

普通生成模型使用 `DECODER`。

## 5.2 三个必须方法

```python
class AttentionBackend(ABC):
    @staticmethod
    @abstractmethod
    def get_name() -> str: ...

    @staticmethod
    @abstractmethod
    def get_impl_cls() -> type["AttentionImplBase"]: ...

    @staticmethod
    @abstractmethod
    def get_builder_cls() -> type["AttentionMetadataBuilder"]: ...
```

| 方法 | 作用 |
|---|---|
| `get_name` | 后端名称 |
| `get_impl_cls` | 返回实现类，负责前向 |
| `get_builder_cls` | 返回元数据构建器 |

后端类本身不做计算，只负责组装。

## 5.3 能力声明

```python
supported_dtypes = [torch.float16, torch.bfloat16]
supported_kv_cache_dtypes = ["auto", "float16", "bfloat16"]
```

```python
def supports_head_size(cls, head_size) -> bool: ...
def supports_block_size(cls, block_size) -> bool: ...
def supports_sliding_window(cls) -> bool: ...
def supports_mla(cls) -> bool: ...
```

未声明支持的能力，组合校验会失败。

**例 5.1** 后端只支持 head_size 128，遇到 64 会怎样？

解：`supports_head_size(64)` 返回 False，`validate_configuration` 返回 "head_size not supported"。

## 5.4 组合校验

```python
def validate_configuration(cls, ...) -> list[str]:
    invalid = []
    if not cls.supports_head_size(head_size):
        invalid.append("head_size not supported")
    if not cls.supports_dtype(dtype):
        invalid.append("dtype not supported")
    ...
    return invalid
```

返回空列表表示可用，否则给出原因。启动时用它选择后端并报错。

## 5.5 元数据

```python
@dataclass
class CommonAttentionMetadata:
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    num_reqs: int
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    block_table_tensor: torch.Tensor
    slot_mapping: torch.Tensor
    causal: bool | torch.Tensor = True
```

| 字段 | 形状 | 含义 |
|---|---|---|
| `query_start_loc` | `(batch+1,)` | 每个请求在 query 中的起点 |
| `seq_lens` | `(batch,)` | 每个请求已计算 token 数 |
| `block_table_tensor` | `(batch, max_blocks)` | 块表 |
| `slot_mapping` | `(num_tokens,)` | 每个 token 的 KV 槽位 |

**例 5.2** 第 2 个请求的 query 是哪些行？

解：`query[query_start_loc[2] : query_start_loc[3]]`。

## 5.6 实现类的 forward

```python
def forward(
    self,
    layer, query, key, value, kv_cache, attn_metadata, output,
    output_scale=None, output_block_scale=None,
):
```

职责：

1. 按 `slot_mapping` 把 K、V 写入 `kv_cache`。
2. 用 `block_table` 与 `seq_lens` 计算注意力。
3. 把结果写入 `output`。

`kv_cache` 是扁平块池，不是每个请求一段连续显存。

## 5.7 批次重排与图捕获

```python
reorder_batch_threshold: int | None = None
```

设置后，构建器会把短 query 的请求移到批次前部，便于统一 kernel。

图捕获支持级别：

| 级别 | 含义 |
|---|---|
| `ALWAYS` | 任意批次 |
| `UNIFORM_BATCH` | query 长度一致 |
| `UNIFORM_SINGLE_TOKEN_DECODE` | 每请求 1 个 token |
| `NEVER` | 不支持 |

声明过高会在捕获时失败，过低会损失性能。

## 5.8 昇腾后端清单

1. 继承 `AttentionBackend`，实现三个必须方法。
2. 声明 dtype、KV cache dtype、块大小、head_size。
3. 实现 `build`，构造块表、槽位映射、序列长度。
4. 实现 `forward`，写 KV 并按块计算。
5. 分别处理 prefill 与 decode，或在内部分派。

## 常见错误

- 只实现 forward，忘记声明能力。
- 块大小声明与实际 kernel 不一致。
- `slot_mapping` 计算错位。
- 图捕获级别声明过高。
- 忽略批次重排。

## 练习

<Quiz question="AttentionBackend 必须实现哪三个方法？">

`get_name`、`get_impl_cls`、`get_builder_cls`。

</Quiz>

<Quiz question="slot_mapping 的作用？">

把每个 token 映射到扁平 KV cache 的具体槽位。

</Quiz>

<Quiz question="图捕获的四个级别？">

`ALWAYS`、`UNIFORM_BATCH`、`UNIFORM_SINGLE_TOKEN_DECODE`、`NEVER`。

</Quiz>

<Choice
  question="query_start_loc 的形状是？"
  :options="['(batch,)', '(batch+1,)', '(num_tokens,)', '(batch, max_blocks)']"
  :answer="1"
  explain="记录每个请求的起点，需要 batch+1 个边界。"
/>

<Choice
  question="后端类本身负责什么？"
  :options="['矩阵乘', '组装实现类与构建器', '管理块', '调度']"
  :answer="1"
  explain="计算在实现类中完成。"
/>

## 下一节

→ [6. 一次请求的完整代码路径](/vllm/engine-flow)
