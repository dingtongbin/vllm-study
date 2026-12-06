# 5. 注意力后端接口

## 学习目标

- 说明 `AttentionBackend` 的职责与三个必须方法。
- 说明能力声明与组合校验如何选择后端。
- 读懂 `CommonAttentionMetadata` 的关键字段与形状。
- 说明实现类 `forward` 的职责与 KV 写入路径。
- 列出昇腾后端至少需要实现与验证的内容。

## 5.1 为什么要抽象后端

不同硬件的注意力 kernel 不同：

- GPU 有 FlashAttention、FlashInfer、Triton 等实现。
- NPU 有 CANN 算子、自定义 kernel。
- prefill 与 decode 的瓶颈不同，通常走不同分支。

上层模型不应该关心这些差异。`AttentionBackend` 提供统一接口，模型层只调用接口，具体 kernel 由后端选择。

**例 5.1** 模型层能不能直接调用某个 CUDA kernel？

解：不应该。模型层调用 `AttentionBackend`，后端再分派到具体实现。这样换硬件时不用改模型。

## 5.2 AttentionType

```python
class AttentionType(StrEnum):
    DECODER = "decoder"
    ENCODER = "encoder"
    ENCODER_ONLY = "encoder_only"
    ENCODER_DECODER = "encoder_decoder"
```

普通生成模型使用 `DECODER`。编码器模型、编码器-解码器模型使用另外三种。

**例 5.2** BERT 这类只有编码器的模型用哪个类型？

解：`ENCODER_ONLY`。

## 5.3 三个必须方法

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
    def get_builder_cls():  # -> type[AttentionMetadataBuilder]
        ...
```

| 方法 | 作用 |
|---|---|
| `get_name` | 后端名称 |
| `get_impl_cls` | 返回实现类，负责前向 |
| `get_builder_cls` | 返回元数据构建器 |

后端类本身不做计算，只负责组装。

**例 5.3** 为什么把元数据构建单独拆一个类？

解：不同后端的 kernel 需要的元数据不同。构建器负责把通用调度信息转成该后端需要的张量布局，避免把硬件细节塞进调度器。

## 5.4 能力声明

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

当前接口还包括：

- `get_supported_kernel_block_sizes()`：kernel 支持的块大小。
- `supports_non_causal()`：是否支持非因果注意力。
- `forward_includes_kv_cache_update`：`forward` 是否包含 KV 写入。
- `supports_kv_cache_update_bypass`：融合算子写完 KV 后，`forward` 能否省略 K/V。

未声明支持的能力，组合校验会失败。

**例 5.4** 后端只支持 head_size 128，遇到 64 会怎样？

解：`supports_head_size(64)` 返回 False，`validate_configuration` 返回 "head_size not supported"。

**例 5.5** 为什么块大小也要声明？

解：kernel 的向量化、共享内存布局与块大小绑定。声明支持的块大小，启动时才能选择匹配的实现。

## 5.5 组合校验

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

**例 5.6** 为什么不在运行时报错，而在启动时校验？

解：运行时每个 token 都走注意力，报错代价高。启动时把不支持的组合挡住，避免服务跑到一半才失败。

## 5.6 元数据

```python
@dataclass
class CommonAttentionMetadata:
    query_start_loc: torch.Tensor
    query_start_loc_cpu: torch.Tensor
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
| `query_start_loc` | `(num_reqs + 1,)` | 每个请求在 query 中的起点 |
| `seq_lens` | `(num_reqs,)` | 每个请求已计算 token 数，含本轮 query |
| `block_table_tensor` | `(num_reqs, max_blocks)` | 逻辑块到物理块 |
| `slot_mapping` | `(num_actual_tokens,)` | 每个 token 的 KV 槽位 |

**例 5.7** 第 2 个请求的 query 是哪些行？

解：`query[query_start_loc[2] : query_start_loc[3]]`。

**例 5.8** 三个请求的 query 长度分别是 3、1、2，`query_start_loc` 是什么？

解：`[0, 3, 4, 6]`。长度为 4，等于请求数加 1。

**例 5.9** `seq_lens` 与 `query_start_loc` 有什么区别？

解：`query_start_loc` 描述本轮 query 在拼接张量中的位置；`seq_lens` 描述每个请求的历史总长度。decode 时 query 长度为 1，但 `seq_lens` 可能很大。

## 5.7 实现类的 forward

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

**例 5.10** 如果 `forward_includes_kv_cache_update=False`，谁来写 KV？

解：由上游的融合算子或单独步骤写入，`forward` 只读 KV。后端必须明确声明这个能力，避免重复写或漏写。

**例 5.11** decode 时 query 长度是 1，为什么 `seq_lens` 还要传？

解：query 只有一个 token，但它要看历史所有 key。`seq_lens` 决定读取多长的 KV。

## 5.8 批次重排与图捕获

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

**例 5.12** 后端只支持纯 decode 图捕获，应该声明哪一级？

解：`UNIFORM_SINGLE_TOKEN_DECODE`。

## 5.9 后端选择

启动时大致流程：

1. 读取模型配置：head_size、dtype、块大小、是否 MLA、是否滑动窗口。
2. 遍历已注册后端。
3. 对每个后端调用 `validate_configuration`。
4. 选第一个全部通过的后端。
5. 没有可用后端时，打印所有失败原因。

**例 5.13** 为什么要把所有失败原因都打印出来？

解：只报「没有可用后端」无法定位是 dtype、head_size 还是块大小不匹配。

## 5.10 昇腾后端清单

1. 继承 `AttentionBackend`，实现三个必须方法。
2. 声明 dtype、KV cache dtype、块大小、head_size。
3. 实现 `build`，构造块表、槽位映射、序列长度。
4. 实现 `forward`，写 KV 并按块计算。
5. 分别处理 prefill 与 decode，或在内部分派。
6. 声明图捕获级别与 `forward_includes_kv_cache_update`。
7. 补单元测试：形状、边界、掩码、GQA、MLA、块大小。

**例 5.14** 只实现 `forward`，不声明能力，会怎样？

解：启动校验可能选择该后端，但运行到不支持的 head_size 或 dtype 时失败。能力声明是契约的一部分。

## 常见错误

- 只实现 forward，忘记声明能力。
- 块大小声明与实际 kernel 不一致。
- `slot_mapping` 计算错位。
- 图捕获级别声明过高。
- 忽略批次重排。
- 忘记 `forward_includes_kv_cache_update`，导致 KV 写两次或没写。
- 把 `seq_lens` 当成 query 长度。
- `query_start_loc` 少一个元素。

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

<Quiz question="query_start_loc 的形状为什么是 num_reqs+1？">

它记录每个请求的起点与最后一个终点，需要 n+1 个边界。

</Quiz>

<Quiz question="forward_includes_kv_cache_update 的作用？">

声明 forward 是否包含 KV 写入，避免重复写或漏写。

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

<Choice
  question="decode 时 query 长度通常是多少？"
  :options="['1', '序列长度', '块大小', '头数']"
  :answer="0"
  explain="每次生成一个 token，query 长度为 1。"
/>

<Choice
  question="能力声明过高的后果是？"
  :options="['更省显存', '图捕获或运行失败', '自动降级', '没有影响']"
  :answer="1"
  explain="声明支持但实际不支持，会在捕获或执行时失败。"
/>

<CodeRunner
  title="计算 query_start_loc"
  :height="200"
  expected="[0, 3, 4, 6]"
  hint="长度列表为 3、1、2，前缀和从 0 开始"
  code="import numpy as np&#10;lengths = [3, 1, 2]&#10;print([0] + np.cumsum(lengths).tolist())"
/>

## 下一节

→ [6. 一次请求的完整代码路径](/vllm/engine-flow)
