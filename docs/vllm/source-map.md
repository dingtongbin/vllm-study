# 7. 源码地图

## 学习目标

- 按职责定位 vLLM 的主要目录与文件。
- 按正确顺序阅读源码，不被顶层导出淹没。
- 说明 vLLM 与 transformers 的分工。
- 用搜索、git log、git blame 与测试定位问题。

## 7.1 顶层目录

| 目录 | 职责 |
|---|---|
| `vllm/v1/` | V1 引擎实现 |
| `vllm/model_executor/` | 模型定义、层实现、权重加载 |
| `vllm/v1/attention/` | 注意力后端接口与实现 |
| `vllm/distributed/` | 并行与通信 |
| `vllm/compilation/` | 图编译 |
| `vllm/lora/` | LoRA |
| `vllm/multimodal/` | 多模态输入 |
| `vllm/platforms/` | 各硬件平台 |
| `vllm/plugins/` | 插件加载 |
| `vllm/entrypoints/` | HTTP 与命令行入口 |
| `vllm/transformers_utils/` | 与 transformers 的衔接 |
| `vllm/kernels/`、`vllm/triton_utils/` | 算子实现 |
| `benchmarks/` | 性能测试脚本 |

注意：注意力后端在 `vllm/v1/attention/`，不是旧的 `vllm/attention/`。模型层的注意力封装在 `vllm/model_executor/layers/attention/`。

## 7.2 引擎内部

| 路径 | 职责 |
|---|---|
| `v1/engine/llm_engine.py` | 前端 `LLMEngine` |
| `v1/engine/core.py` | `EngineCore`、`EngineCoreProc` |
| `v1/engine/core_client.py` | 前端到引擎的客户端 |
| `v1/core/sched/scheduler.py` | 调度器 |
| `v1/core/kv_cache_manager.py` | KV 块分配 |
| `v1/core/block_pool.py` | 块池 |
| `v1/core/kv_cache_coordinator.py` | 多 group 协调 |
| `v1/kv_cache_interface.py` | KV cache 规格 |
| `v1/worker/gpu/model_runner.py` | 输入组装与前向 |
| `v1/worker/gpu/input_batch.py` | 输入张量与布局 |
| `v1/attention/backend.py` | 注意力后端接口 |
| `v1/attention/backends/` | 各后端实现 |
| `v1/sample/` | 采样与 logits 处理 |
| `v1/executor/` | 单进程、多进程、Ray |
| `v1/spec_decode/` | 投机解码 |
| `v1/structured_output/` | 结构化输出 |
| `v1/metrics/` | 指标 |
| `v1/request.py` | 请求对象 |
| `v1/outputs.py` | 调度输出与引擎输出 |
| `v1/kv_offload/` | KV 卸载 |

**例 7.1** 想改调度策略，先看哪个文件？

解：`vllm/v1/core/sched/scheduler.py`。

**例 7.2** 想改 KV 块的哈希与引用计数，先看哪个文件？

解：`vllm/v1/core/block_pool.py`，再看 `kv_cache_utils.py` 的块哈希工具。

## 7.3 模型与层

| 路径 | 职责 |
|---|---|
| `model_executor/models/` | 各模型的前向定义 |
| `model_executor/layers/attention/` | 注意力层封装 |
| `model_executor/layers/rotary_embedding/` | RoPE |
| `model_executor/layers/fused_moe/` | MoE |
| `model_executor/layers/quantization/` | 量化 |
| `model_executor/layers/linear.py` | 线性层与并行线性层 |
| `model_executor/layers/layernorm.py` | LayerNorm / RMSNorm |
| `model_executor/model_loader/` | 权重加载 |

**例 7.3** 想确认 Llama 的 MLP 用的是什么激活，先看哪里？

解：`vllm/model_executor/models/llama.py` 的 MLP 定义，再追到 `layers/activation.py`。

## 7.4 阅读顺序

1. `v1/request.py`：请求有哪些字段。
2. `v1/outputs.py`：`SchedulerOutput` 与 `ModelRunnerOutput` 的结构。
3. `v1/core/sched/scheduler.py`：调度逻辑。
4. `v1/core/kv_cache_manager.py`：块分配。
5. `v1/core/block_pool.py`：块池。
6. `v1/worker/gpu/model_runner.py`：输入组装与前向。
7. `v1/attention/backend.py`：后端接口。
8. `model_executor/models/llama.py`：模型如何调用注意力层。

先看数据结构，再看流程。

**例 7.4** 为什么先读 `request.py` 与 `outputs.py`？

解：调度器与执行层之间传的就是这些结构。不懂字段，读流程只能靠猜。

## 7.5 用问题驱动阅读

不要按文件顺序通读。带着问题找代码：

| 问题 | 入口 |
|---|---|
| 一个请求为什么没被调度 | `scheduler.py` 的 `schedule` |
| 块为什么不够 | `kv_cache_manager.allocate_slots` |
| 前缀为什么没命中 | `block_pool.cache_full_blocks`、哈希工具 |
| KV 写到哪里 | `slot_mapping` 生成处、`model_runner` |
| decode 为什么慢 | `model_runner`、注意力后端、KV 读取 |
| 换了硬件要改哪里 | `platforms/`、`v1/attention/backends/` |

**例 7.5** 想确认某个字段在哪里赋值，用什么命令？

解：

```bash
rg "num_computed_tokens" vllm/v1
git log -S "num_computed_tokens" --oneline
```

## 7.6 工具

```bash
rg "class Scheduler" vllm/v1
rg "allocate_slots" vllm/v1
git blame vllm/v1/core/sched/scheduler.py
git log --oneline -- vllm/v1/core/kv_cache_manager.py
```

测试也是文档。看 `tests/` 里怎么构造 `Request`、怎么断言块数，往往比读实现更快。

**例 7.6** 想知道 `allocate_slots` 的边界条件，先看哪里？

解：先看 `tests/v1/core/` 下相关测试，再回到实现。

## 7.7 与 transformers 的分工

| 功能 | transformers | vLLM |
|---|---|---|
| 配置 | `LlamaConfig` | 复用 |
| 分词 | `AutoTokenizer` | 复用 |
| 模型前向 | `LlamaModel` | `vllm/model_executor/models/` |
| 注意力 | `LlamaAttention` | 替换为 vLLM 的注意力层 |
| 生成 | `generate()` | 引擎调度与采样 |

vLLM 自己实现前向，以便插入 PagedAttention、并行、量化与图捕获。

**例 7.7** 为什么不能直接把 transformers 的 `LlamaModel` 拿来跑？

解：它假设 KV 是连续张量，也没有块表、槽位映射与调度接口。vLLM 需要按块读写 KV，必须替换注意力与前向组织方式。

## 常见错误

- 从 `vllm/__init__.py` 开始通读，内容太多。
- 忽略 `outputs.py`，直接读调度器。
- 把 transformers 的模型实现与 vLLM 的混为一谈。
- 在旧路径 `vllm/attention/` 找后端。
- 只读实现，不看测试。
- 用 `git log` 看提交标题，却不用 `git blame` 看具体行。

## 练习

<Quiz question="调度器在哪个目录？" :keywords="['v1/core/sched']">

`vllm/v1/core/sched/`。

</Quiz>

<Quiz question="阅读源码时先看什么？">

先看数据结构，例如 `request.py` 与 `outputs.py`。

</Quiz>

<Quiz question="vLLM 为什么不用 transformers 的前向？" :keywords="['paged', '并行']">

为了插入 PagedAttention、并行、量化与图捕获。

</Quiz>

<Quiz question="注意力后端接口在哪个文件？" :keywords="['v1/attention/backend.py']">

`vllm/v1/attention/backend.py`。

</Quiz>

<Quiz question="想知道某行代码是谁改的，用什么命令？">

`git blame`。

</Quiz>

<Choice
  question="KV 块池在哪个文件？"
  :options="['v1/core/block_pool.py', 'v1/engine/core.py', 'v1/sample/sampler.py', 'v1/worker/worker.py']"
  :answer="0"
  explain="块池实现在 v1/core/block_pool.py。"
/>

<Choice
  question="模型前向定义主要在哪个目录？"
  :options="['vllm/model_executor/models/', 'vllm/entrypoints/', 'vllm/platforms/', 'vllm/plugins/']"
  :answer="0"
  explain="各模型的前向在 model_executor/models/。"
/>

<Choice
  question="哪个命令适合查某个符号的引入历史？"
  :options="['git status', 'git log -S', 'git remote', 'git clean']"
  :answer="1"
  explain="git log -S 按内容变化搜索提交。"
/>

## 下一节

→ [8. Git 基础](/vllm/git)
