# 7. 源码地图

## 学习目标

- 按职责定位 vLLM 的主要目录。
- 按正确顺序阅读源码。
- 说明 vLLM 与 transformers 的分工。

## 7.1 顶层目录

| 目录 | 职责 |
|---|---|
| `vllm/v1/` | 引擎实现 |
| `vllm/model_executor/` | 模型定义、层实现、权重加载 |
| `vllm/attention/` | 注意力层与后端注册 |
| `vllm/distributed/` | 并行与通信 |
| `vllm/compilation/` | 图编译 |
| `vllm/lora/` | LoRA |
| `vllm/multimodal/` | 多模态输入 |
| `vllm/platforms/` | 各硬件平台 |
| `vllm/plugins/` | 插件加载 |
| `vllm/entrypoints/` | HTTP 与命令行入口 |
| `vllm/transformers_utils/` | 与 transformers 的衔接 |
| `vllm/kernels/`、`vllm/triton_utils/` | 算子实现 |
| `vllm/benchmarks/` | 性能测试 |

## 7.2 引擎内部

| 路径 | 职责 |
|---|---|
| `v1/engine/` | `LLMEngine`、`EngineCore`、输出处理 |
| `v1/core/sched/` | 调度器 |
| `v1/core/kv_cache_manager.py` | KV 块分配 |
| `v1/core/block_pool.py` | 块池 |
| `v1/kv_cache_interface.py` | KV cache 规格 |
| `v1/worker/` | Worker 与模型执行器 |
| `v1/attention/` | 注意力后端 |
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

## 7.3 阅读顺序

1. `v1/request.py`：请求有哪些字段。
2. `v1/outputs.py`：调度输出与引擎输出的结构。
3. `v1/core/sched/scheduler.py`：调度逻辑。
4. `v1/core/kv_cache_manager.py`：块分配。
5. `v1/core/block_pool.py`：块池。
6. `v1/worker/gpu/model_runner.py`：输入组装与前向。
7. `v1/attention/backend.py`：后端接口。

先看数据结构，再看流程。

## 7.4 与 transformers 的分工

| 功能 | transformers | vLLM |
|---|---|---|
| 配置 | `LlamaConfig` | 复用 |
| 分词 | `AutoTokenizer` | 复用 |
| 模型前向 | `LlamaModel` | `vllm/model_executor/models/` |
| 注意力 | `LlamaAttention` | 替换为 vLLM 的注意力层 |
| 生成 | `generate()` | 引擎调度与采样 |

vLLM 自己实现前向，以便插入 PagedAttention 与并行逻辑。

## 7.5 常见错误

- 从 `vllm/__init__.py` 开始通读，内容太多。
- 忽略 `outputs.py`，直接读调度器。
- 把 transformers 的模型实现与 vLLM 的混为一谈。
- 在旧路径寻找已移动的文件。

## 练习

<Quiz question="调度器在哪个目录？" :keywords="['v1/core/sched']">

`vllm/v1/core/sched/`。

</Quiz>

<Quiz question="阅读源码时先看什么？">

先看数据结构，例如 `request.py` 与 `outputs.py`。

</Quiz>

<Quiz question="vLLM 为什么不用 transformers 的前向？" :keywords="['paged', '并行']">

为了插入 PagedAttention 与并行逻辑。

</Quiz>

<Choice
  question="KV 块池在哪个文件？"
  :options="['v1/core/block_pool.py', 'v1/engine/core.py', 'v1/sample/sampler.py', 'v1/worker/worker.py']"
  :answer="0"
  explain="块池实现在 v1/core/block_pool.py。"
/>

## 下一节

→ [8. Git 基础](/vllm/git)
