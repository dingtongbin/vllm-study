# 1. 项目全景与贡献路径

## 学习目标

- 说明 vllm-ascend 的定位与目录职责。
- 描述一个请求从进入插件到算子执行的数据流。
- 认识 PR 分类与贡献阶梯。
- 判断没有 NPU 时能做哪些贡献。

## 1.1 定位

vllm-ascend 是 vLLM 的昇腾 NPU 硬件插件。它不 fork vLLM，而是实现 vLLM 定义的接口，把昇腾设备接入同一套执行流程。

理解 vLLM 的调度、KV 管理与注意力后端接口，是读懂插件的前提。

## 1.2 目录职责

| 目录 | 职责 |
|---|---|
| `vllm_ascend/platform.py` | 平台入口：设备、显存、后端选择 |
| `vllm_ascend/attention/` | Ascend 注意力后端 |
| `vllm_ascend/ops/` | 自定义与融合算子 |
| `vllm_ascend/_cann_ops_custom/` | CANN 自定义算子 |
| `vllm_ascend/model_executor/` | 模型执行器 |
| `vllm_ascend/worker/` | Worker |
| `vllm_ascend/quantization/` | 量化，如 W8A8 |
| `vllm_ascend/compilation/` | 图模式与 torch.compile |
| `vllm_ascend/patch/` | 对 vLLM 的运行时修补 |
| `vllm_ascend/distributed/` | 通信，基于 HCCL |
| `vllm_ascend/kv_offload/` | KV 卸载 |
| `vllm_ascend/lora/` | LoRA |
| `vllm_ascend/profiler/` | 性能采集 |

**例 1.1** 想修改注意力 kernel，去哪个目录？

解：`vllm_ascend/attention/`，必要时配合 `ops/`。

## 1.3 数据流

```
请求
  │
  ▼
vLLM Scheduler（原样使用）
  │
  ▼
vLLM ModelRunner
  │
  ▼
vllm-ascend Platform（设备与后端）
  │
  ▼
vllm-ascend AttentionBackend
  │
  ▼
vllm-ascend ops / CANN kernels
  │
  ▼
Ascend NPU
```

插件替换硬件相关部分，调度与请求生命周期仍由 vLLM 负责。

## 1.4 PR 分类

```
[Attention] [Communicator] [ModelRunner] [Platform] [Worker]
[Core] [Kernel] [BugFix] [Doc] [Test] [CI] [Misc]
```

**例 1.2** 修改量化 kernel 用什么前缀？

解：`[Kernel]`。若同时涉及前端接口，可加 `[Platform]`。

## 1.5 贡献阶梯

1. `[Doc]` 与 `[Test]`：不需要 NPU，熟悉流程。
2. `[BugFix]`：Python 层边界、配置、模型注册。
3. `[Kernel]` 与 `[Attention]`：需要 NPU 与 profiling。
4. 新模型与新特性。

**例 1.3** 没有 NPU，第一个 PR 可以做什么？

解：补充文档、增加单元测试、修复 Python 层边界条件。

## 1.6 为什么采用插件结构

fork 会与上游分叉，同步成本高。插件可以跟随上游更新，只维护硬件相关部分。

**例 1.4** 上游新增一个模型，插件需要做什么？

解：通常只需确认算子与注意力后端支持，模型结构由 vLLM 提供。

## 常见错误

- 在插件里重新实现调度。
- 修改 vLLM 核心逻辑而不提上游。
- 没有 NPU 就放弃，忽略文档与测试类贡献。
- PR 标题不带分类前缀。

## 练习

<Quiz question="vllm-ascend 为什么不 fork vLLM？">

fork 会分叉，同步成本高；插件可跟随上游。

</Quiz>

<Quiz question="没有 NPU 时能做哪些贡献？">

文档、测试、Python 层 bug 修复、本地 CI。

</Quiz>

<Quiz question="修改注意力实现用哪个前缀？" :keywords="['attention']">

`[Attention]`。

</Quiz>

<Choice
  question="调度逻辑由谁负责？"
  :options="['vllm-ascend', 'vLLM 核心', 'CANN', 'HCCL']"
  :answer="1"
  explain="插件只替换硬件相关部分。"
/>

<Choice
  question="哪个目录放自定义算子？"
  :options="['attention/', 'ops/', 'patch/', 'distributed/']"
  :answer="1"
  explain="ops/ 与 _cann_ops_custom/ 放算子。"
/>

## 下一节

→ [2. Platform 与注意力后端](/vllm-ascend/platform)
