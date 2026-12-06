# 1. 架构与执行流程

## 学习目标

- 说明 V1 引擎的分层结构与实际代码路径。
- 说明前端、EngineCore、Executor、Worker、ModelRunner 的职责边界。
- 说明请求状态与抢占的真实含义。
- 写出 `EngineCore.step()` 的真实调用顺序。
- 说明 `SchedulerOutput` 如何变成模型输入。
- 指出 vllm-ascend 替换了哪些层。

## 1.1 设计目标

vLLM V1 围绕两个目标组织代码：

1. 把请求调度与设备执行分开。调度器只决定「这一步算哪些 token」，不关心用的是 GPU 还是 NPU。
2. 把 KV cache 当作分页内存管理。逻辑上连续的序列，物理上可以放在不连续的块里。

这两条决定了后面的所有结构：`Scheduler` 产出 `SchedulerOutput`，`ModelRunner` 把它转成张量与块表，注意力后端按块表读写 KV。

## 1.2 分层

| 层 | 主要类 | 实际路径 | 职责 |
|---|---|---|---|
| 入口 | `LLM`、HTTP 服务 | `vllm/entrypoints/` | 接收请求，返回结果 |
| 前端引擎 | `LLMEngine` | `vllm/v1/engine/llm_engine.py` | 请求接入、输出处理 |
| 核心循环 | `EngineCore`、`EngineCoreProc` | `vllm/v1/engine/core.py` | 调度、执行、采样、更新 |
| 调度 | `Scheduler` | `vllm/v1/core/sched/scheduler.py` | 选请求、分配 token 预算 |
| KV 管理 | `KVCacheManager`、`BlockPool` | `vllm/v1/core/` | 块分配、前缀缓存、回收 |
| 执行 | `Executor` | `vllm/v1/executor/` | 单进程、多进程、Ray |
| 设备 | `Worker` | `vllm/v1/worker/` | 单卡模型加载与执行 |
| 模型 | `ModelRunner` | `vllm/v1/worker/gpu/model_runner.py` | 组装输入、前向、写 KV |
| 注意力 | `AttentionBackend` | `vllm/v1/attention/` | prefill 与 decode 的 kernel |
| 采样 | `Sampler` | `vllm/v1/sample/` | logits 处理与采样 |

**例 1.1** 想找「一个请求为什么没被调度」，先看哪两层？

解：先看 `Scheduler.schedule()` 的决策，再看 `KVCacheManager.allocate_slots()` 是否返回 `None`。前者决定预算，后者决定块是否足够。

## 1.3 进程与通信

`LLMEngine` 是前端，负责把用户输入变成内部 `Request`，再把输出转成文本。`EngineCore` 是后端循环，负责调度与执行。

部署方式不同，两者的关系不同：

- 单进程：前端与 `EngineCore` 在同一进程，调用直接。
- 多进程：`EngineCoreProc` 在独立进程运行，前端通过客户端发送请求、接收输出。
- 分布式：`Executor` 再管理多个 `Worker`，每个 `Worker` 管一张设备。

进程间通信用消息传递，不共享 Python 对象。请求与输出需要序列化，所以不要假设前端能直接访问引擎内部状态。

**例 1.2** 为什么调度器不能直接调用模型的 Python 方法？

解：调度器可能运行在引擎进程，模型运行在 Worker 进程或另一台机器。它只能产出描述性数据 `SchedulerOutput`，由执行层在设备侧解释。

## 1.4 请求状态

`RequestStatus` 比四个状态更细：

| 状态 | 含义 |
|---|---|
| `WAITING` | 已到达，等待调度 |
| `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` | 等待结构化输出的语法编译 |
| `WAITING_FOR_REMOTE_KVS` | 等待外部 KV 传输 |
| `WAITING_FOR_STREAMING_REQ` | 等待流式请求的前置条件 |
| `RUNNING` | 已分配块，正在计算 |
| `PREEMPTED` | 被抢占，KV 已释放 |
| `FINISHED_*` | 生成结束、达到上限或被取消 |

主线转换：

```
WAITING → RUNNING → FINISHED_*
```

显存不足时：

```
RUNNING → PREEMPTED → WAITING → RUNNING
```

关键点：V1 的抢占不是把 KV 换到 CPU，而是释放块并把 `num_computed_tokens` 清零，之后重新计算。所以「PREEMPTED」意味着重算，不是免费的换出。

**例 1.3** 一个请求被抢占后恢复，之前算过的 token 还在吗？

解：KV 块已释放，`num_computed_tokens` 被清零。恢复后需要重新 prefill 已生成的 token，计算量会增加。

## 1.5 step 的真实顺序

`EngineCore.step()` 的主线：

```python
scheduler_output = self.scheduler.schedule()
future = self.model_executor.execute_model(scheduler_output, non_block=True)
model_output = self.model_executor.sample_tokens(grammar_output)
engine_core_outputs = self.scheduler.update_from_output(
    scheduler_output, model_output
)
```

展开：

1. `Scheduler.schedule()` 选请求，内部调用 `KVCacheManager.allocate_slots()` 分配块，返回 `SchedulerOutput`。
2. `Executor.execute_model()` 把输入送到 Worker，执行模型前向，写 KV。
3. `Executor.sample_tokens()` 在设备侧处理 logits 并采样。
4. `Scheduler.update_from_output()` 追加 token、更新状态、处理停止条件、回收结束请求的块。
5. 前端把 token 转成文本，流式返回。

**例 1.4** 为什么块分配不算独立的一步？

解：它发生在 `schedule()` 内部。调度器必须先知道块够不够，才能决定这个请求是否进入本批。分配失败会触发抢占或跳过，不会等到执行阶段才处理。

## 1.6 SchedulerOutput

**定义 1.1** `SchedulerOutput` 是调度器交给执行层的本步描述。

| 字段 | 含义 |
|---|---|
| `scheduled_new_reqs` | 首次进入的请求 |
| `scheduled_cached_reqs` | 已在运行、本轮继续的请求 |
| `num_scheduled_tokens` | 每个请求本轮的 token 数 |
| `total_num_scheduled_tokens` | 本轮总 token 数 |
| `finished_req_ids` | 本轮结束的请求 |

`num_scheduled_tokens` 是理解调度的关键：prefill 请求可能一次多个，decode 请求每轮 1 个，分块 prefill 可能一次只算一部分。

**例 1.5** 两个请求，A 本轮 512 个 token，B 本轮 1 个，`total_num_scheduled_tokens` 是多少？

解：513。

**例 1.6** 如果 `num_scheduled_tokens` 里没有某个请求，它本轮会执行吗？

解：不会。没有进入这个字典的请求不会出现在本批张量里。

## 1.7 一次 batch 的组成

一个 batch 可以同时包含：

- 新请求的 prefill。
- 老请求的 decode。
- 分块 prefill 的中间块。
- 投机解码的草稿 token。

调度器不区分「prefill 阶段」与「decode 阶段」，只看每个请求还差多少 token。这样做的好处是：

1. 新请求不必等所有 decode 结束。
2. 长 prefill 可以分块，避免阻塞短请求。
3. 同一套循环覆盖普通生成、前缀缓存、投机解码。

**例 1.7** 一个请求 prompt 长 4096，预算 1024，会一次算完吗？

解：不会。第一次只安排 1024 个 token，请求保持运行，后续步骤继续补齐。

## 1.8 KV cache 路径

`SchedulerOutput` 只带逻辑信息。`ModelRunner` 把它转成：

| 张量 | 含义 |
|---|---|
| `input_ids` | 本轮计算的 token |
| `positions` | 每个 token 的位置 |
| `seq_lens` | 每个请求当前长度 |
| `query_start_loc` | 每个请求在拼接张量中的起点 |
| `slot_mapping` | 每个 token 写入 KV cache 的槽位 |
| `block_tables` | 每个请求的逻辑块到物理块映射 |

`slot_mapping` 让写入不要求连续：第 i 个 token 的 KV 写到 `slot_mapping[i]` 指向的扁平槽位。读取时，注意力 kernel 按 `block_tables` 找到历史块。

**例 1.8** 一个请求有 10 个 token，本轮生成 1 个，`positions` 是多少？

解：`[10]`。`seq_lens` 变为 11 之后，下一步位置继续递增。

## 1.9 并行与执行器

| 执行器 | 场景 |
|---|---|
| `UniProcExecutor` | 单进程、单卡或进程内多卡 |
| `MultiprocExecutor` | 单机多进程 |
| `RayExecutorV2` | 多机、Ray 编排 |

并行维度：

- TP：张量并行，切分权重与头。
- PP：流水线并行，切分层。
- DP：数据并行，复制模型、分流请求。
- EP：专家并行，MoE 专家分布在不同设备。

**例 1.9** 70B 模型 fp16 权重约 140 GB，单卡 64 GB，至少需要什么并行？

解：按容量至少需要 3 张卡，但 TP 还要能整除注意力头数。70B 通常取 TP=4 或 8，并给 KV cache 留空间。

## 1.10 与 vllm-ascend 的对应

| vLLM 层 | vllm-ascend 位置 |
|---|---|
| Platform | `platform.py` |
| AttentionBackend | `attention/` |
| 算子 | `ops/`、`_cann_ops_custom/` |
| 通信 | `distributed/` |
| 图模式 | `compilation/` |

插件不修改调度与 KV 管理，只替换硬件相关实现。调度器仍然按 token 预算工作，KV 仍然按块管理。

## 常见错误

- 把 `step()` 理解为处理一个请求。它处理一批。
- 认为 `allocate_slots` 是独立的一步，而不是 `schedule()` 内部调用。
- 认为抢占会把 KV 换到 CPU。V1 是释放后重算。
- 混淆逻辑块与物理块。
- 认为 KV cache 由模型分配。
- 认为 Ray 执行器还叫 `RayDistributedExecutor`。当前是 `RayExecutorV2`。
- 在 `vllm/attention/` 找后端。当前在 `vllm/v1/attention/`。

## 练习

<Quiz question="EngineCore.step() 的主线包含哪些调用？">

`Scheduler.schedule()`、`Executor.execute_model()`、`Executor.sample_tokens()`、`Scheduler.update_from_output()`。

</Quiz>

<Quiz question="块分配发生在哪个函数内部？" :keywords="['schedule']">

`Scheduler.schedule()` 内部，通过 `KVCacheManager.allocate_slots()` 完成。

</Quiz>

<Quiz question="V1 的抢占会保留 KV 吗？">

不会。释放块并把 `num_computed_tokens` 清零，恢复后重新计算。

</Quiz>

<Quiz question="num_scheduled_tokens 表示什么？" :keywords="['每个请求', 'token']">

每个请求在本轮处理的 token 数。

</Quiz>

<Quiz question="Ray 执行器的当前类名是什么？" :keywords="['rayexecutorv2']">

`RayExecutorV2`。

</Quiz>

<Quiz question="vllm-ascend 替换哪一层？">

Platform、注意力后端、算子、通信等硬件相关层。

</Quiz>

<Choice
  question="请求被抢占时进入哪个状态？"
  :options="['WAITING', 'RUNNING', 'PREEMPTED', 'FINISHED']"
  :answer="2"
  explain="显存不足时被抢占，进入 PREEMPTED，之后回到等待队列。"
/>

<Choice
  question="KV cache 的块由谁分配？"
  :options="['模型内部', '引擎的块管理器', '注意力 kernel', '采样器']"
  :answer="1"
  explain="引擎统一管理块池与块表。"
/>

<Choice
  question="slot_mapping 的作用是？"
  :options="['记录请求优先级', '把 token 映射到 KV 槽位', '保存词表', '记录层数']"
  :answer="1"
  explain="写 KV 时按槽位写，不要求连续。"
/>

<Choice
  question="一个 batch 能同时包含什么？"
  :options="['只能 prefill', '只能 decode', 'prefill 与 decode', '只能训练']"
  :answer="2"
  explain="调度器只看每个请求还差多少 token，不区分阶段。"
/>

<CodeRunner
  title="计算本步总 token 数"
  :height="180"
  expected="513"
  hint="把字典的值相加"
  code="num_scheduled_tokens = {'A': 512, 'B': 1}&#10;print(sum(num_scheduled_tokens.values()))"
/>

## 下一节

→ [2. 调度器](/vllm/scheduler)
