# 1. 架构与执行流程

## 学习目标

- 说明 V1 引擎的分层结构。
- 说明请求的四种状态与转换。
- 说明 `step()` 的六步。
- 指出 vllm-ascend 替换了哪些层。

## 1.1 分层

| 层 | 主要类 | 职责 |
|---|---|---|
| 入口 | `LLM`、HTTP 服务 | 接收请求，返回结果 |
| 引擎 | `LLMEngine`、`EngineCore` | 请求生命周期、主循环 |
| 调度 | `Scheduler` | 决定每步处理哪些请求、多少 token |
| 显存 | `KVCacheManager`、`BlockPool` | 分配与回收块 |
| 执行 | `Executor` | 单进程、多进程、Ray |
| 设备 | `Worker` | 单卡模型加载与执行 |
| 模型 | `ModelRunner` | 组装输入、前向、写 KV |
| 注意力 | `AttentionBackend` | prefill 与 decode 的 kernel |

## 1.2 请求状态

**定义 1.1**

| 状态 | 含义 |
|---|---|
| `WAITING` | 已到达，未调度 |
| `RUNNING` | 已分配块，正在计算 |
| `PREEMPTED` | 显存不足被换出 |
| `FINISHED` | 生成结束或达到上限 |

转换：`WAITING → RUNNING → FINISHED`；显存不足时 `RUNNING → PREEMPTED → RUNNING`。

## 1.3 主循环

**定义 1.2** `EngineCore.step()` 是主循环，每次处理一批请求，返回本轮生成的 token。

一次 `step()`：

```
1. Scheduler.schedule()            选出本批，返回 SchedulerOutput
2. KVCacheManager.allocate_slots() 分配块
3. Executor.execute_model()        设备执行
4. Sampler                         采样下一个 token
5. 更新请求状态，追加 token
6. 回收结束请求的块
```

第 1 步只做决策，第 3 步才是计算。

## 1.4 SchedulerOutput

**定义 1.3**

| 字段 | 含义 |
|---|---|
| `scheduled_new_reqs` | 首次进入的请求 |
| `scheduled_cached_reqs` | 已在运行、本轮继续的请求 |
| `num_scheduled_tokens` | 每个请求本轮的 token 数 |
| `total_num_scheduled_tokens` | 本轮总 token 数 |
| `finished_req_ids` | 本轮结束的请求 |

`num_scheduled_tokens` 是理解调度的关键：prefill 请求可能一次多个，decode 请求每轮 1 个。

**例 1.1** 两个请求，A 本轮 512 个 token，B 本轮 1 个，`total_num_scheduled_tokens` 是多少？

解：513。

## 1.5 执行层

`Executor` 根据部署方式选择：

- 单进程：`UniProcExecutor`
- 多进程：`MultiprocExecutor`
- 多机：`RayDistributedExecutor`

`Worker` 管理单张设备：加载权重、初始化 KV cache、执行 `ModelRunner`。

`ModelRunner` 把 `SchedulerOutput` 转成张量：`input_ids`、`positions`、`seq_lens`、`slot_mapping`、`block_tables`。

**例 1.2** `slot_mapping` 的作用？

解：把每个 token 映射到扁平化 KV cache 的具体槽位。写 KV 时按槽位写，不要求连续。

## 1.6 注意力后端

**定义 1.4** `AttentionBackend` 封装硬件相关的注意力实现，prefill 与 decode 通常用不同 kernel。

后端提供：支持的 KV cache 布局、prefill 与 decode 实现、元数据构建器。

**例 1.3** prefill 与 decode 的 kernel 能否共用？

解：可以共用一套接口，但内部通常走不同分支，因为 query 长度与瓶颈不同。

## 1.7 与 vllm-ascend 的对应

| vLLM 层 | vllm-ascend 位置 |
|---|---|
| Platform | `platform.py` |
| AttentionBackend | `attention/` |
| 算子 | `ops/`、`_cann_ops_custom/` |
| 通信 | `distributed/` |
| 图模式 | `compilation/` |

插件不修改调度与 KV 管理，只替换硬件相关实现。

## 1.8 常见错误

- 把 `step()` 理解为处理一个请求。它处理一批。
- 认为调度器负责执行。
- 混淆逻辑块与物理块。
- 认为 KV cache 由模型分配。
- 在错误层寻找硬件相关代码。

## 练习

<Quiz question="step() 包含哪几个主要步骤？">

调度、分配块、执行、采样、更新状态、回收块。

</Quiz>

<Quiz question="num_scheduled_tokens 表示什么？" :keywords="['每个请求', 'token']">

每个请求在本轮处理的 token 数。

</Quiz>

<Quiz question="vllm-ascend 替换哪一层？">

Platform、注意力后端、算子、通信等硬件相关层。

</Quiz>

<Choice
  question="请求被换出时进入哪个状态？"
  :options="['WAITING', 'RUNNING', 'PREEMPTED', 'FINISHED']"
  :answer="2"
  explain="显存不足时被抢占，进入 PREEMPTED。"
/>

<Choice
  question="KV cache 的块由谁分配？"
  :options="['模型内部', '引擎的块管理器', '注意力 kernel', '采样器']"
  :answer="1"
  explain="引擎统一管理块池与块表。"
/>

## 下一节

→ [2. 调度器](/vllm/scheduler)
