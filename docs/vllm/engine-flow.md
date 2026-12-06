# 6. 一次请求的完整代码路径

## 学习目标

- 沿代码路径说明请求如何被处理。
- 指出每一步调用的主要函数。
- 说明 `slot_mapping` 与 `block_tables` 的生成位置。
- 指出 vllm-ascend 的介入点。

## 6.1 入口

`LLM.generate()` 或 HTTP 服务最终调用：

```python
LLMEngine.add_request(request_id, prompt, sampling_params)
```

请求进入引擎，由 `EngineCore` 的主循环处理。

## 6.2 主循环

```python
while True:
    outputs = engine_core.step()
    for output in outputs:
        process(output)
```

## 6.3 调度

```
Scheduler.schedule() -> SchedulerOutput
```

输出包含新请求、继续运行的请求、每个请求的 token 数、结束的请求。

**例 6.1** 一个 decode 请求与一个 prefill 请求同批，`num_scheduled_tokens` 可能是多少？

解：decode 为 1，prefill 为提示词剩余长度或分块上限。

## 6.4 分配 KV 块

调度器在安排请求时调用：

```
KVCacheManager.allocate_slots(request, num_tokens) -> KVCacheBlocks
```

块不足时请求无法调度，或触发抢占。

## 6.5 执行

```
Executor.execute_model(scheduler_output) -> ModelRunnerOutput
```

单机单卡：

```
Worker.execute_model(scheduler_output)
  └─ ModelRunner.execute_model(scheduler_output)
```

## 6.6 组装输入

`ModelRunner` 把 `SchedulerOutput` 转成张量：

| 张量 | 含义 |
|---|---|
| `input_ids` | 本轮计算的 token |
| `positions` | 每个 token 的位置 |
| `seq_lens` | 每个请求的当前长度 |
| `slot_mapping` | 每个 token 的 KV 槽位 |
| `block_tables` | 每个请求的块表 |

**例 6.2** 一个请求已有 10 个 token，本轮生成 1 个，`positions` 是多少？

解：`[10]`。`seq_lens` 变为 11。

## 6.7 前向

模型逐层执行，每层调用注意力后端：

```
AttentionBackend.forward(...)
```

后端按 `slot_mapping` 写 KV，按 `block_tables` 读取历史。

## 6.8 采样

```
Sampler(logits, sampling_metadata) -> sampled_token_ids
```

应用 temperature、top-k、top-p、重复惩罚。

## 6.9 更新与输出

`EngineCore` 追加新 token，更新状态，检查停止条件：

- 生成到结束符。
- 达到 `max_tokens`。
- 请求被取消。

结束后释放该请求的块，归还块池。`OutputProcessor` 把 token 转成文本。

## 6.10 时序

```
add_request
    │
    ▼
Scheduler.schedule ──→ SchedulerOutput
    │
    ├─→ KVCacheManager.allocate_slots
    │
    ▼
Executor.execute_model
    │
    ▼
Worker → ModelRunner.execute_model
    │
    ├─→ AttentionBackend.forward
    │
    ▼
Sampler → token
    │
    ▼
EngineCore 更新状态 → OutputProcessor → 文本
```

## 6.11 vllm-ascend 的介入点

| 阶段 | 插件位置 |
|---|---|
| 设备与后端选择 | `platform.py` |
| 注意力 kernel | `attention/` |
| 融合算子 | `ops/` |
| 图模式 | `compilation/` |
| 通信 | `distributed/` |

调度、块管理、请求生命周期仍由 vLLM 核心负责。

## 6.12 常见错误

- 按旧版本类名查找，找不到。
- 认为 `execute_model` 处理一个请求。
- 忽略 `slot_mapping`，以为 KV 连续写。
- 在错误层寻找硬件代码。
- 认为采样在 CPU 与 NPU 上一定相同。

## 练习

<Quiz question="Scheduler.schedule() 返回什么？" :keywords="['scheduleroutput']">

`SchedulerOutput`。

</Quiz>

<Quiz question="slot_mapping 的作用？">

把 token 映射到扁平 KV cache 的槽位。

</Quiz>

<Quiz question="vllm-ascend 在哪个阶段替换实现？">

注意力 kernel、算子、通信、图模式等硬件相关阶段。

</Quiz>

<Choice
  question="ModelRunner 的输入来自？"
  :options="['HTTP 请求', 'SchedulerOutput', 'Sampler', 'OutputProcessor']"
  :answer="1"
  explain="调度结果被组装成模型输入。"
/>

<Choice
  question="一个请求结束后，它占用的块会？"
  :options="['保留', '归还块池', '写入磁盘', '转移给下一个请求']"
  :answer="1"
  explain="释放后归还块池，供其他请求使用。"
/>

## 下一节

→ [7. 源码地图](/vllm/source-map)
