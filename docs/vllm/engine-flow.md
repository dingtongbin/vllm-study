# 6. 一次请求的完整代码路径

## 学习目标

- 沿代码路径说明请求从进入到返回文本的全过程。
- 指出每一步调用的主要函数与数据。
- 说明 `SchedulerOutput` 如何变成模型输入。
- 说明 prefill 与 decode 在同一条路径上的差异。
- 指出 vllm-ascend 的介入点。

## 6.1 入口

`LLM.generate()` 或 HTTP 服务最终调用：

```python
LLMEngine.add_request(request_id, prompt, sampling_params)
```

`add_request` 做几件事：

1. 分词，得到 prompt token ids。
2. 校验长度、采样参数、停止条件。
3. 构造内部 `Request`，状态设为 `WAITING`。
4. 放入调度器的等待队列。

**例 6.1** 一个请求的 prompt 有 600 个 token，`max_model_len=4096`，会通过校验吗？

解：会。600 小于 4096，剩余空间还可以生成。

**例 6.2** prompt 本身超过 `max_model_len`，会在哪一步失败？

解：在 `add_request` 的输入处理阶段失败，不会进入调度。

## 6.2 主循环

```python
while True:
    outputs = engine_core.step()
    for output in outputs:
        process(output)
```

`step()` 处理一批请求，不是单个请求。只要还有未完成请求，循环就继续。

`step_with_batch_queue()` 是另一种循环，用于流水线并行或需要重叠执行的场景：先发起本步执行，再处理上一步的采样结果。

**例 6.3** 为什么主循环要支持一次处理多个请求？

解：GPU/NPU 的吞吐来自批处理。逐个请求执行会浪费算力，也无法隐藏访存延迟。

## 6.3 调度

```
Scheduler.schedule() -> SchedulerOutput
```

输出包含：

- 新请求 `scheduled_new_reqs`。
- 继续运行的请求 `scheduled_cached_reqs`。
- 每个请求的 token 数 `num_scheduled_tokens`。
- 结束的请求 `finished_req_ids`。

**例 6.4** 一个 decode 请求与一个 prefill 请求同批，`num_scheduled_tokens` 可能是多少？

解：decode 为 1，prefill 为提示词剩余长度或分块上限。

## 6.4 分配 KV 块

调度器在安排请求时调用：

```
KVCacheManager.allocate_slots(request, num_tokens) -> KVCacheBlocks
```

块不足时请求无法调度，或触发抢占。

**例 6.5** 分配失败会抛异常吗？

解：不会。`allocate_slots` 返回 `None`，调度器据此选择受害者或跳过请求。

## 6.5 执行

```
Executor.execute_model(scheduler_output) -> ModelRunnerOutput
```

单机单卡：

```
Worker.execute_model(scheduler_output)
  └─ ModelRunner.execute_model(scheduler_output)
```

多卡时，`Executor` 把同一份 `SchedulerOutput` 分发到各 `Worker`，TP 组内做集合通信。

**例 6.6** TP=4 时，每个 Worker 拿到的是不同请求吗？

解：不是。每个 Worker 都拿到同一批请求，但只负责自己那一份权重与头，最后通过 all-reduce 合并。

## 6.6 组装输入

`ModelRunner` 把 `SchedulerOutput` 转成张量：

| 张量 | 含义 |
|---|---|
| `input_ids` | 本轮计算的 token |
| `positions` | 每个 token 的位置 |
| `query_start_loc` | 每个请求在拼接张量中的起点 |
| `seq_lens` | 每个请求的当前长度 |
| `slot_mapping` | 每个 token 的 KV 槽位 |
| `block_tables` | 每个请求的块表 |

**例 6.7** 一个请求已有 10 个 token，本轮生成 1 个，`positions` 是多少？

解：`[10]`。`seq_lens` 变为 11。

**例 6.8** 两个请求本轮分别算 3 个和 1 个 token，`query_start_loc` 是什么？

解：`[0, 3, 4]`。第一个请求占 0 到 2，第二个占 3。

## 6.7 前向

模型逐层执行：

```
embedding
for layer in layers:
    attention
    mlp
final norm
lm_head
```

每层注意力调用后端：

```
AttentionBackend.forward(...)
```

后端按 `slot_mapping` 写 KV，按 `block_tables` 读取历史。

**例 6.9** prefill 与 decode 的前向有什么不同？

解：prefill 一次处理多个 query token，写入多个 KV；decode 只处理 1 个 query token，但读取整段历史 KV。

## 6.8 采样

```
Sampler(logits, sampling_metadata) -> sampled_token_ids
```

应用：

- temperature
- top-k、top-p
- 重复惩罚
- 随机种子
- 结构化输出掩码

**例 6.10** temperature 趋近 0 时，采样结果接近什么？

解：接近贪心，选概率最大的 token。

**例 6.11** 为什么采样要在设备侧做？

解：logits 很大（词表几万到十几万），搬到 CPU 再采样会增加传输开销。设备侧采样可以直接在 GPU/NPU 上完成。

## 6.9 更新与输出

`Scheduler.update_from_output()` 做：

1. 把新 token 追加到请求。
2. 更新 `num_computed_tokens` 与状态。
3. 检查停止条件。
4. 结束请求，释放块。
5. 生成 `EngineCoreOutput`。

停止条件：

- 生成到结束符。
- 达到 `max_tokens`。
- 命中停止字符串。
- 请求被取消。
- 长度达到模型上限。

`OutputProcessor` 与 `Detokenizer` 把 token 转成文本，支持流式增量返回。

**例 6.12** 请求被取消后，已生成的 token 还会返回吗？

解：取决于取消时机。已经完成的输出可能已经发送；未完成的输出会被丢弃，块被释放。

## 6.10 时序

```
add_request
    │
    ▼
Scheduler.schedule ──→ SchedulerOutput
    │   └─ KVCacheManager.allocate_slots
    ▼
Executor.execute_model
    │
    ▼
Worker → ModelRunner.execute_model
    │
    ├─→ AttentionBackend.forward
    │
    ▼
Executor.sample_tokens
    │
    ▼
Scheduler.update_from_output → EngineCoreOutput
    │
    ▼
OutputProcessor / Detokenizer → 文本
```

## 6.11 prefill 与 decode 的对比

| 项目 | prefill | decode |
|---|---|---|
| query 长度 | prompt 长度或分块上限 | 1 |
| KV 写入 | 多个 token | 1 个 token |
| KV 读取 | 当前 prompt | 整段历史 |
| 主要瓶颈 | 计算 | 访存与批大小 |
| 输出 | 首个 token | 后续 token |

**例 6.13** 为什么 decode 更受显存带宽限制？

解：每生成一个 token 都要读取整段 KV cache 与权重，计算量相对小，访存量大。

## 6.12 vllm-ascend 的介入点

| 阶段 | 插件位置 |
|---|---|
| 设备与后端选择 | `platform.py` |
| 注意力 kernel | `attention/` |
| 融合算子 | `ops/` |
| 图模式 | `compilation/` |
| 通信 | `distributed/` |

调度、块管理、请求生命周期仍由 vLLM 核心负责。

**例 6.14** 插件会改 `Scheduler.schedule()` 吗？

解：通常不会。调度是硬件无关的；插件替换的是执行层的 kernel、算子与通信。

## 常见错误

- 按旧版本类名查找，找不到。
- 认为 `execute_model` 处理一个请求。
- 忽略 `slot_mapping`，以为 KV 连续写。
- 在错误层寻找硬件代码。
- 认为采样在 CPU 与 NPU 上一定相同。
- 把 `query_start_loc` 当成 `seq_lens`。
- 认为 `add_request` 之后立刻开始计算。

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

<Quiz question="prefill 与 decode 的 query 长度有什么区别？">

prefill 一次多个 token，decode 通常 1 个。

</Quiz>

<Quiz question="为什么采样通常放在设备侧？">

避免把大 logits 搬到 CPU，减少传输开销。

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

<Choice
  question="两个请求本轮算 3 个和 1 个 token，query_start_loc 是？"
  :options="['[3, 1]', '[0, 3, 4]', '[0, 3, 1]', '[1, 3]']"
  :answer="1"
  explain="前缀和，末尾是总 token 数。"
/>

<Choice
  question="decode 的主要瓶颈通常是？"
  :options="['计算量', '显存带宽', '词表大小', '网络']"
  :answer="1"
  explain="每个 token 读取整段 KV 与权重，访存量相对计算量大。"
/>

<CodeRunner
  title="计算 decode 的位置"
  :height="180"
  expected="[10]"
  hint="past=10，T=1"
  code="import numpy as np&#10;past, T = 10, 1&#10;print(np.arange(T) + past)"
/>

<CodeRunner
  title="计算 query_start_loc"
  :height="180"
  expected="[0, 3, 4]"
  hint="长度 3 和 1，前缀和"
  code="import numpy as np&#10;lengths = [3, 1]&#10;print([0] + np.cumsum(lengths).tolist())"
/>

## 下一节

→ [7. 源码地图](/vllm/source-map)
