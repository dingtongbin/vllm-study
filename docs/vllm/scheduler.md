# 2. 调度器

## 学习目标

- 说明调度器的基本假设：没有 prefill 阶段与 decode 阶段。
- 说明 token 预算、输入预算与草稿槽位。
- 读懂运行队列的调度与抢占。
- 说明等待队列与分块 prefill。

## 2.1 调度器的假设

源码开头有一段注释：

```python
# There's no "decoding phase" nor "prefill phase" in the scheduler.
# Each request just has the num_computed_tokens and
# num_tokens_with_spec.
# At each step, the scheduler tries to assign tokens to the requests
# so that each request's num_computed_tokens can catch up its
# num_tokens_with_spec.
```

每个请求只有两个量：已经算了多少（`num_computed_tokens`）与总共要算多少（`num_tokens_with_spec`）。调度就是分配一部分 token，让前者追上后者。

prefill 只是差值很大，decode 只是差值为 1。

## 2.2 三个预算

```python
token_budget = self.max_num_scheduled_tokens
input_budget = self.scheduler_config.max_num_batched_tokens
draft_slots = spec.max_num_new_slots_for_drafting if spec is not None else 0
```

| 变量 | 作用 |
|---|---|
| `token_budget` | 本步还能安排多少 token |
| `input_budget` | 本步输入的 token 上限 |
| `draft_slots` | 投机解码预留的槽位 |

**例 2.1** `max_num_batched_tokens = 8192`，已安排 8000，还能安排多少？

解：192。

## 2.3 三个队列

```python
self.waiting = create_request_queue(...)
self.kv_holding_waiting = create_request_queue(...)
self.async_kv_waiting = create_request_queue(...)
self.running: list[Request] = []
```

- `waiting`：普通等待。
- `kv_holding_waiting`：已持有 KV 块的等待请求，必须先处理，否则会被后面分配失败的请求堵住。
- `async_kv_waiting`：等待异步加载 KV 的请求。
- `running`：正在运行。

顺序：先 `running`，再 `kv_holding_waiting`，再 `waiting`。

## 2.4 运行队列

```python
req_index = 0
while req_index < len(self.running) and token_budget > 0:
    request = self.running[req_index]
    num_new_tokens = (
        request.num_tokens_with_spec
        + request.num_output_placeholders
        - request.num_computed_tokens
    )
    if 0 < long_prefill_token_threshold < num_new_tokens:
        num_new_tokens = long_prefill_token_threshold
    num_new_tokens = min(num_new_tokens, token_budget, input_budget - draft_slots)
    num_new_tokens = min(
        num_new_tokens,
        self.max_model_len - request.num_computed_tokens - 1,
    )
```

逐行解释：

1. 差值是还欠多少 token。
2. 长请求一次最多吃 `long_prefill_token_threshold`，避免饿死其他请求。
3. 受两个预算限制。
4. 受模型最大长度限制，并为采样 token 预留 1 个位置。

**例 2.2** 差值 512，预算 256，模型长度限制还剩 100，最终安排多少？

解：取三者最小值 100。

## 2.5 分配与抢占

```python
while True:
    new_blocks = self.kv_cache_manager.allocate_slots(request, num_new_tokens, ...)
    if new_blocks is not None:
        break

    if self.policy == SchedulingPolicy.PRIORITY:
        preempted_req = max(self.running, key=lambda r: (r.priority, r.arrival_time))
    else:
        preempted_req = self.running[-1]

    self._preempt_request(preempted_req, ...)
    if preempted_req == request:
        break
```

逻辑：

1. 尝试分配块。
2. 失败时选一个受害者。
3. FCFS 选 `running[-1]`，即最后进入的请求。
4. PRIORITY 选优先级最低、到达最晚的请求。
5. 受害者就是自己时退出，当前请求也无法调度。

**例 2.3** 三个请求按到达顺序 A、B、C 在运行，分配失败时 FCFS 会抢占谁？

解：C。

## 2.6 等待队列

运行队列处理完后处理等待队列。等待请求先做前缀缓存查找：

```python
computed_blocks, num_new_computed_tokens, ... = self._get_local_prefix_cache_hit(request)
```

命中后 `num_computed_tokens` 直接增加，只需算剩余部分。等待请求的 `num_new_tokens` 还受分块上限限制。

**例 2.4** 提示词 4096，本步预算 1024，会怎样？

解：只 prefill 1024 个 token，请求保持等待，后续步骤继续。

## 2.7 边界情况

- `num_new_tokens == 0`：跳过该请求，`continue` 而不是 `break`，让后面的请求有机会。
- 编码器输入预算：多模态模型额外计算。
- Mamba 层：状态必须在块边界保存，分块位置按块对齐。
- 投机解码：草稿槽位计入输入预算。
- 流水线并行：每步微批数量受限。

## 2.8 常见错误

- 认为调度器分 prefill 阶段和 decode 阶段。
- 认为 `running` 里的请求本步一定被调度。
- 认为抢占只发生在等待队列。
- 忽略 `input_budget` 与 `token_budget` 的区别。

## 练习

<Quiz question="调度器用什么量描述请求进度？">

`num_computed_tokens` 与 `num_tokens_with_spec`。

</Quiz>

<Quiz question="FCFS 分配失败时抢占哪个请求？" :keywords="['running[-1]', '最后一个']">

`running[-1]`，最后进入运行队列的请求。

</Quiz>

<Quiz question="num_new_tokens 为 0 时为什么 continue？">

不严格遵循 FCFS，让后面的请求有机会被调度。

</Quiz>

<Choice
  question="token_budget 与 input_budget 的关系？"
  :options="['相同', '前者限制调度，后者限制输入', '后者更小', '前者只用于 decode']"
  :answer="1"
  explain="两者通常同值，但可以分开配置。"
/>

<Choice
  question="kv_holding_waiting 为什么必须先于 waiting 处理？"
  :options="['优先级更高', '避免持有块的请求被堵住', '块更大', '计算更快']"
  :answer="1"
  explain="否则一个持有块的请求会排在分配失败的请求后面。"
/>

## 下一节

→ [3. PagedAttention 与 KV cache 管理](/vllm/paged-attention)
