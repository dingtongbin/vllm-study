# 2. 调度器

## 学习目标

- 说明调度器的基本假设：没有独立的 prefill 阶段与 decode 阶段。
- 说明 token 预算、输入预算、草稿槽位与最大活跃请求数。
- 读懂运行队列的调度、分配失败与抢占。
- 说明等待队列的顺序、前缀缓存与分块 prefill。
- 说明抢占在 V1 中为什么是「重算」而不是「换出」。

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

每个请求只有两个核心量：

| 量 | 含义 |
|---|---|
| `num_computed_tokens` | 已经算过、KV 已写入的 token 数 |
| `num_tokens_with_spec` | prompt、已生成 token 与投机草稿 token 的总数 |

调度就是分配一部分 token，让前者追上后者。

```
prefill：差值很大
decode：差值通常为 1
分块 prefill：差值介于两者之间
```

**例 2.1** prompt 有 512 个 token，还没开始算，差值是多大？

解：`512 − 0 = 512`。如果预算只有 128，本轮只能算 128 个。

## 2.2 四个预算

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
| `max_num_active_reqs` | 本步最多同时处理多少请求 |

`max_num_scheduled_tokens` 未配置时通常等于 `max_num_batched_tokens`。

**例 2.2** `max_num_batched_tokens = 8192`，已安排 8000，还能安排多少？

解：192。

**例 2.3** 预算还剩 256，但 `input_budget - draft_slots` 只剩 128，最终最多安排多少？

解：128。取两者较小值。

## 2.3 请求队列

```python
self.waiting = create_request_queue(...)
self.kv_holding_waiting = create_request_queue(...)
self.async_kv_waiting = create_request_queue(...)
self.running: list[Request] = []
```

- `waiting`：普通等待。
- `kv_holding_waiting`：已经持有 KV 块的等待请求。必须先处理，否则会被后面分配失败的请求堵住。
- `async_kv_waiting`：等待异步加载 KV 的请求。
- `running`：正在运行。

调度顺序：

```
running
  ↓
kv_holding_waiting
  ↓
async_kv_waiting / waiting（按队列头部状态选择）
```

**例 2.4** 为什么持有块的等待请求必须优先？

解：它已经占用块，如果排在分配失败的请求后面，后面的请求会一直阻塞，形成队头阻塞。

## 2.4 运行队列

简化后的循环：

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
        self.max_model_len
        - request.num_computed_tokens
        - self.num_sampled_tokens_per_step,
    )
```

逐行解释：

1. 差值是「还欠多少 token」。`num_output_placeholders` 是异步调度中已经在途、尚未确认的输出占位。
2. 长请求一次最多吃 `long_prefill_token_threshold`，避免饿死其他请求。
3. 受 token 预算与输入预算限制。
4. 受模型最大长度限制，并为采样 token 预留位置。

`long_prefill_token_threshold` 可以是固定值，也可以根据当前请求数自适应。只有一个请求时，没有必要限制它。

**例 2.5** 差值 512，预算 256，模型长度限制还剩 100，最终安排多少？

解：取三者最小值 100。

**例 2.6** 为什么 `num_new_tokens` 可能为 0？

解：模型长度已经到达上限，或者预算被其他请求用完。为 0 时跳过该请求，`continue` 而不是 `break`，让后面的短请求有机会被调度。

## 2.5 分配与抢占

```python
while True:
    new_blocks = self.kv_cache_manager.allocate_slots(request, num_new_tokens, ...)
    if new_blocks is not None:
        break

    if self.policy == SchedulingPolicy.PRIORITY:
        preempted_req = max(
            self.running,
            key=lambda r: (r.priority, r.arrival_time),
        )
    else:
        preempted_req = self.running[-1]

    self._preempt_request(preempted_req, ...)
    if preempted_req == request:
        break
```

逻辑：

1. 尝试分配块。
2. 失败时选一个受害者。
3. FCFS 选 `running[-1]`，即运行队列末尾的请求。
4. PRIORITY 选 `priority` 数值最大（优先级最低）、到达最晚的请求。
5. 受害者就是自己时退出，当前请求也无法调度。

`_preempt_request` 的关键动作：

```python
self._free_request_blocks(request)
request.status = RequestStatus.PREEMPTED
request.num_computed_tokens = 0
self.waiting.prepend_request(request)
```

**例 2.7** 三个请求按到达顺序 A、B、C 在运行，分配失败时 FCFS 会抢占谁？

解：C。

**例 2.8** 被抢占的请求恢复时，需要重新计算哪些 token？

解：`num_computed_tokens` 被清零，prompt 与已生成 token 都要重新 prefill。这是 V1 抢占的代价。

## 2.6 等待队列与分块 prefill

运行队列处理完后处理等待队列。等待请求先做前缀缓存查找：

```python
computed_blocks, num_new_computed_tokens, ... = (
    self._get_local_prefix_cache_hit(request)
)
```

命中后 `num_computed_tokens` 直接增加，只需算剩余部分。等待请求的 `num_new_tokens` 还受分块上限限制。

**例 2.9** 提示词 4096，本步预算 1024，会怎样？

解：只 prefill 1024 个 token，请求保持等待或运行状态，后续步骤继续。

分块 prefill 的意义：

1. 长 prompt 不会独占整个 batch。
2. decode 请求可以插入，降低首 token 之后的延迟。
3. 调度器可以用同一套 token 预算处理两种请求。

## 2.7 边界情况

- `num_new_tokens == 0`：跳过该请求，`continue` 而不是 `break`。
- 编码器输入预算：多模态模型额外计算。
- Mamba 层：状态必须在块边界保存，分块位置按块对齐。
- 投机解码：草稿槽位计入输入预算。
- 流水线并行：每步微批数量受限，`pp_microbatch_cap` 会压缩预算。
- 暂停状态：`PAUSED_ALL` 时预算置 0，`PAUSED_NEW` 只允许持有块的请求。
- 异步调度：`num_output_placeholders` 记录在途输出，避免重复计算。

**例 2.10** 为什么 Mamba 层要求分块位置按块对齐？

解：Mamba 的循环状态在固定块边界保存与恢复，切在块中间会导致状态无法正确衔接。

## 常见错误

- 认为调度器分 prefill 阶段和 decode 阶段。
- 认为 `running` 里的请求本步一定被调度。
- 认为抢占只发生在等待队列。
- 忽略 `input_budget` 与 `token_budget` 的区别。
- 认为抢占会把 KV 换到 CPU。
- 认为 `num_new_tokens` 为 0 时应该 `break`。
- 忽略 `num_output_placeholders`，把异步在途 token 少算。

## 练习

<Quiz question="调度器用什么量描述请求进度？">

`num_computed_tokens` 与 `num_tokens_with_spec`。

</Quiz>

<Quiz question="FCFS 分配失败时抢占哪个请求？" :keywords="['running[-1]', '最后一个']">

`running[-1]`，运行队列末尾的请求。

</Quiz>

<Quiz question="num_new_tokens 为 0 时为什么 continue？">

不严格遵循 FCFS，让后面的请求有机会被调度。

</Quiz>

<Quiz question="V1 抢占后 KV 还在吗？">

不在。块被释放，`num_computed_tokens` 清零，恢复后重算。

</Quiz>

<Quiz question="PRIORITY 策略抢占哪种请求？">

`priority` 数值最大（优先级最低）、到达最晚的请求。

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

<Choice
  question="分块 prefill 的主要目的是？"
  :options="['减少参数量', '避免长 prompt 独占 batch', '提高精度', '减少词表']"
  :answer="1"
  explain="长 prompt 分多次算，decode 请求可以插入。"
/>

<Choice
  question="异步调度中 num_output_placeholders 表示什么？"
  :options="['已经确认的输出', '在途、尚未确认的输出占位', '输入长度', '块数量']"
  :answer="1"
  explain="避免把在途 token 重复计算或漏算。"
/>

<CodeRunner
  title="计算可用输入预算"
  :height="180"
  expected="128"
  hint="max_num_batched_tokens - 已用 - draft_slots"
  code="max_num_batched_tokens = 8192&#10;used = 8000&#10;draft_slots = 64&#10;print(max_num_batched_tokens - used - draft_slots)"
/>

## 下一节

→ [3. PagedAttention 与 KV cache 管理](/vllm/paged-attention)
