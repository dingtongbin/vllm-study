# 3. PagedAttention 与 KV cache 管理

## 学习目标

- 说明调度器与 KV 管理器之间的接口。
- 读懂一次分配覆盖的四段 token。
- 说明分配的三个阶段与 watermark。
- 说明前缀缓存为什么重算最后一个 token。

## 3.1 调度器看到的接口

```python
@dataclass
class KVCacheBlocks:
    """The allocation result of KVCacheManager, work as the interface between
    Scheduler and KVCacheManager, to hide KVCacheManager's internal data
    structure from the Scheduler.
    """
    blocks: tuple[Sequence[KVCacheBlock], ...]
```

`blocks[i][j]` 是第 i 个 KV cache group 的第 j 个块。调度器只取块号，不需要知道块池、哈希、引用计数。

## 3.2 四段 token

`allocate_slots` 的文档字符串给出布局：

```
----------------------------------------------------------------------
| < comp > | < new_comp > | < ext_comp >  | < new >  | < lookahead > |
----------------------------------------------------------------------
```

| 缩写 | 含义 |
|---|---|
| `comp` | 已计算的 token |
| `new_comp` | 本次前缀命中的 token |
| `ext_comp` | 外部 KV 连接器提供的 token |
| `new` | 本次要计算的 token |
| `lookahead` | 投机解码预留 |

**例 3.1** 已计算 100，前缀命中 32，新 token 8，需要覆盖多少 token 的块？

解：`100 + 32 + 8 = 140`。

## 3.3 三个阶段

文档字符串：

```text
- Free unnecessary blocks in `comp` and check
   if we have sufficient free blocks.
- Handle prefix tokens (`comp + new_comp + ext_comp`).
- Allocate new blocks for tokens to be computed (`new + lookahead`).
```

1. 释放不再需要的块，例如滑动窗口外的 token。
2. 处理前缀：加入命中的块，为外部 token 分配块。
3. 为新 token 分配块。

先释放再分配，可以减少需要驱逐的块数。

## 3.4 剩余块检查与 watermark

```python
num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(...)
available_blocks = self.block_pool.get_num_free_blocks() - reserved_blocks
required_blocks = num_blocks_to_allocate + watermark_blocks
if required_blocks - available_blocks > 0:
    return None
```

`watermark_blocks = int(watermark * num_blocks)`，只在接纳等待请求时生效，用于保留一部分空闲块，避免刚接纳就抢占。

`return None` 表示分配失败，调度器据此进入抢占流程。

**例 3.2** 空闲 100 块，需要 20 块，watermark 10，够吗？

解：`20 + 10 = 30 < 100`，够。

## 3.5 前缀缓存查找

```python
max_cache_hit_length = request.get_max_cache_hit_length(...)
computed_blocks, num_new_computed_tokens, num_uncached = (
    self.coordinator.find_longest_cache_hit(...)
)
```

关键注释：

```python
# When all tokens hit the cache, we must recompute the last token
# to obtain logits. Thus, set max_cache_hit_length to prompt_length - 1.
```

即使全部命中，也要重算最后一个 token，因为需要它的 logits 采样。这是前缀缓存的硬约束。

**例 3.3** 提示词 512 token，全部命中时实际重算多少？

解：`512 − 511 = 1` 个 token，即最后一个。

## 3.6 释放

```python
def free(self, request):
    """Free the blocks allocated for the request.
    We free the blocks in reverse order so that the tail blocks are evicted
    first when caching is enabled.
    """
    self.coordinator.free(request)
```

逆序释放，让尾部件先进入空闲队列、先被驱逐，从而保留前缀块。

## 3.7 写时复制

并行采样或 beam search 时，多个分支共享前缀。写入前必须复制。

```python
def take_kv_cache_block_copies(self):
    pending = []
    for mgr in self.coordinator.single_type_managers:
        pending.extend(mgr.take_pending_cow_copies())
    ...
```

引用计数为 1 时可以直接写，大于 1 时先复制。

## 3.8 常见错误

- 认为 `allocate_slots` 只分配新 token 的块。
- 认为分配失败会抛异常。它返回 `None`。
- 忽略 watermark，导致频繁抢占。
- 认为全部命中时不需要计算。
- 按任意顺序释放块。

## 练习

<Quiz question="allocate_slots 分配哪几段 token 的块？">

已计算、前缀命中、外部 token、新 token、投机预留。

</Quiz>

<Quiz question="为什么全部命中时仍要重算最后一个 token？" :keywords="['logits']">

需要最后一个 token 的 logits 来采样。

</Quiz>

<Quiz question="free 为什么逆序释放？">

让尾部件先被驱逐，保留前缀块，提高命中率。

</Quiz>

<Choice
  question="allocate_slots 失败时返回什么？"
  :options="['异常', 'None', '空列表', '无限重试']"
  :answer="1"
  explain="返回 None，由调度器决定是否抢占。"
/>

<Choice
  question="watermark 的作用？"
  :options="['限制模型长度', '保留空闲块避免频繁抢占', '限制批大小', '标记坏块']"
  :answer="1"
  explain="接纳请求时保留一部分空闲块。"
/>

## 下一节

→ [4. 块池内部实现](/vllm/block-pool)
