# 3. PagedAttention 与 KV cache 管理

## 学习目标

- 说明连续 KV cache 的浪费来自哪里。
- 区分逻辑块、物理块、块表与槽位。
- 读懂 `allocate_slots` 覆盖的五段 token 与三个阶段。
- 说明 watermark、前缀缓存、逆序释放与写时复制。
- 计算一个序列需要多少块，以及前缀命中后还要重算多少。

## 3.1 连续分配的浪费

如果每个请求都预留一段连续显存放 KV，会出现三类浪费：

| 浪费 | 原因 |
|---|---|
| 预留浪费 | 按最大长度预留，实际生成很短 |
| 内部碎片 | 序列结束在块中间，剩余空间不能用 |
| 外部碎片 | 空闲显存总量够，但没有足够大的连续段 |

PagedAttention 的思路借用操作系统分页：把 KV 切成固定大小的块，逻辑上连续的序列可以放在物理上不连续的块里。

**例 3.1** 最大长度 4096，实际只生成 100 个 token，连续预留会浪费多少比例？

解：按 4096 预留，实际用 100，浪费约 `1 − 100/4096 ≈ 97.6%`。分页后只分配实际用到的块，最后一块最多浪费 `block_size − 1` 个 token 的空间。

## 3.2 逻辑块与物理块

**定义 3.1** 逻辑块是序列内部的编号，物理块是块池中的实际块。块表记录：

```
逻辑块 0 → 物理块 7
逻辑块 1 → 物理块 3
逻辑块 2 → 物理块 12
```

注意力计算时，query 的第 i 个 token 通过块表找到它所在的物理块，再从块里取 K、V。

**定义 3.2** `slot_mapping` 把每个待写入 token 映射到扁平 KV cache 的具体槽位。写入不要求连续。

**例 3.2** `block_size = 16`，序列有 40 个 token，需要几个逻辑块？

解：`ceil(40/16) = 3` 个。前两个块满，第三个块只用了 8 个位置。

**例 3.3** 逻辑块 2 对应物理块 12，块内偏移 5，物理槽位是多少？

解：`12 × 16 + 5 = 197`。

块大小的权衡：

- 块大：块表小，元数据少；最后一块的内部碎片大。
- 块小：碎片小；块表长，寻址与 kernel 开销大。

常见块大小是 16 或 32。

## 3.3 调度器看到的接口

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

**例 3.4** 为什么用「group 在外层」而不是「token 块在外层」？

解：不同 KV cache group 可能有不同的块大小。按 group 组织，未来给不同 group 不同 block_size 时不用改接口。

## 3.4 五段 token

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

**例 3.5** 已计算 100，前缀命中 32，新 token 8，需要覆盖多少 token 的块？

解：`100 + 32 + 8 = 140`。按块大小 16 计算，需要 `ceil(140/16) = 9` 个块。

**例 3.6** 为什么 `lookahead` 也要分配块？

解：投机解码会先写入草稿 token 的 KV，验证后再决定接受多少。草稿需要位置，不能等验证完再分配。

## 3.5 三个阶段

文档字符串：

```text
- Free unnecessary blocks in `comp` and check
   if we have sufficient free blocks.
- Handle prefix tokens (`comp + new_comp + ext_comp`).
- Allocate new blocks for tokens to be computed (`new + lookahead`).
```

1. 释放不再需要的块，例如滑动窗口外的 token，并检查空闲块是否足够。
2. 处理前缀：加入命中的块，为外部 token 分配块。
3. 为新 token 分配块。

先释放再分配，可以减少需要驱逐的块数。

**例 3.7** 滑动窗口只保留最近 1024 个 token，序列已经算了 2048 个。`comp` 里哪些块可以释放？

解：窗口外的前 1024 个 token 对应的块可以释放，窗口内的保留。

## 3.6 剩余块检查与 watermark

```python
num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(...)
available_blocks = self.block_pool.get_num_free_blocks() - reserved_blocks
required_blocks = num_blocks_to_allocate + watermark_blocks
if required_blocks - available_blocks > 0:
    return None
```

`watermark_blocks = int(watermark * num_blocks)`，只在接纳等待请求时生效，用于保留一部分空闲块，避免刚接纳就抢占。

`return None` 表示分配失败，调度器据此进入抢占流程。

**例 3.8** 空闲 100 块，需要 20 块，watermark 10，够吗？

解：`20 + 10 = 30 ≤ 100`，够。

**例 3.9** 如果不留 watermark，会发生什么？

解：请求刚被接纳就占满所有块，下一步 decode 需要新块时立刻触发抢占，产生抖动。

## 3.7 前缀缓存查找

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

**例 3.10** 提示词 512 token，全部命中时实际重算多少？

解：最多命中 511 个 token，最后一个重算。前缀缓存只保存完整块，所以按块大小 16 对齐后，可能重算最后 16 个 token，而不是只重算 1 个。

**例 3.11** 为什么不能直接复用最后一个 token 的 logits？

解：最后一个 token 的 logits 依赖它之前所有 token 的 KV。复用它需要把「上一轮算出的 logits」也缓存下来，而生成时每一步的 logits 都可能不同；标准实现选择重算最后一块。

## 3.8 释放顺序

```python
def free(self, request):
    """Free the blocks allocated for the request.
    We free the blocks in reverse order so that the tail blocks are evicted
    first when caching is enabled.
    """
    self.coordinator.free(request)
```

逆序释放，让尾部件先进入空闲队列、先被驱逐，从而保留前缀块。

**例 3.12** 序列有块 7、3、12，逆序释放的顺序是什么？

解：12、3、7。块 12 是尾部，最先被驱逐；块 7 是前缀，最后被驱逐。

## 3.9 写时复制

并行采样或 beam search 时，多个分支共享前缀。写入前必须复制。

```python
def take_kv_cache_block_copies(self):
    pending = []
    for mgr in self.coordinator.single_type_managers:
        pending.extend(mgr.take_pending_cow_copies())
    ...
```

引用计数为 1 时可以直接写，大于 1 时先复制。

**例 3.13** 两个分支共享一个块，引用计数是多少？谁需要复制？

解：引用计数为 2。任一分支要写入时，先复制出一份，再在副本上写。

## 3.10 与其他机制的配合

- 滑动窗口：窗口外的块可以释放，减少显存。
- Mamba：状态块必须在固定边界保存，分块位置按块对齐。
- 外部 KV 连接器：`ext_comp` 表示已经由连接器写入的 token，本地不再计算。
- 投机解码：`lookahead` 预留草稿位置。
- 多模态编码器：编码器缓存单独管理，不占 KV 块。

## 常见错误

- 认为 `allocate_slots` 只分配新 token 的块。
- 认为分配失败会抛异常。它返回 `None`。
- 忽略 watermark，导致频繁抢占。
- 认为全部命中时不需要计算。
- 按任意顺序释放块。
- 把逻辑块号当成物理地址。
- 忘记 `slot_mapping`，以为 KV 连续写。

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

<Quiz question="block_size=16，40 个 token 需要几个块？" :keywords="['3']">

`ceil(40/16) = 3`。

</Quiz>

<Quiz question="逻辑块 2、物理块 12、块内偏移 5，槽位是多少？" :keywords="['197']">

`12 × 16 + 5 = 197`。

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

<Choice
  question="前缀缓存只保存什么？"
  :options="['所有 token', '完整块', '最后一个 token', '只保存 prompt']"
  :answer="1"
  explain="完整块才能计算稳定的块哈希。"
/>

<Choice
  question="写时复制的触发条件？"
  :options="['引用计数为 1', '引用计数大于 1 且要写', '块为空', '块有哈希']"
  :answer="1"
  explain="共享块被多个分支引用，写入前必须复制。"
/>

<CodeRunner
  title="计算块数与槽位"
  :height="200"
  expected="3&#10;197"
  hint="ceil(40/16)，再用 12*16+5"
  code="import math&#10;print(math.ceil(40 / 16))&#10;print(12 * 16 + 5)"
/>

## 下一节

→ [4. 块池内部实现](/vllm/block-pool)
