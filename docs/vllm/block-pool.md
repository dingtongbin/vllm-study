# 4. 块池内部实现

## 学习目标

- 说明 `KVCacheBlock` 的字段与作用。
- 理解空闲队列为什么用双向链表。
- 说明哈希表存块编号而不是块对象的原因。
- 用六条不变量检查自己的理解。

## 4.1 KVCacheBlock

每个块是一个对象，不是一段裸内存。

| 字段 | 含义 |
|---|---|
| `block_id` | 块编号，同时是显存位置 |
| `ref_cnt` | 引用计数 |
| `block_hash` | 内容哈希，未缓存时为 None |
| `block_hash_num_tokens` | 哈希覆盖的 token 数 |
| `is_null` | 是否为占位块 |
| `prev_free_block` / `next_free_block` | 空闲队列指针 |

`block_hash` 为 None 表示还没进入前缀缓存。写入完整内容并计算哈希后，它才能被共享。

## 4.2 空闲队列

```python
self.free_block_queue = FreeKVCacheBlockQueue(self.blocks)
```

双向链表，不是列表。原因：分配、释放、命中摘除都要 O(1)。

- `popleft_n(n)`：从头部取 n 个块，用于分配。
- `append_n(blocks)`：追加到尾部，最后被分配。
- `prepend_n(blocks)`：插入头部，最先被分配。
- `remove(block)`：从链表摘除。

队列头部是下一个被分配的块，尾部是最后被分配的块。

## 4.3 哈希索引

```python
self.cached_block_hash_to_block = BlockHashToBlockMap(self.blocks)
```

把「块哈希 + group id」映射到块编号。映射的是块编号，不是块对象。注释说明原因：Python 的循环垃圾回收不会追踪只含整数和字节的字典。

同一个哈希可能对应多个块。代码不去重，因为要保证已分配的块编号不变，否则块表无法只追加。

## 4.4 null 块

```python
self.null_block = self.free_block_queue.popleft()
self.null_block.is_null = True
```

0 号块保留为占位块，表示「没有块」。它的引用计数不维护，释放时跳过。

## 4.5 分配

```python
def get_new_blocks(self, num_blocks):
    if num_blocks > self.get_num_free_blocks():
        raise ValueError(...)

    ret = self.free_block_queue.popleft_n(num_blocks)

    for block in ret:
        if block.block_hash is not None:
            self._maybe_evict_cached_block(block)
        assert block.ref_cnt == 0
        block.ref_cnt = 1
    return ret
```

三个动作：从头部取块、驱逐旧哈希、引用计数置 1。

断言 `ref_cnt == 0` 是不变量：空闲队列中的块引用计数必须为 0。

**例 4.1** 取 3 个块，其中一个有哈希，会发生什么？

解：该块的哈希被移除，三个块的引用计数都置 1。

## 4.6 命中

```python
def touch(self, blocks):
    for block in blocks:
        if block.is_null:
            continue
        if block.ref_cnt == 0:
            self.free_block_queue.remove(block)
        block.ref_cnt += 1
```

关键在 `ref_cnt == 0` 时先移出空闲队列，否则会被 `get_new_blocks` 分配走。

**例 4.2** 命中一个仍在空闲队列中的块，不调用 touch 会怎样？

解：它可能被分配出去覆盖，正在使用的前缀数据被破坏。

## 4.7 释放

```python
block.ref_cnt -= 1
if block.ref_cnt == 0:
    if block.block_hash is None or not self.enable_caching or evict_first:
        blocks_to_evict_first.append(block)
    else:
        blocks_to_evict_last.append(block)

self.free_block_queue.prepend_n(blocks_to_evict_first)
self.free_block_queue.append_n(blocks_to_evict_last)
```

两种块分开处理：

| 类型 | 位置 | 原因 |
|---|---|---|
| 无哈希块 | 头部 | LIFO 复用，显存局部性好 |
| 有哈希块 | 尾部 | FIFO，LRU 驱逐，保留命中率 |

**例 4.3** 刚释放的无哈希块，下一次分配会拿到它吗？

解：会。它被插到队头，下一个被分配。

## 4.8 驱逐

```python
def _maybe_evict_cached_block(self, block):
    evicted_hashes = self._remove_cached_block_hashes(block)
    if not evicted_hashes:
        return False
    self._emit_block_removed_events(evicted_hashes)
    return True
```

驱逐只把块从哈希表删除，块本身仍在池中，只是不再能命中。

## 4.9 缓存满块

```python
for i, blk in enumerate(new_full_blocks):
    if blk.is_null or (block_mask is not None and not block_mask[i]):
        continue
    self._insert_block_hash(block_hash_with_group_id, blk, num_tokens=...)
```

要点：只缓存完整块；哈希带 group id；跳过 null 与掩码排除的块；部分块升级为完整块时先删旧哈希。

## 4.10 可写性与重置

```python
def is_block_writable(self, block):
    return not block.is_null and block.ref_cnt == 1 and block.block_hash is None
```

三个条件同时成立才能原地写。

```python
def reset_prefix_cache(self):
    num_used_blocks = self.num_gpu_blocks - self.get_num_free_blocks()
    if num_used_blocks != 1:
        return False
```

只有所有块都已释放（只剩 null 块）时才能重置。

## 4.11 六条不变量

1. `ref_cnt == 0` 的块一定在空闲队列。
2. `ref_cnt > 0` 的块一定不在。
3. 有哈希的块可被多个请求共享。
4. 只有 `ref_cnt == 1` 且无哈希才能原地写。
5. 队头是下一个分配的块，队尾是最晚驱逐的块。
6. null 块不参与引用计数。

## 常见错误

- 认为释放立刻清除哈希。
- 命中时忘记 touch。
- 认为空闲队列是普通列表。
- 认为所有释放的块都排队尾。
- 遍历时忽略 null 块。

## 练习

<Quiz question="ref_cnt 与空闲队列的关系？">

`ref_cnt == 0` 在空闲队列，`ref_cnt > 0` 不在。

</Quiz>

<Quiz question="为什么无哈希块放队头，有哈希块放队尾？">

队头 LIFO 复用，局部性好；队尾 FIFO，LRU 保留命中率。

</Quiz>

<Quiz question="块可原地写的三个条件？">

非 null、引用计数为 1、无哈希。

</Quiz>

<Quiz question="reset_prefix_cache 成功的条件？" :keywords="['只剩 null', '1']">

除 null 块外全部释放，即 used_blocks == 1。

</Quiz>

<Choice
  question="命中时为什么要 touch？"
  :options="['统计', '增加引用并移出空闲队列', '计算哈希', '触发图捕获']"
  :answer="1"
  explain="否则块会被分配走。"
/>

<Choice
  question="空闲队列为什么用双向链表？"
  :options="['节省内存', '支持 O(1) 摘除与两端插入', '方便排序', '支持多线程']"
  :answer="1"
  explain="分配、释放、命中摘除都需要常数时间。"
/>

## 下一节

→ [5. 注意力后端接口](/vllm/attention-backend)
