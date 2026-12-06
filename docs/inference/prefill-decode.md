# 1. 自回归、Prefill 与 Decode

## 学习目标

- 说明自回归生成的流程。
- 区分 prefill 与 decode 的计算特点。
- 计算总延迟与吞吐。
- 说明连续批处理与分块 prefill 的作用。

## 1.1 自回归生成

语言模型每次只预测一个 token，把新 token 接到末尾，再预测下一个。

```
输入 "今天天气"
→ 预测 "真"
输入 "今天天气真"
→ 预测 "好"
```

生成在遇到结束符或达到最大长度时停止。

**性质 1.1** 第 t 个 token 依赖前面所有 token，生成过程是串行的。这是 decode 延迟无法通过并行消除的原因。

## 1.2 两个阶段

| 阶段 | 一次处理 | 瓶颈 | 影响指标 |
|---|---|---|---|
| Prefill | 整段提示词，T 个 token | 计算 | TTFT |
| Decode | 1 个 token | 显存带宽 | TPOT |

**定义 1.1** TTFT 是首个 token 的延迟；TPOT 是之后每个输出 token 的平均耗时。

**例 1.1** 7B 模型 fp16，decode 每 token 需要读取多少数据？

解：`7×10^9 × 2 = 1.4×10^10` 字节，约 14 GB。

**例 1.2** 为什么 prefill 偏重计算？

解：权重只读一遍，却要完成 T 个 token 的计算。算术强度约为 T，T 较大时进入 compute-bound。

**例 1.3** 为什么 decode 偏重访存？

解：每生成一个 token 都要把全部权重读一遍，计算量只有约 `2 × 参数量`，算术强度约为 1，远低于硬件平衡点。

## 1.3 延迟与吞吐

**定义 1.2**

```
总延迟 ≈ TTFT + TPOT × (输出长度 − 1)
吞吐 = 每秒生成的 token 总数
```

**例 1.4** TTFT = 200 ms，TPOT = 20 ms，输出 100 个 token。

解：

```
200 + 20 × 99 = 2180 ms ≈ 2.18 s
```

**例 1.5** 批大小为 8，每步耗时 50 ms，每步每请求生成 1 个 token，吞吐是多少？

解：`8 / 0.05 = 160 token/s`。

## 1.4 连续批处理

静态批处理要等一批中最慢的请求完成。连续批处理每一步重新组批，完成的请求立即退出，新请求随时加入。

| 方式 | 设备利用率 | 单 token 延迟 |
|---|---|---|
| 静态批处理 | 低，短请求空等 | 稳定 |
| 连续批处理 | 高 | 批变大后上升 |

**性质 1.2** 批变大后 decode 从访存瓶颈转向计算瓶颈，单 token 耗时上升。这是吞吐与延迟的权衡。

**例 1.6** 批从 1 增加到 64，吞吐与 TPOT 如何变化？

解：在访存瓶颈区间，吞吐近似线性上升，TPOT 基本不变。接近或超过平衡点后，TPOT 开始明显上升。

## 1.5 分块 prefill

长提示词的 prefill 会长时间占用设备，导致其他请求的 TPOT 抖动。分块 prefill 把长提示词切成若干块，与 decode 交替执行。

```
不分块：[====== 长 prefill ======][decode][decode]
分块：  [prefill 块 1][decode][prefill 块 2][decode]
```

代价是 TTFT 略增，收益是 TPOT 更稳定。

**例 1.7** 提示词 4096 token，每块 1024，需要几个 prefill 块？

解：`4096 / 1024 = 4` 块。

## 1.6 常见错误

- 把 TTFT 当成总延迟。
- 只看吞吐，忽略单请求延迟。
- 认为增大 batch 一定能降低每 token 成本。
- 用同一套手段优化 prefill 与 decode。
- 认为分块 prefill 会减少总计算量。它只是改变调度顺序。

## 练习

<Quiz question="Prefill 与 decode 分别受什么限制？">

Prefill 偏重计算，decode 偏重访存。

</Quiz>

<Quiz question="TTFT=150ms、TPOT=10ms、输出 50 token，总延迟多少毫秒？" :keywords="['640']">

`150 + 10 × 49 = 640 ms`。

</Quiz>

<Quiz question="连续批处理为什么能提高吞吐？">

每一步重新组批，完成的请求立即退出，不用等最慢的请求。

</Quiz>

<Quiz question="分块 prefill 的代价与收益？">

代价是 TTFT 略增，收益是 TPOT 更稳定。

</Quiz>

<Choice
  question="decode 每生成一个 token 需要读取多少权重？"
  :options="['与 token 数成正比', '全部权重一遍', '只读当前层', '不读权重']"
  :answer="1"
  explain="每步都要完成一次完整前向。"
/>

<Choice
  question="批变大后，decode 的瓶颈会如何变化？"
  :options="['一直访存受限', '逐渐转向计算受限', '不变', '变成 IO 受限']"
  :answer="1"
  explain="算术强度约等于 batch，超过平衡点后转为 compute-bound。"
/>

## 下一节

→ [2. KV Cache 与 PagedAttention](/inference/kv-cache)
