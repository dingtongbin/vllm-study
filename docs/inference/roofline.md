# 4. 性能模型

## 学习目标

- 计算矩阵乘的 FLOPs。
- 计算算术强度与硬件平衡点。
- 判断 kernel 是计算瓶颈还是访存瓶颈。
- 估算 decode 的理论延迟与临界批大小。

## 4.1 FLOPs

**定义 4.1** FLOPs 是浮点运算次数。矩阵乘 `(m,n) @ (n,p)` 需要 `2·m·n·p` 次。

**例 4.1** 计算 `4096 × 4096` 乘 `4096 × 4096`。

解：

```
2 × 4096^3 = 1.37 × 10^11
```

约 137 GFLOP。

**例 4.2** 7B 模型每生成一个 token 约需多少 FLOPs？

解：约 `2 × 参数量 = 1.4 × 10^10`，即 14 GFLOP。

## 4.2 带宽

**定义 4.2** 带宽是每秒能从显存搬运的字节数，单位 GB/s 或 TB/s。

**例 4.3** 7B 模型 fp16，权重 14 GB，带宽 2 TB/s，读取一遍需要多久？

解：`14 GB / 2 TB/s = 7 ms`。

## 4.3 算术强度

**定义 4.3**

```
算术强度 = FLOPs / 搬运的字节数
```

表示每搬 1 字节做了多少次运算。

**例 4.4** 7B 模型 fp16，batch=1 时 decode 的算术强度。

解：每 token 计算 `1.4×10^10` FLOPs，读取 `1.4×10^10` 字节。

```
算术强度 = 1
```

## 4.4 平衡点

**定义 4.4**

```
平衡点 = 峰值算力 / 峰值带宽
```

**例 4.5** A100：312 TFLOPS，2 TB/s。

解：

```
312×10^12 / 2×10^12 = 156 FLOP/字节
```

算术强度低于 156 时为 memory-bound，高于时为 compute-bound。

## 4.5 判断与优化

| 类型 | 现象 | 优化方向 |
|---|---|---|
| memory-bound | 算力利用率低，带宽打满 | 量化、GQA、增大 batch、融合 |
| compute-bound | 带宽空闲，算力打满 | 提高矩阵乘效率、tiling、并行 |

**例 4.6** decode 的算术强度为 1，属于哪类？

解：1 < 156，memory-bound。

**例 4.7** prefill 的 T = 1024，属于哪类？

解：算术强度约为 1024 > 156，compute-bound。

## 4.6 临界批大小

Decode 时一次读取的权重可以服务 batch 个 token，算术强度约等于 batch。

**例 4.8** A100 上 7B fp16，batch 为多少时进入 compute-bound？

解：需要算术强度达到 156，即 batch 约为 156。

```python
print(round(312e12 / 2e12))   # 156
```

**例 4.9** batch=64 时处于哪个区间？

解：64 < 156，仍是 memory-bound，增大 batch 主要提高吞吐，延迟变化不大。

## 4.7 理论延迟

**例 4.10** 7B fp16 在 A100 上 decode 每 token 的理论时间。

解：

```
14 GB / 2 TB/s = 7 ms
```

对应约 `1/0.007 ≈ 143 token/s`。

```python
params, bpe, bw = 7e9, 2, 2e12
t = params * bpe / bw
print(round(1 / t))   # 143
```

## 4.8 常见错误

- 只看 FLOPs，忽略带宽。
- 用算力优化 decode，实际瓶颈在访存。
- 忽略 batch 对算术强度的影响。
- 把理论延迟当成实际延迟，忽略调度与通信。
- 忘记 prefill 与 decode 的瓶颈不同。

## 练习

<Quiz question="写出算术强度的定义。" :keywords="['flops', '字节']">

`FLOPs / 搬运的字节数`。

</Quiz>

<Quiz question="7B fp16 在 batch=1 时 decode 的算术强度约为多少？" :keywords="['1']">

约为 1 FLOP/字节。

</Quiz>

<Quiz question="A100 的平衡点约为多少？" :keywords="['156']">

`312e12 / 2e12 ≈ 156`。

</Quiz>

<Quiz question="A100 上 7B fp16 的 decode 在 batch 约为多少时进入 compute-bound？" :keywords="['156']">

约 156。

</Quiz>

<Choice
  question="算术强度低于平衡点时属于？"
  :options="['compute-bound', 'memory-bound', '两者都不是', '取决于精度']"
  :answer="1"
  explain="算力用不满，时间花在搬数据。"
/>

<Choice
  question="对 memory-bound 的 decode，哪种优化有效？"
  :options="['增加计算单元', '量化以减少字节', '提高时钟频率', '增加层数']"
  :answer="1"
  explain="瓶颈是字节数，减少读取量才有效。"
/>

<CodeRunner
  title="估算 decode 的理论上限"
  :height="190"
  expected="143"
  hint="参数 7e9，fp16 每参数 2 字节，带宽 2e12"
  code="params, bpe, bw = 7e9, 2, 2e12&#10;print(round(1 / (params * bpe / bw)))"
/>

## 下一部分

→ [vLLM](/vllm/architecture)
