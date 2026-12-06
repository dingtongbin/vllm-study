# 4. 部署

## 学习目标

- 说明常见的部署形态。
- 配置启动参数并解释其作用。
- 设计健康检查与监控。
- 根据显存估算并发与副本数。

## 4.1 部署形态

| 形态 | 适用 |
|---|---|
| 单机单卡 | 小模型、开发测试 |
| 单机多卡 | 中等模型，张量并行 |
| 多机多卡 | 大模型，张量并行加流水线并行 |
| 多副本 | 高并发，负载均衡 |

**例 4.1** 70B 模型 fp16 需要约 140 GB 权重，单卡 64 GB 放不下，怎么办？

解：使用张量并行，例如 4 卡，每卡约 35 GB。

## 4.2 启动参数

| 参数 | 作用 |
|---|---|
| `--model` | 模型路径或名称 |
| `--dtype` | 数据类型，如 float16、bfloat16 |
| `--max-model-len` | 最大序列长度 |
| `--gpu-memory-utilization` | 允许使用的显存比例 |
| `--tensor-parallel-size` | 张量并行卡数 |
| `--enable-prefix-caching` | 开启前缀缓存 |

**例 4.2** `--gpu-memory-utilization 0.9` 的含义？

解：vLLM 最多使用 90% 显存，剩余留给系统与其他进程。

**例 4.3** `--max-model-len` 设得过大有什么风险？

解：KV cache 按最大长度预留，可能挤占并发能力，甚至启动失败。

## 4.3 接口

vLLM 提供 OpenAI 兼容接口：

```bash
python -m vllm.entrypoints.openai.api_server \
  --model <模型> \
  --port 8000
```

```bash
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"<模型>","prompt":"你好","max_tokens":32}'
```

**例 4.4** 为什么兼容 OpenAI 接口重要？

解：现有客户端与工具可以直接接入，不需要改代码。

## 4.4 健康检查

需要两类检查：

- 存活检查：进程是否在运行。
- 就绪检查：模型是否加载完成、能否接受请求。

**例 4.5** 就绪检查放在模型加载前会怎样？

解：负载均衡会把请求转发到尚未准备好的实例，导致超时。

## 4.5 日志与监控

至少要采集：

- 请求数、失败数、超时数。
- TTFT、TPOT、ITL 的分位数。
- 吞吐。
- 显存使用率、KV cache 使用率。
- 队列长度。

**例 4.6** 哪个指标能最早发现容量不足？

解：队列长度与 KV cache 使用率。队列持续增长说明处理能力不足。

## 4.6 容量规划

**例 4.7** 64 GB 显存的卡，7B 模型 fp16，权重 14 GB，系统开销 6 GB，KV cache 预算 40 GB。平均序列 2048 token，能支撑多少并发？

解：每 token 的 KV 字节数：

```
2 × 32 × 32 × 128 × 2 = 524288 字节 ≈ 0.5 MB
```

每个请求 2048 token：

```
2048 × 0.5 MB ≈ 1.07 GB
```

并发数：

```
40 / 1.07 ≈ 37
```

约 37 个并发请求。

**例 4.8** 若平均序列降到 1024，并发数约多少？

解：每请求约 0.54 GB，`40 / 0.54 ≈ 74`。

## 4.7 升级与回滚

部署新版本时：

1. 先在一台实例上启动。
2. 做健康检查与冒烟测试。
3. 切少量流量。
4. 观察指标。
5. 逐步扩大，异常时回滚。

**例 4.9** 冒烟测试至少覆盖什么？

解：一次完整请求、最长输入、并发若干请求、错误输入。

## 4.8 常见错误

- 就绪检查过早通过。
- `max-model-len` 过大导致并发下降。
- 显存利用率设成 1.0，系统无余量。
- 没有监控队列长度。
- 升级没有回滚方案。

## 练习

<Quiz question="70B fp16 权重约 140GB，单卡 64GB 如何部署？">

使用张量并行，至少 3 到 4 卡。

</Quiz>

<Quiz question="gpu-memory-utilization 的作用？">

限制 vLLM 使用的显存比例，给系统留余量。

</Quiz>

<Quiz question="就绪检查与存活检查的区别？">

存活看进程是否运行，就绪看能否接受请求。

</Quiz>

<Quiz question="64GB 卡、KV 预算 40GB、每请求 1GB，能支撑多少并发？" :keywords="['40']">

约 40 个。

</Quiz>

<Choice
  question="max-model-len 设得过大会导致？"
  :options="['吞吐提高', '并发能力下降', '显存减少', '精度提高']"
  :answer="1"
  explain="KV cache 按最大长度预留，挤占并发。"
/>

<Choice
  question="哪个指标最能反映容量不足？"
  :options="['权重大小', '队列长度持续增长', '模型参数量', '词表大小']"
  :answer="1"
  explain="队列增长说明处理速度跟不上到达速度。"
/>

<CodeRunner
  title="估算并发数"
  :height="200"
  expected="37"
  hint="每 token 0.5MB，乘序列长度，再除 KV 预算"
  code="kv_budget_gb = 40&#10;per_token_mb = 0.5&#10;seq = 2048&#10;per_req = seq * per_token_mb / 1024&#10;print(round(kv_budget_gb / per_req))"
/>

## 下一节

→ [5. 生产运行](/testing/production)
