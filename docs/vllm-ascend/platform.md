# 2. Platform 与注意力后端

## 学习目标

- 说明 Platform 接口的职责。
- 说明启动时的初始化顺序。
- 说明注意力后端如何被选择。
- 识别破坏接口契约的常见改法。

## 2.1 Platform 职责

`vllm_ascend/platform.py` 实现 vLLM 的 Platform 抽象：

| 职责 | 说明 |
|---|---|
| 设备信息 | 设备名、类型、数量 |
| 显存 | 总量、可用量 |
| 数据类型 | 支持 fp16、bf16、量化类型 |
| 后端选择 | 选择注意力后端与量化方法 |
| 分布式 | 初始化 HCCL |
| 图模式 | 配置 ACL Graph |

**例 2.1** vLLM 想知道显存，会调用哪里？

解：Platform 的显存查询方法，由插件返回 NPU 的数值。

## 2.2 初始化顺序

```
vLLM 启动
  │
  ├─ 发现插件（entry point）
  │
  ├─ 创建 Platform
  │
  ├─ 查询设备与显存
  │
  ├─ 选择注意力后端与量化方法
  │
  ├─ 初始化分布式通信
  │
  └─ 创建 Worker 与 ModelRunner
```

**例 2.2** 如果 Platform 报告了不支持的 dtype，会怎样？

解：vLLM 在选择后端时校验失败，启动报错，而不是运行到一半才出错。

## 2.3 注意力后端选择

Platform 根据模型配置与硬件能力选择后端：

```
head_size、dtype、块大小、是否 MLA、是否滑动窗口
  → 遍历候选后端
  → validate_configuration 返回空列表
  → 选中
```

**例 2.3** 模型使用 MLA，后端不支持 MLA，会怎样？

解：`validate_configuration` 返回 "MLA not supported"，该后端被跳过。

## 2.4 接口契约

Platform 实现的是 vLLM 定义的抽象方法。契约包括：

- 返回类型必须一致。
- 语义必须一致，例如显存单位是字节。
- 异常类型要符合预期。

**例 2.4** 把显存单位从字节改成 GB，会怎样？

解：vLLM 按字节计算块数，会把显存高估 10^9 倍，分配失败。

## 2.5 常见破坏契约的改法

- 返回 `None` 表示不支持，而不是抛异常。
- 在查询方法里做耗时操作，拖慢启动。
- 修改全局状态，影响其他组件。
- 后端能力声明与实际 kernel 不一致。

## 2.6 注意力后端的差异

Ascend 与 CUDA 的实现差异：

- prefill 与 decode 走不同 kernel。
- paged KV cache 通过块表索引。
- 必须正确处理 GQA 的头数映射。
- dtype 与内存对齐要求不同。

**例 2.5** GQA 模型下最容易出现的错误？

解：假设查询头数等于 KV 头数，导致形状不一致。应按 `num_heads // num_kv_heads` 重复 KV 头。

## 2.7 调试建议

- 先确认 Platform 返回的值，再查后端选择。
- 打印 `head_size`、`dtype`、`block_size`、`num_heads`、`num_kv_heads`。
- 用最小模型复现。
- 对比 CPU 或参考实现的输出。

## 常见错误

- 显存单位错误。
- 后端能力声明过高。
- 忽略 GQA。
- 在 Platform 中做重计算。
- 修改全局配置影响其他请求。

## 练习

<Quiz question="Platform 接口负责哪些内容？">

设备、显存、数据类型、后端选择、分布式初始化、图模式配置。

</Quiz>

<Quiz question="显存单位应该是什么？">

字节。

</Quiz>

<Quiz question="GQA 下注意力后端最容易犯什么错？">

假设查询头数等于 KV 头数。

</Quiz>

<Choice
  question="后端能力声明过高会导致？"
  :options="['启动更快', '运行时崩溃或结果错误', '显存减少', '精度提高']"
  :answer="1"
  explain="校验通过但 kernel 不支持。"
/>

<Choice
  question="Platform 在什么时候被调用？"
  :options="['每个 token', '启动与配置阶段', '只在结束时', '从不']"
  :answer="1"
  explain="主要在启动与后端选择时使用。"
/>

## 下一节

→ [3. 算子与量化](/vllm-ascend/ops)
