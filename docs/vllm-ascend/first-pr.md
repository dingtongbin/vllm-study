# 4. 提第一个 PR

## 学习目标

- 说明环境要求与本机可运行的检查。
- 写符合规范的提交信息。
- 按步骤提交第一个 PR。
- 选择适合入门的任务。

## 4.1 环境要求

官方要求：

- 硬件：Atlas 800I A2/A3、300I Duo、950PR/DT
- 系统：Linux
- Python 3.12
- CANN 9.2.1
- PyTorch 2.13.0，torch_npu 2.13.0.post1
- vLLM 与 vllm-ascend 版本对应

**例 4.1** 没有 NPU，能否参与？

解：可以。文档、测试、Python 层修复不需要硬件，本机也能跑格式检查。

## 4.2 本机检查

```bash
bash format.sh
bash format.sh ci
```

`format.sh` 做格式与静态检查，`format.sh ci` 跑与 CI 相同的检查。

**例 4.2** 只跑 format.sh 够吗？

解：不够。ci 还包含额外检查，提交前应跑 ci。

## 4.3 提交规范

```bash
git commit -s -m "docs: 补充 KV cache 说明"
```

正文三段：

```
Problem
文档缺少显存公式，用户无法估算部署显存。

Fix
补充公式、参数说明与一个完整算例。

Validation
本地 npm run build 通过，数值已核对。
```

**例 4.3** 为什么必须带 -s？

解：添加 Signed-off-by，表示同意 DCO，确认有权提交。

## 4.4 第一个 PR 的步骤

1. 读 `CONTRIBUTING.md` 与 PR 模板。
2. 找 `good first issue`，或从文档、测试入手。
3. 同步主分支，创建独立分支。
4. 只改与问题相关的文件。
5. 本地跑格式检查与测试。
6. 提交并推送，发起 PR。
7. 根据评审修改，直到合并。

**例 4.4** 分支名怎么取？

解：`docs/kv-cache-formula`、`test/attention-boundary`。

## 4.5 选择任务

优先选择范围明确、可验证的任务：

- 文档错误或缺失。
- 测试覆盖不足的分支。
- 明确的边界 bug。

避免一开始改算子或调度逻辑，影响面大，评审周期长。

**例 4.5** 哪类 issue 适合第一个 PR？

解：标注 `good first issue`、范围限于单个文件、有明确复现步骤的。

## 4.6 常见错误

- 忘记 `-s`。
- PR 标题不带前缀。
- 一次改很多文件。
- 没有本地跑 ci。
- 描述只写「修复问题」。

## 练习

<Quiz question="commit 为什么要带 -s？">

添加 Signed-off-by，表示同意 DCO。

</Quiz>

<Quiz question="第一个 PR 建议选哪类任务？">

范围明确、可验证的任务，如文档、测试、边界 bug。

</Quiz>

<Quiz question="本机应该运行哪条检查命令？" :keywords="['format.sh', 'ci']">

`bash format.sh ci`。

</Quiz>

<Choice
  question="PR 描述不需要包含？"
  :options="['Problem', 'Fix', 'Validation', '个人感想']"
  :answer="3"
  explain="描述聚焦问题、修改与验证。"
/>

<Choice
  question="没有 NPU 时，哪类贡献仍可做？"
  :options="['算子优化', '文档与测试', '性能调优', '驱动开发']"
  :answer="1"
  explain="文档、测试与 Python 层修复不需要硬件。"
/>

## 下一节

→ [5. 项目规范](/vllm-ascend/standards)
