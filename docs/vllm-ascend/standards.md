# 5. 项目规范

## 学习目标

- 遵守目录与命名约定。
- 写出符合规范的提交信息与 PR 描述。
- 知道何时需要发布说明。
- 用评审检查表自查。

## 5.1 目录与命名

| 类型 | 约定 | 示例 |
|---|---|---|
| 模块 | 小写下划线 | `model_runner.py` |
| 类 | 大驼峰 | `AscendAttentionBackend` |
| 函数 | 小写下划线 | `get_attention_backend` |
| 常量 | 全大写 | `DEFAULT_BLOCK_SIZE` |
| 测试 | `test_` 前缀 | `test_attention.py` |

新增文件放在对应职责目录下，不要新建平行目录。

## 5.2 代码风格

```bash
bash format.sh
```

常见规则：

- 行宽限制。
- 导入顺序：标准库、第三方、本项目。
- 不保留未使用的导入与变量。
- 公共函数加类型标注。
- 注释语言在同一文件内保持一致。

**例 5.1** 导入顺序错误会导致什么？

解：CI 的 lint 失败，PR 无法合并。

## 5.3 提交信息

```bash
git commit -s -m "fix: 修正因果掩码边界"
```

正文：

```
Problem
问题是什么，在什么条件下出现。

Fix
怎么改的，为什么这样改。

Validation
如何验证，结果如何。
```

首行不超过 72 字符。类型用 `fix`、`feat`、`docs`、`test`、`refactor`、`perf`。

**例 5.2** 首行写成 100 字符会怎样？

解：不符合规范，评审可能要求修改。

## 5.4 PR 规范

标题必须带分类前缀：

```
[Attention] [Communicator] [ModelRunner] [Platform] [Worker]
[Core] [Kernel] [BugFix] [Doc] [Test] [CI] [Misc]
```

要求：

- 一个 PR 只做一件事。
- 描述包含 Problem、Fix、Validation。
- 关联相关 issue。
- 不包含无关格式化。
- 大改动拆成多个 PR。

**例 5.3** 同时改注意力与量化，怎么提？

解：拆成两个 PR，分别带 `[Attention]` 与 `[Kernel]`。

## 5.5 分支策略

项目以 `main` 为唯一主线。功能开发从 `main` 切出，合并后删除，不保留长期分支。

不要直接向 `main` 推送。

**例 5.4** 分支合并后要保留吗？

解：不需要，删除即可。

## 5.6 发布说明

用户可见的改动需要：

```
release_notes/fragments/<PR号>.yaml
```

需要：新模型、新硬件、新算子、新特性、用户可见 API 或默认值变化、性能改进、重要 bug 修复。

不需要：内部重构、测试、CI、工具、文档。

**例 5.5** 修了一个用户可见的崩溃，需要发布说明吗？

解：需要。

## 5.7 文档规范

- 放在 `docs/` 下，按主题分目录。
- 代码块标注语言。
- 命令与路径使用代码格式。
- 不写与代码不符的示例。

## 5.8 评审检查表

- [ ] 接口契约未被破坏
- [ ] 每个分支的 shape、dtype、device 正确
- [ ] 没有硬编码 head_dim、序列长度、批次大小
- [ ] GQA 的 KV 头数处理正确
- [ ] 新增分支有测试
- [ ] 性能声明有基线、公平对比、预热
- [ ] 用户可见改动有发布说明
- [ ] 提交带 `-s`

## 常见错误

- PR 混入无关格式化。
- 提交信息只有一行。
- 需要发布说明却没加。
- 分支长期不删。
- 硬编码维度。

## 练习

<Quiz question="commit 正文需要哪三段？">

Problem、Fix、Validation。

</Quiz>

<Quiz question="哪种改动需要发布说明？" :keywords="['用户可见', '特性', '修复']">

用户可见的新特性、API 变化、性能改进、重要修复。

</Quiz>

<Quiz question="分支策略是什么？">

以 main 为唯一主线，功能分支合并后删除。

</Quiz>

<Choice
  question="修改注意力实现的前缀是？"
  :options="['[Doc]', '[Attention]', '[Test]', '[Misc]']"
  :answer="1"
  explain="注意力相关使用 [Attention]。"
/>

<Choice
  question="评审检查表中不包含？"
  :options="['shape 正确', '测试覆盖', '作者资历', '发布说明']"
  :answer="2"
  explain="评审看代码与证据，不看作者资历。"
/>

## 下一节

→ [6. 测试与 CI](/vllm-ascend/testing)
