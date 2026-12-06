# 9. GitHub 流程

## 学习目标

- 完成 fork、clone、同步上游。
- 写清 issue 与 PR 描述。
- 理解 CI 与 DCO。
- 正确回应评审。

## 9.1 账号与认证

```bash
ssh-keygen -t ed25519 -C "你的邮箱"
```

把公钥加入 GitHub 的 SSH keys，验证：

```bash
ssh -T git@github.com
```

## 9.2 Fork 与 Clone

1. 在项目页点 Fork，得到自己名下的副本。
2. 克隆自己的副本。

```bash
git clone git@github.com:你的用户名/vllm-ascend.git
cd vllm-ascend
git remote add upstream https://github.com/vllm-project/vllm-ascend.git
git remote -v
```

`origin` 是自己的副本，`upstream` 是原仓库。

## 9.3 同步上游

```bash
git switch main
git fetch upstream
git merge upstream/main
git push origin main
```

每次开始新工作前同步一次。

## 9.4 Issue

好的 issue 包含：

- 问题是什么，在什么条件下出现。
- 复现步骤。
- 期望结果与实际结果。
- 环境：版本、硬件、系统。
- 完整日志。

**例 9.1** 报一个形状错误，应该写什么？

解：模型名、配置、输入长度、完整报错栈、已尝试的排查。

## 9.5 PR 流程

```bash
git switch main
git fetch upstream
git merge upstream/main
git switch -c fix/attention-mask
# 修改
git add 文件
git commit -s -m "fix: 修正因果掩码边界"
git push -u origin fix/attention-mask
```

然后在 GitHub 点 Compare & pull request。

## 9.6 标题与描述

标题必须带分类前缀：

```
[Attention] 修正 GQA 头数映射
[BugFix] 修复序列长度为 1 时的越界
[Doc] 补充 KV cache 显存计算
[Test] 增加量化算子边界测试
```

描述写三段：

```
Problem
问题是什么。

Fix
怎么改的，为什么。

Validation
如何验证，结果如何。
```

## 9.7 评审

常见意见：

- 必须修改：不改不合。
- 建议：可讨论。
- 提问：需要解释。

**例 9.2** 如何回复一条修改意见？

解：说明改在哪个文件哪一行，以及为什么这样改。

## 9.8 CI

PR 会自动触发格式、静态检查、测试。

本地先跑：

```bash
bash format.sh ci
```

失败时点 Details 看日志，修复后推送，检查自动重跑。

常见原因：格式、导入顺序、测试失败、缺少签名。

## 9.9 DCO

```bash
git commit -s -m "fix: ..."
```

忘记签名：

```bash
git commit --amend -s
git push --force-with-lease
```

只能修改自己分支上未合并的提交。

## 9.10 合并之后

```bash
git switch main
git pull upstream main
git branch -d fix/attention-mask
```

## 9.11 常见错误

- 直接向原仓库推送。
- PR 里混入无关改动。
- 描述只写「修复问题」。
- CI 失败不查日志。
- 用 `--force` 覆盖别人的提交。

## 练习

<Quiz question="origin 与 upstream 分别指什么？">

origin 是自己的 fork，upstream 是原仓库。

</Quiz>

<Quiz question="commit 为什么要加 -s？">

添加 Signed-off-by，表示同意 DCO。

</Quiz>

<Quiz question="PR 描述需要哪三段？">

Problem、Fix、Validation。

</Quiz>

<Choice
  question="PR 标题应该怎么写？"
  :options="['随便写', '带分类前缀', '只用中文', '用 commit hash']"
  :answer="1"
  explain="便于分类与生成发布说明。"
/>

<Choice
  question="CI 失败后应该？"
  :options="['忽略', '看日志并修复', '重开 PR', '找维护者合并']"
  :answer="1"
  explain="点击 Details 查看日志。"
/>

## 下一节

→ [10. 团队协作](/vllm/collaboration)
