# 9. GitHub 流程

## 学习目标

- 完成 fork、clone、同步上游与分支管理。
- 写清 issue 与 PR 描述。
- 理解 CI、DCO、PR 模板与 release notes。
- 正确回应评审，处理更新与冲突。
- 知道合并后如何清理。

## 9.1 账号与认证

SSH：

```bash
ssh-keygen -t ed25519 -C "你的邮箱"
ssh -T git@github.com
```

把公钥加入 GitHub 的 SSH keys。

也可以用 HTTPS 加个人访问令牌（PAT）。不要把令牌写进仓库或脚本。

**例 9.1** `ssh -T git@github.com` 返回 `Hi <user>!` 说明什么？

解：认证成功，但 GitHub 不提供 shell 访问，这是正常提示。

## 9.2 Fork 与 Clone

1. 在项目页点 Fork，得到自己名下的副本。
2. 克隆自己的副本。
3. 添加上游。

```bash
git clone git@github.com:你的用户名/vllm-ascend.git
cd vllm-ascend
git remote add upstream https://github.com/vllm-project/vllm-ascend.git
git remote -v
```

`origin` 是自己的副本，`upstream` 是原仓库。

**例 9.2** 为什么不直接 clone 原仓库？

解：没有写权限，无法推送分支。fork 后在自己的副本上开发，再向原仓库提 PR。

## 9.3 同步上游

```bash
git switch main
git fetch upstream
git merge upstream/main
git push origin main
```

也可以在自己的功能分支上变基：

```bash
git fetch upstream
git rebase upstream/main
```

变基会让历史更线性，但会改写提交。只在未合并的个人分支上做。

**例 9.3** 同步后自己的 main 与 upstream 不一致，怎么办？

解：先确认没有本地未提交改动，再 `git reset --hard upstream/main` 把 main 对齐；自己的开发分支保留。

## 9.4 Issue

好的 issue 包含：

- 问题是什么，在什么条件下出现。
- 复现步骤。
- 期望结果与实际结果。
- 环境：版本、硬件、系统、驱动、CANN、torch_npu。
- 完整日志。
- 已尝试的排查。

**例 9.4** 报一个形状错误，应该写什么？

解：模型名、配置、输入长度、完整报错栈、已尝试的排查。

**例 9.5** 为什么不要只贴一行报错？

解：一行报错缺少上下文，维护者无法判断是配置、输入还是 kernel 问题。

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

**例 9.6** PR 里应该包含哪些提交？

解：只包含这个改动相关的提交。调试用的临时提交先 squash 或清理。

## 9.6 标题与描述

vllm-ascend 的标题通常带分类前缀：

```
[BugFix] 修复序列长度为 1 时的越界
[Feature] 支持 GQA 的 KV cache 布局
[Performance] 优化 decode 阶段的 KV 读取
[Doc] 补充 KV cache 显存计算
[Test] 增加量化算子边界测试
[CI] 修复 lint 镜像构建
[Misc] 适配 vLLM main
```

需要时加模块标签：

```
[BugFix][Attention] 修正 GQA 头数映射
```

描述使用 PR 模板的三部分：

```
What this PR does / why we need it
问题是什么，为什么需要改。

Does this PR introduce any user-facing change
用户是否能观察到变化；能则加 release note 片段。

How was this patch tested
测试命令、结果、基线对比。
```

**例 9.7** 为什么标题只写 `fix bug` 不行？

解：无法分类，也无法从发布说明里看出影响范围。前缀与模块标签让维护者快速筛选。

## 9.7 CI

PR 会自动触发格式、静态检查、测试、文档构建。

本地先跑：

```bash
bash format.sh ci
pytest -sv tests/ut/...
```

失败时点 Details 看日志，修复后推送，检查自动重跑。

常见原因：

- 格式或导入顺序。
- 类型检查。
- 单元测试失败。
- 缺少 Signed-off-by。
- 文档链接失效。

**例 9.8** CI 只在一个用例失败，先在本地怎么跑？

解：复制日志里的 `pytest` 命令，加上 `-sv` 单独运行，确认是否能复现。

## 9.8 DCO

```bash
git commit -s -m "fix: ..."
```

忘记签名：

```bash
git commit --amend -s
git push --force-with-lease
```

只能修改自己分支上未合并的提交。

**例 9.9** 为什么不能对已合并的提交补签名？

解：已合并的提交属于共享历史，改写会影响其他人的分支与发布记录。

## 9.9 Release notes

用户可见的改动需要片段：

```
release_notes/fragments/<PR号>.yaml
```

判断原则：发布产物的用户是否能观察到变化。能写出「用户现在可以……」「用户不再需要……」，就需要；纯重构、测试、CI 通常不需要。

**例 9.10** 修了一个用户可见的崩溃，但 PR 主要是重构，需要片段吗？

解：需要。判断依据是用户是否能观察到变化，不是 PR 的类型或大小。

**例 9.11** 只改内部变量名，需要片段吗？

解：不需要。用户观察不到变化。

## 9.10 评审

常见意见：

- 必须修改：不改不能合。
- 建议：可讨论。
- 提问：需要解释。

回复时说明：

1. 改在哪个文件哪一行。
2. 为什么这样改。
3. 新增或更新了哪个测试。

**例 9.12** 如何回复一条修改意见？

解：

```
已修改。在 attention/backend.py 第 142 行按 num_heads // num_kv_heads 重复 KV 头，
并补充断言。新增测试见 tests/ut/attention/test_gqa.py。
```

## 9.11 更新分支与冲突

上游更新后，PR 可能冲突：

```bash
git fetch upstream
git rebase upstream/main
# 解决冲突
git add 文件
git rebase --continue
git push --force-with-lease
```

**例 9.13** 评审期间可以 force push 吗？

解：可以，但要用 `--force-with-lease`，并在评论里说明改了哪些提交，方便评审者只看增量。

## 9.12 合并之后

```bash
git switch main
git pull upstream main
git branch -d fix/attention-mask
git push origin --delete fix/attention-mask
```

**例 9.14** 合并后为什么删分支？

解：避免本地与远程堆积过期分支，也避免误在旧分支上继续开发。

## 常见错误

- 直接向原仓库推送。
- PR 里混入无关改动。
- 描述只写「修复问题」。
- CI 失败不查日志。
- 用 `--force` 覆盖别人的提交。
- 用户可见改动忘记 release note。
- 评审意见不回复就继续推送。
- 合并后不清理分支。

## 练习

<Quiz question="origin 与 upstream 分别指什么？">

origin 是自己的 fork，upstream 是原仓库。

</Quiz>

<Quiz question="commit 为什么要加 -s？">

添加 Signed-off-by，表示同意 DCO。

</Quiz>

<Quiz question="PR 描述需要哪三段？">

做了什么与为什么、是否用户可见、如何测试。

</Quiz>

<Quiz question="什么改动需要 release note 片段？">

用户能观察到的改动。

</Quiz>

<Quiz question="评审期间更新分支，推送应该用什么？">

`git push --force-with-lease`。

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

<Choice
  question="纯内部重构需要 release note 吗？"
  :options="['需要', '通常不需要', '总是需要', '看心情']"
  :answer="1"
  explain="用户观察不到变化，通常不需要。"
/>

<Choice
  question="已合并的提交还能补 DCO 签名吗？"
  :options="['能', '不能，历史已共享', '只能管理员', '只能 force']"
  :answer="1"
  explain="不要改写已合并的共享历史。"
/>

## 下一节

→ [10. 团队协作](/vllm/collaboration)
