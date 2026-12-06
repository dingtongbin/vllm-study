# 8. Git 基础

## 学习目标

- 说明工作区、暂存区、本地仓库与对象模型。
- 完成提交、分支、合并、变基、推送的完整流程。
- 处理合并冲突，知道 `merge` 与 `rebase` 的区别。
- 用正确命令撤销不同阶段的错误。
- 用 `log`、`blame`、`bisect`、`reflog` 定位问题。

## 8.1 安装与配置

```bash
git config --global user.name "你的名字"
git config --global user.email "你的邮箱"
git config --global init.defaultBranch main
git config --global --list
```

SSH 方式：

```bash
ssh-keygen -t ed25519 -C "你的邮箱"
ssh -T git@github.com
```

**例 8.1** 提交作者信息来自哪里？

解：来自 `user.name` 与 `user.email`。配置错了，提交记录里的作者就错了，后续很难改。

## 8.2 四个区域

```
工作区            暂存区            本地仓库            远程仓库
（编辑文件） → （git add） → （git commit） → （git push）
```

再加一个概念：`HEAD` 指向当前分支的最新提交。`HEAD` 也可以脱离分支，指向某个提交，叫 detached HEAD。

**例 8.2** `git add` 之后文件在哪？

解：内容已进入暂存区，同时工作区文件还在。`git commit` 把暂存区内容写成一次提交。

## 8.3 对象模型

Git 保存四类对象：

| 对象 | 内容 |
|---|---|
| blob | 文件内容 |
| tree | 目录结构，指向 blob 与子树 |
| commit | 指向 tree、父提交、作者、提交信息 |
| tag | 指向某个对象的带注释标签 |

提交 id 是内容的 SHA。同样的内容与父提交会产生同样的 id。

**例 8.3** 修改一个文件后提交，哪些对象会新增？

解：至少一个新的 blob、新的 tree（以及受影响的父目录 tree）、一个新的 commit。未修改的文件复用旧 blob。

分支只是一个指向 commit 的可移动引用。创建分支不会复制文件。

**例 8.4** 创建分支为什么很快？

解：只写一个引用文件，指向已有 commit，不复制工作区。

## 8.4 常用命令

```bash
git status
git diff
git diff --staged
git add file.py
git add -p file.py
git commit -m "fix: 修正边界"
git log --oneline --graph --decorate
git show <commit>
```

`git add -p` 按块选择，适合一个文件里混有多种改动时只提交一部分。

**例 8.5** 修改了两个文件，只想提交其中一个。

解：

```bash
git add a.py
git commit -m "修改 a"
```

另一个文件仍在工作区，未提交。

**例 8.6** 一个文件里同时有 bug 修复与格式化，怎么只提交 bug？

解：用 `git add -p` 逐块选择，只暂存 bug 相关块。

## 8.5 查看历史

```bash
git log --oneline --graph --all
git log -S "allocate_slots" --oneline
git blame vllm/v1/core/sched/scheduler.py
git bisect start
git bisect good <good>
git bisect bad <bad>
```

- `log -S` 按内容变化搜索提交。
- `blame` 看每一行最后由哪个提交改动。
- `bisect` 二分查找引入 bug 的提交。

**例 8.7** 不知道哪个提交引入了回归，怎么找？

解：`git bisect`，每次测一个中间提交，把范围缩小到一次提交。

## 8.6 撤销

```bash
git restore file.py            # 丢弃工作区修改
git restore --staged file.py   # 取消暂存，保留修改
git revert <commit>            # 生成反向提交，安全
git reset --soft <commit>      # 移动 HEAD，保留暂存区
git reset --mixed <commit>     # 移动 HEAD，保留工作区
git reset --hard <commit>      # 移动 HEAD，丢弃暂存区与工作区
```

不要对已推送的提交使用 `git reset --hard`。要撤销已推送的提交，用 `git revert`。

**例 8.8** `git add` 了不该提交的文件。

解：

```bash
git restore --staged 文件
```

内容仍在工作区。

**例 8.9** 已经 commit 但还没 push，想改提交信息。

解：

```bash
git commit --amend
```

已经 push 的提交不要随意 amend，除非确定只有自己在用这个分支。

## 8.7 reflog

`git reflog` 记录 HEAD 的移动。误删分支、误 reset 后，可以用它找回提交。

```bash
git reflog
git switch -c rescue <commit>
```

**例 8.10** `git reset --hard` 丢了一次提交，还能找回吗？

解：通常可以。`git reflog` 找到 reset 前的 commit，创建新分支指向它。

## 8.8 分支

```bash
git branch
git switch -c fix/typo
git switch main
git branch -d fix/typo
git branch -D fix/typo   # 强制删除未合并分支
```

命名建议：`fix/kv-cache-boundary`、`feat/gqa-support`、`docs/attention-guide`。

**例 8.11** 从 main 切出功能分支。

解：

```bash
git switch main
git pull upstream main
git switch -c feat/gqa
```

## 8.9 合并与变基

合并：

```bash
git switch main
git merge feat/gqa
```

- 快进合并：main 没有新提交，直接前移。
- 三方合并：双方都有新提交，生成一个 merge commit。

变基：

```bash
git switch feat/gqa
git rebase main
```

变基把当前分支的提交逐个重放到 main 上，历史变成一条直线。

**例 8.12** merge 与 rebase 的区别？

解：merge 保留分叉与合并提交；rebase 改写提交，得到线性历史。不要在共享分支上 rebase。

**例 8.13** 想把自己的三个提交压成一个。

解：

```bash
git rebase -i HEAD~3
```

把后两个提交标成 `squash`。

## 8.10 冲突

冲突时文件里出现：

```
<<<<<<< HEAD
当前分支内容
=======
要合并的内容
>>>>>>> feat/gqa
```

手动改成想要的结果，删除标记，然后：

```bash
git add 文件
git commit
```

变基冲突：

```bash
git add 文件
git rebase --continue
```

想放弃：

```bash
git merge --abort
git rebase --abort
```

**例 8.14** 冲突标记删掉后忘记 add，会怎样？

解：`git commit` 会提示冲突未解决，必须先 `git add`。

**例 8.15** 冲突解决到一半，想回到操作前。

解：`git merge --abort` 或 `git rebase --abort`。

## 8.11 远程

```bash
git remote -v
git remote add origin <url>
git remote add upstream <url>
git fetch upstream
git merge upstream/main
git push -u origin main
git push
git pull
```

`fetch` 只下载，不修改工作区；`pull` 等于 `fetch` 加合并或变基。

**例 8.16** 推送被拒绝。

解：远程有新提交。先 `git pull --rebase`，解决冲突后再推送。

**例 8.17** 为什么用 `--force-with-lease` 而不是 `--force`？

解：`--force-with-lease` 在远程分支被别人更新时会拒绝，避免覆盖别人的提交。

## 8.12 .gitignore 与清理

```
node_modules/
__pycache__/
*.pyc
.venv/
```

已跟踪的文件不会因加入 `.gitignore` 而停止跟踪：

```bash
git rm --cached 文件
```

清理未跟踪文件：

```bash
git clean -n   # 先预览
git clean -fd  # 确认后再删
```

**例 8.18** 为什么先 `git clean -n`？

解：`git clean` 删除未跟踪文件，无法从 Git 恢复。先预览，避免误删。

## 8.13 工作树与暂存

```bash
git worktree add ../vllm-fix fix/branch
git worktree list
git stash push -m "wip"
git stash pop
```

工作树让你在同一个仓库里同时检出多个分支，适合一边跑测试一边改另一个分支。

## 8.14 完整流程

```bash
git switch main
git pull upstream main
git switch -c fix/typo
# 修改文件
git add README.md
git commit -s -m "docs: 修正拼写"
git push -u origin fix/typo
```

`-s` 添加 `Signed-off-by`，vllm-ascend 强制要求。

## 常见错误

- 提交了不该提交的文件。
- 提交信息写成 `update`。
- 对已推送的提交执行 `reset --hard`。
- 在共享分支上 rebase。
- 冲突未解决就 commit。
- 忘记 `-s`。
- 用 `--force` 覆盖别人的提交。
- 没有先预览就 `git clean`。

## 练习

<Quiz question="git add 与 git commit 分别做什么？">

add 放入暂存区，commit 记录为一次提交。

</Quiz>

<Quiz question="为什么每个 PR 单独开分支？">

隔离改动，便于评审、回滚与并行开发。

</Quiz>

<Quiz question="冲突解决后下一步做什么？">

`git add` 标记已解决，再 `git commit` 或 `git rebase --continue`。

</Quiz>

<Quiz question="merge 与 rebase 的主要区别？">

merge 保留分叉与合并提交；rebase 重写提交，得到线性历史。

</Quiz>

<Quiz question="误 reset 后用什么找回提交？">

`git reflog`。

</Quiz>

<Choice
  question="查看哪些文件被修改，用哪个命令？"
  :options="['git log', 'git status', 'git remote', 'git branch']"
  :answer="1"
  explain="git status 显示工作区与暂存区状态。"
/>

<Choice
  question="撤销已暂存但未提交的改动，用？"
  :options="['git restore --staged', 'git reset --hard', 'git revert', 'git clean']"
  :answer="0"
  explain="取消暂存，保留工作区修改。"
/>

<Choice
  question="已推送的提交要撤销，应该用？"
  :options="['reset --hard', 'revert', 'clean', 'stash']"
  :answer="1"
  explain="revert 生成反向提交，不改写历史。"
/>

<Choice
  question="强制推送时更安全的选择是？"
  :options="['--force', '--force-with-lease', '--hard', '--no-verify']"
  :answer="1"
  explain="远程被别人更新时会拒绝，避免覆盖。"
/>

<Choice
  question="查找某一行最后被哪个提交修改，用？"
  :options="['git status', 'git blame', 'git remote', 'git stash']"
  :answer="1"
  explain="git blame 按行显示提交。"
/>

## 下一节

→ [9. GitHub 流程](/vllm/github)
