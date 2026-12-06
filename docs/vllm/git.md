# 8. Git 基础

## 学习目标

- 说明工作区、暂存区、本地仓库三个区域。
- 完成提交、分支、合并、推送的完整流程。
- 处理合并冲突。
- 用正确的命令撤销错误。

## 8.1 安装与配置

```bash
git config --global user.name "你的名字"
git config --global user.email "你的邮箱"
git config --global --list
```

## 8.2 三个区域

```
工作区            暂存区            本地仓库
（你编辑的文件） → （git add） → （git commit）
```

提交后再推送到远程。

## 8.3 常用命令

```bash
git status
git diff
git add file.py
git add .
git commit -m "说明"
git log --oneline
```

**例 8.1** 修改了两个文件，只想提交其中一个。

解：

```bash
git add a.py
git commit -m "修改 a"
```

另一个文件仍在工作区，未提交。

## 8.4 撤销

```bash
git restore file.py            # 丢弃工作区修改
git restore --staged file.py   # 取消暂存，保留修改
git revert <commit>            # 生成反向提交，安全
```

不要对已推送的提交使用 `git reset --hard`。

**例 8.2** `git add` 了不该提交的文件。

解：

```bash
git restore --staged 文件
```

内容仍在工作区。

## 8.5 分支

```bash
git branch
git switch -c fix-typo
git switch main
git branch -d fix-typo
```

命名建议：`fix/kv-cache-boundary`、`feat/gqa-support`、`docs/attention-guide`。

**例 8.3** 从 main 切出功能分支。

解：

```bash
git switch main
git pull upstream main
git switch -c feat/gqa
```

## 8.6 合并与冲突

```bash
git switch main
git merge feat/gqa
```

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

**例 8.4** 冲突标记删掉后忘记 add，会怎样？

解：`git commit` 会提示冲突未解决，必须先 `git add`。

## 8.7 远程

```bash
git remote -v
git remote add origin <url>
git push -u origin main
git push
git pull
```

**例 8.5** 推送被拒绝。

解：远程有新提交，先 `git pull --rebase`，再推送。

## 8.8 .gitignore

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

## 8.9 完整流程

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

## 8.10 常见错误

- 提交了不该提交的文件。
- 提交信息写成 `update`。
- 对已推送的提交执行 `reset --hard`。
- 冲突未解决就 commit。
- 忘记 `-s`。

## 练习

<Quiz question="git add 与 git commit 分别做什么？">

add 放入暂存区，commit 记录为一次提交。

</Quiz>

<Quiz question="为什么每个 PR 单独开分支？">

隔离改动，便于评审、回滚与并行开发。

</Quiz>

<Quiz question="冲突解决后下一步做什么？">

`git add` 标记已解决，再 `git commit`。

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

## 下一节

→ [9. GitHub 流程](/vllm/github)
