# 6. 测试与 CI

## 学习目标

- 说明测试目录与命名约定。
- 本地运行单元测试与 CI 检查。
- 写出覆盖边界与 GQA 的测试。
- 处理常见的 CI 失败。

## 6.1 测试目录

```
tests/
  ut/
  e2e/
```

`ut/` 放单元测试，`e2e/` 放端到端测试。文件名与函数名以 `test_` 开头。

**例 6.1** 给注意力后端写测试，放在哪里？

解：`tests/ut/attention/test_xxx.py`。

## 6.2 本地运行

```bash
pip install -r requirements-dev.txt
pytest tests/ut -v
```

与 CI 相同的检查：

```bash
bash format.sh ci
```

**例 6.2** 只跑一个测试文件。

解：

```bash
pytest tests/ut/attention/test_gqa.py -v
```

## 6.3 单元测试

要求：

- 与参考实现对比数值，不只比形状。
- 覆盖边界：序列长度 1、batch 1、空输入、超长序列。
- 覆盖 GQA：查询头数与 KV 头数不同。
- 覆盖 dtype：fp16、bf16。

```python
import pytest

@pytest.mark.parametrize("seq_len", [1, 16, 4096])
def test_attention_shape(seq_len):
    ...
```

**例 6.3** 为什么序列长度 1 必须测？

解：掩码与广播在长度为 1 时容易出现边界错误。

**例 6.4** 只测形状会漏掉什么？

解：数值错误。必须与参考实现对比。

## 6.4 端到端测试

使用小模型验证完整流程：

- 加载模型。
- 运行 prefill 与 decode。
- 对比输出 token 与参考结果。

多卡测试标注所需卡数，避免单卡环境误跑。

**例 6.5** e2e 测试为什么用小模型？

解：大模型耗时且占显存，小模型足以验证流程。

## 6.5 CI

PR 触发：

- 格式与静态检查。
- 单元测试。
- 构建。

常见失败：

| 现象 | 原因 |
|---|---|
| 格式失败 | 未跑 format.sh |
| 导入顺序 | 未排序 |
| 缺少签名 | 未加 -s |
| 测试超时 | 用了过大模型 |
| 形状断言失败 | GQA 头数错误 |

**例 6.6** CI 报缺少 Signed-off-by。

解：`git commit --amend -s`，再 `git push --force-with-lease`。

## 6.6 覆盖率

新增功能应有对应测试。修复 bug 时先写一个能复现的测试，再修复。

**例 6.7** 为什么先写复现测试？

解：确认修复前失败、修复后通过，证明修复有效且防止回归。

## 6.7 提交前检查

- [ ] `bash format.sh` 通过
- [ ] 相关测试通过
- [ ] 新分支有测试
- [ ] 边界条件已覆盖
- [ ] GQA 场景已覆盖
- [ ] commit 带 `-s`
- [ ] 用户可见改动有发布说明

## 常见错误

- 只测形状。
- 只测常规输入。
- 用大模型导致超时。
- 忽略 dtype。
- 修复后不补测试。

## 练习

<Quiz question="单元测试放在哪个目录？" :keywords="['tests/ut', 'ut']">

`tests/ut/`。

</Quiz>

<Quiz question="为什么修复 bug 前要先写测试？">

确认修复前失败、修复后通过，防止回归。

</Quiz>

<Quiz question="运行与 CI 相同的检查用什么命令？" :keywords="['format.sh', 'ci']">

`bash format.sh ci`。

</Quiz>

<Choice
  question="哪个测试用例最容易被遗漏？"
  :options="['常规形状', '序列长度为 1', '单卡', '默认配置']"
  :answer="1"
  explain="边界条件容易漏测。"
/>

<Choice
  question="只验证形状的风险是？"
  :options="['测试太慢', '数值错误无法发现', '显存不足', 'CI 不通过']"
  :answer="1"
  explain="形状正确但数值错误，模型输出会偏离。"
/>

## 课程结束

完成这一节后，继续在项目中参与，从测试和文档类 PR 开始。
