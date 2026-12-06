"""内容完整性检查。任何问题都以非零退出码结束，供 CI 使用。

检查项：
1. Quiz 开闭标签配对。
2. 代码块围栏成对。
3. 行内属性引号成对（避免 Vue 编译错误）。
4. Choice 必须带 :options 与 :answer。
5. CodeRunner 必须带 code。
6. 内容页必须包含 学习目标、常见错误、练习。
7. 内容页至少有一个练习组件。
8. 页面长度在合理区间。
9. 禁用表达与表情符号。
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
EXEMPT = {DOCS / "index.md"}
CONTENT_DIRS = {"basics", "linear-algebra", "transformer", "inference", "vllm", "vllm-ascend"}

BANNED = [
    "一句话总结",
    "记住这几条",
    "你会发现",
    "本质上",
    "核心是",
    "让我们",
    "恭喜你",
    "众所周知",
]

problems: list[str] = []


def report(path: pathlib.Path, line: int | None, msg: str) -> None:
    rel = path.relative_to(ROOT)
    problems.append(f"{rel}:{line}: {msg}" if line else f"{rel}: {msg}")


def check_file(path: pathlib.Path) -> None:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    opens = len(re.findall(r"<Quiz\b", text))
    closes = text.count("</Quiz>")
    if opens != closes:
        report(path, None, f"Quiz 标签不配对：开 {opens}，闭 {closes}")

    in_code = False
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if line.count('"') % 2 == 1:
            report(path, i, "属性引号数量为奇数")

    if in_code:
        report(path, None, "代码块围栏未闭合")

    for block in re.findall(r"<Choice\b[\s\S]*?/>", text):
        if ":options=" not in block:
            report(path, None, "Choice 缺少 :options")
        if ":answer=" not in block:
            report(path, None, "Choice 缺少 :answer")

    for block in re.findall(r"<CodeRunner\b[\s\S]*?/>", text):
        if "code=" not in block:
            report(path, None, "CodeRunner 缺少 code")

    for word in BANNED:
        if word in text:
            report(path, None, f"出现禁用表达：{word}")

    for i, line in enumerate(lines, 1):
        for ch in line:
            cp = ord(ch)
            if 0x1F300 <= cp <= 0x1FAFF or 0x2600 <= cp <= 0x27BF:
                report(path, i, f"出现表情符号：{ch}")
                break

    n = len(lines)
    if n < 60:
        report(path, None, f"页面过短：{n} 行")
    if n > 420:
        report(path, None, f"页面过长：{n} 行")

    is_content = path.parent.name in CONTENT_DIRS
    if not is_content:
        return

    for required in ("学习目标", "常见错误", "练习"):
        if not re.search(rf"^##+\s+.*{required}", text, re.M):
            report(path, None, f"缺少小节：{required}")

    exercises = len(re.findall(r"<Quiz\b|<Choice\b|<CodeRunner\b", text))
    if exercises == 0:
        report(path, None, "没有练习组件")


def main() -> int:
    files = [p for p in DOCS.rglob("*.md") if ".vitepress" not in p.parts]
    for path in sorted(files):
        if path in EXEMPT:
            continue
        check_file(path)

    if problems:
        print(f"发现 {len(problems)} 个问题：")
        for item in problems:
            print("  " + item)
        return 1

    print(f"检查通过：{len(files)} 个 Markdown 文件")
    return 0


if __name__ == "__main__":
    sys.exit(main())
