"""检查 Markdown 中的 Vue 组件语法问题（只读）。"""
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "docs")
problems = 0

for path in sorted(root.rglob("*.md")):
    if ".vitepress" in path.parts:
        continue
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    opens = len(re.findall(r"<Quiz\b", text))
    closes = text.count("</Quiz>")
    if opens != closes:
        print(f"{path}: Quiz open={opens} close={closes}")
        problems += 1

    in_code = False
    for i, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if line.count('"') % 2 == 1:
            print(f"{path}:{i}: odd double quotes: {line.strip()[:80]}")
            problems += 1

    if text.count("```") % 2 == 1:
        print(f"{path}: unclosed code fence")
        problems += 1

print("problems:", problems)
