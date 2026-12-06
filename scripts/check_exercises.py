import pathlib
import re

root = pathlib.Path("docs")

rows = []
for p in sorted(root.rglob("*.md")):
    if ".vitepress" in p.parts:
        continue
    t = p.read_text(encoding="utf-8")
    q = len(re.findall(r"<Quiz\b", t))
    c = len(re.findall(r"<Choice\b", t))
    r = len(re.findall(r"<CodeRunner\b", t))
    rows.append((str(p.relative_to(root)).replace("\\", "/"), q, c, r))

print(f"{'page':<36} Quiz Choice Code")
total = 0
empty = []
for name, q, c, r in rows:
    total += q + c + r
    print(f"{name:<36} {q:>4} {c:>6} {r:>4}")
    if q + c + r == 0:
        empty.append(name)

print("total exercises:", total)
print("pages without exercises:", empty if empty else "none")
