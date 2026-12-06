import pathlib

root = pathlib.Path("docs")
rows = []
for p in sorted(root.rglob("*.md")):
    if ".vitepress" in p.parts:
        continue
    n = len(p.read_text(encoding="utf-8").splitlines())
    rows.append((n, str(p.relative_to(root))))

for n, name in sorted(rows, reverse=True):
    if n > 110:
        print(f"{n:4d}  {name}")
print("---")
print("pages >110 lines:", sum(1 for n, _ in rows if n > 110))
print("total pages:", len(rows))
