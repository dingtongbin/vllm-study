import pathlib
import re

root = pathlib.Path("docs/.vitepress/dist")

checks = {
    "basics/powers.html": ["查看答案", "cr-editor", "运行"],
    "transformer/llama-2.html": ["LlamaAttention", "repeat_kv"],
}

for rel, keys in checks.items():
    p = root / rel
    if not p.exists():
        print(f"MISSING {rel}")
        continue
    h = p.read_text(encoding="utf-8")
    print(rel, {k: (k in h) for k in keys})

files = [p for p in root.rglob("*") if p.is_file()]
size = sum(p.stat().st_size for p in files)
print(f"dist files={len(files)} size={size/1024/1024:.1f} MB")
