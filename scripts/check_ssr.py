import pathlib
import re

for name in ["basics/exponents.html", "basics/powers.html"]:
    h = pathlib.Path("docs/.vitepress/dist", name).read_text(encoding="utf-8")
    blocks = re.findall(r'<pre class="cr-pre cr-ssr">(.*?)</pre>', h, re.S)
    print(f"--- {name}: {len(blocks)} code blocks")
    for b in blocks[:3]:
        print(repr(b[:180]))
