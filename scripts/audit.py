import pathlib
import re

BANNED = ["一句话", "记住这几条", "你会发现", "本质上", "核心是", "让我们", "恭喜", "众所周知"]

rows = []
for p in sorted(pathlib.Path("docs").rglob("*.md")):
    if ".vitepress" in p.parts:
        continue
    t = p.read_text(encoding="utf-8")
    lines = t.splitlines()
    n = len(lines)
    examples = len(re.findall(r"\*\*例\s", t))
    defs = len(re.findall(r"\*\*定义\s", t))
    props = len(re.findall(r"\*\*性质\s", t))
    quiz = len(re.findall(r"<Quiz\b", t))
    choice = len(re.findall(r"<Choice\b", t))
    code = len(re.findall(r"<CodeRunner\b", t))
    fences = len(re.findall(r"^```", t, re.M))
    banned = [w for w in BANNED if w in t]
    rows.append((n, examples, defs + props, quiz + choice + code, fences, banned, str(p)))

print(f"{'lines':>5} {'ex':>3} {'def':>4} {'q':>3} {'code':>4}  page")
for n, ex, d, q, f, banned, name in rows:
    flag = ""
    if ex == 0 and d == 0 and n > 80:
        flag += " NO-DEF/EX"
    if q == 0:
        flag += " NO-QUIZ"
    if banned:
        flag += " BANNED:" + ",".join(banned)
    if flag:
        print(f"{n:5d} {ex:3d} {d:4d} {q:3d} {f:4d}  {name}{flag}")
