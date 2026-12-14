"""Set START and SKIP in kernel/run.py for the next Kaggle session, from every cat painted so far.

Painted: each out_s*/out/done.txt (Kaggle) and each mac/out/log_mac*.jsonl line with "seconds" (the Mac, which paints
from the back of todo_more.txt). START is the first cat in todo_more.txt not painted; SKIP the painted cats past it.
REDO is left as it is. Run from paint_more/: python3 next_session.py, then kaggle kernels push -p kernel.
"""
import glob
import json
import re
from pathlib import Path

todo = Path("data/todo_more.txt").read_text().split()
done = set()
for f in glob.glob("out_s*/out/done.txt"):
    done |= set(Path(f).read_text().split())
mac = {json.loads(x)["cat"] for f in glob.glob("mac/out/log_mac*.jsonl") for x in Path(f).read_text().splitlines()
       if '"seconds"' in x}
painted = done | mac
start = next(i for i, c in enumerate(todo) if c not in painted)
skip = sorted(c for c in todo[start:] if c in painted)
run = Path("kernel/run.py")
s = run.read_text()
body = "".join(f'    "{c}",\n' for c in skip)
new = (f"START = {start}       # the first cat of todo_more.txt not painted (next_session.py)\n"
       f"# painted already, past START (Kaggle's done.txt and the Mac's log_mac*.jsonl; next_session.py): {len(skip)} cats\n"
       f"SKIP: set[str] = {{\n{body}}}\n")
s, n = re.subn(r"START = \d+[^\n]*\n(?:#[^\n]*\n)?SKIP[^=]*= (?:\{[^}]*\}|set\(\))[^\n]*\n", new, s, count=1)
assert n == 1, "START/SKIP block not found"
run.write_text(s)
print(json.dumps({"kaggle_done": len(done), "mac_done": len(mac), "start": start, "skip": len(skip),
                  "left": len(set(todo) - painted)}))
