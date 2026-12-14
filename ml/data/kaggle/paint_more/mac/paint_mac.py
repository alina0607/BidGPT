"""Paint paint-more cats on the Mac alongside the Kaggle sessions (owner 2026-12-14).

The same painter as the Kaggle kernel: the 11-14 snapshot (paint_whole/data/ml/tools and sellanything_ml, copied into
mac/ml), the inputs of paint-more-input (paint_more/data/ml/data, linked), tools/paint_stages.py --apart --no-gif.
Kaggle paints todo_more.txt from the front; the Mac from the back, and only cats that already have a sketch plan
(no SAM on the Mac). Painted cats stay in mac/ml/runs/paint_stages/<cat>/ for the replay check; mac/out/log_mac.jsonl
gets a line a cat (mac/out/log_macK.jsonl with --part K/N: N processes share the GPU, each every N-th cat).
Touch mac/STOP to stop each process after the cat it is painting.

    cd ~/code/brush-gpt && uv run --frozen python <paint_more>/mac/paint_mac.py [--device mps] [--limit N]
"""
import argparse
import glob
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PM = HERE.parent
ML = HERE / "ml"
ap = argparse.ArgumentParser()
ap.add_argument("--device", default="mps")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--limit", type=int, default=0, help="stop after this many cats (0: no limit)")
ap.add_argument("--part", default="0/1", help="K/N: this process paints every N-th cat from the K-th")
a = ap.parse_args()

todo = (PM / "data" / "todo_more.txt").read_text().split()
done = set()
for f in glob.glob(str(PM / "out_s*" / "out" / "done.txt")):
    done |= set(Path(f).read_text().split())
plans = {Path(p).stem for p in glob.glob(str(ML / "data" / "processed" / "sketch_plan" / "*" / "shard_*" / "*.npz"))}
k, nparts = map(int, a.part.split("/"))
(HERE / "out").mkdir(exist_ok=True)
log = HERE / "out" / (f"log_mac{k}.jsonl" if nparts > 1 else "log_mac.jsonl")
mine = {json.loads(x)["cat"] for f in (HERE / "out").glob("log_mac*.jsonl") for x in f.read_text().splitlines()
        if '"seconds"' in x}
cats = [c for c in reversed(todo) if c in plans and c not in done and c not in mine][k::nparts]

sys.path[:0] = [str(ML), str(ML / "tools")]
import paint_stages as PS  # noqa: E402

print(json.dumps({"part": a.part, "device": a.device, "cats": len(cats), "done_elsewhere": len(done), "done_here": len(mine)}), flush=True)
n = 0
for c in cats:
    if (HERE / "STOP").exists() or (a.limit and n >= a.limit):
        break
    t = time.time()
    try:
        sys.argv = ["paint_stages.py", "--apart", "--cat", c, "--device", a.device, "--no-gif", "--threads", str(a.threads)]
        PS.main()
        row = {"cat": c, "device": a.device, "seconds": round(time.time() - t, 1)}
    except Exception as e:
        row = {"cat": c, "device": a.device, "error": repr(e)[:500]}
    with log.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)
    n += 1
