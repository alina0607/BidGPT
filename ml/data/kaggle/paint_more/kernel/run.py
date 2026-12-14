"""Paint more cats for BrushGPT (owner 2026-12-10: the 11-14 painter as it painted the 7,316 training cats; after the
fixed-format retrain). The cats are todo_more.txt of alinachuang/paint-more-input (5,529 cats that pass the section 4
whole-head rule on the 256 crop and are not in furpal, shuffled once with seed 0), painted from START on.

The code is the 11-14 snapshot in alinachuang/paint-whole-input (its ml/tools and ml/sellanything_ml, the painter that
painted paint-whole-t4-c); only its data is not used. paint-more-input holds, under ml/data, each cat's repaint input
(target, tri, points, box, meta), its raw photo, and the sketch plans the Mac already has (3,586) with the plan's
template. A cat without a plan gets one first with tools/sketch_plan.py's plan_one (SAM facebook/sam-vit-base on the
CPU, downloaded from Hugging Face: internet on), saved exactly as its --batch saves one.

One process per T4, as paint-whole-t4-c: tools/paint_stages.py --apart. Each finished cat's stage1-7.npz, log.jsonl and,
when made here, its sketch_plan.npz are appended to /kaggle/working/out/paint_more_gpuK.tar and its folder removed.
No new cat starts after STOP_MIN minutes. DRY = True: a CPU dry run of two cats (one with a plan, one without)."""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

DRY = False
START = 1303       # the first cat of todo_more.txt this session paints (the next session: the first one not painted)
# painted already, past START (the GPUs take every other cat, so one ends ahead): out_s0*/out/done.txt
SKIP: set[str] = set()     # none after session 3
# painted in sessions 2 and 3 but held back by the Mac replay check (README, Sessions): painted again first
REDO = ["cat__CAT_DATASET_01__CAT_01__00000202_019", "cat__CAT_DATASET_01__CAT_02__00000511_003",
        "cat__CAT_DATASET_02__CAT_03__00000810_017", "cat__CAT_DATASET_01__CAT_02__00000509_027",
        "cat__CAT_DATASET_02__CAT_04__00001017_018"]
STOP_MIN = 400     # session 4: 7 h 17 min of the weekly 30 h left (2026-12-14), so 400 min, not the 680 a full session
                   # takes (173 s a cat per T4, about 470 cats; Kaggle ends a session at 720 minutes)
T0 = time.time()
W = Path("/kaggle/working")
code = Path(glob.glob("/kaggle/input/**/paint-whole-input/**/tools/paint_stages.py", recursive=True)[0]).parents[1]
todo_file = Path(glob.glob("/kaggle/input/**/todo_more.txt", recursive=True)[0])
data = todo_file.parent / "ml" / "data"
ml = W / "ml"
for d in ("tools", "sellanything_ml"):
    shutil.copytree(code / d, ml / d, dirs_exist_ok=True)
# ml/data: the inputs read-only from paint-more-input; the plan folder real, so plans made here can be written into it
(ml / "data" / "processed" / "sketch_plan" / "kaggle").mkdir(parents=True, exist_ok=True)
for rel in ("raw", "processed/repaint"):
    (ml / "data" / rel).exists() or (ml / "data" / rel).symlink_to(data / rel)
for p in (data / "processed" / "sketch_plan").iterdir():
    q = ml / "data" / "processed" / "sketch_plan" / p.name
    q.exists() or q.symlink_to(p)
(W / "out").mkdir(exist_ok=True)

todo = REDO + [c for c in todo_file.read_text().split()[START:] if c not in SKIP and c not in REDO]
if DRY:
    plans = {Path(p).stem for p in glob.glob(f"{data}/processed/sketch_plan/*/shard_*/*.npz")}
    todo = [next(c for c in todo if c in plans), next(c for c in todo if c not in plans)]
(W / "todo_session.txt").write_text("\n".join(todo) + "\n")
print(json.dumps({"code": str(code), "data": str(data), "start": START, "cats": len(todo), "dry": DRY,
                  "gpus": subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout if not DRY else ""}),
      flush=True)

WORKER = r'''
import json, os, sys, tarfile, time
from pathlib import Path
sys.path[:0] = ["/kaggle/working/ml", "/kaggle/working/ml/tools"]
k, n, todo, t0, stop, device = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
import matplotlib.font_manager as fm
font = fm.findfont("DejaVu Sans")
import numpy as np
import brush_lab, head_line, paint_stages as PS
import fur_judge as J
import sketch_plan as SP
PS.FONT = head_line.FONT = brush_lab.FONT = font
TMPL = np.load(PS.PLAN / "template.npz")["template"]


def plan_if_missing(c):
    """The cat's sketch plan, made and saved as sketch_plan.py --batch saves one, when no plan folder has it."""
    if next(PS.PLAN.glob(f"*/shard_*/{c}.npz"), None) is not None:
        return None
    f = J.repaint_file(c)
    z = np.load(f, allow_pickle=True)
    r = SP.plan_one(TMPL, z["target"], z["tri"], z["points"].astype(np.float64))
    pu = [np.r_[q["centre"], q["radii"], q["angle"], q["share"]] if q is not None else np.full(6, np.nan) for q in r["pupils"]]
    path = PS.PLAN / "kaggle" / f.parent.name / f"{c}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, yaw=r["pose"]["yaw"], pitch=r["pose"]["pitch"], roll=r["pose"]["roll"],
                        residual=r["pose"]["residual"], R=r["pose"]["R"],
                        head=np.array(r["head"] + [None], dtype=object)[:-1], eyes=np.array(r["eyes"]),
                        pupils=np.array(pu), nose=r["nose"] if r["nose"] is not None else np.zeros((0, 2)),
                        mouth=r["mouth"], tokens=np.array(r["tokens"]), version=np.array("sketch-plan-v1 (2026-10-19)"))
    tmp.rename(path)
    return path


cats = [c for i, c in enumerate(Path(todo).read_text().split()) if i % n == k]
tar = f"/kaggle/working/out/paint_more_gpu{k}.tar"
for c in cats:
    if time.time() - t0 > stop * 60:
        print(json.dumps({"gpu": k, "stop": "time", "minutes": round((time.time() - t0) / 60, 1)}), flush=True)
        break
    t = time.time()
    try:
        plan = plan_if_missing(c)
        tp = time.time() - t
        sys.argv = ["paint_stages.py", "--apart", "--cat", c, "--device", device, "--no-gif", "--threads", "2"]
        PS.main()
    except Exception as e:
        print(json.dumps({"gpu": k, "cat": c, "error": repr(e)[:500]}), flush=True)
        continue
    d = PS.OUT / c
    with tarfile.open(tar, "a") as tf:
        for f in sorted(d.iterdir()):
            if f.suffix in (".npz", ".jsonl"):
                tf.add(f, arcname=f"{c}/{f.name}")
        if plan is not None:
            tf.add(plan, arcname=f"{c}/sketch_plan.npz")
    for f in d.iterdir():
        f.unlink()
    d.rmdir()
    print(json.dumps({"gpu": k, "cat": c, "plan_made": plan is not None, "plan_s": round(tp, 1),
                      "seconds": round(time.time() - t, 1)}), flush=True)
'''
(W / "worker.py").write_text(WORKER)
device = "cpu" if DRY else "cuda"
procs = [subprocess.Popen([sys.executable, str(W / "worker.py"), str(k), "2", str(W / "todo_session.txt"), str(T0),
                           str(STOP_MIN), device],
                          env={**os.environ, "CUDA_VISIBLE_DEVICES": "" if DRY else str(k), "PYTHONWARNINGS": "ignore"},
                          stdout=open(W / "out" / f"log_gpu{k}.jsonl", "w"), stderr=subprocess.STDOUT, cwd=ml)
         for k in (0, 1)]
for k, p in enumerate(procs):
    p.wait()
    print(json.dumps({"gpu": k, "returncode": p.returncode, "minutes": round((time.time() - T0) / 60, 1)}), flush=True)
    print(open(W / "out" / f"log_gpu{k}.jsonl").read()[-4000:], flush=True)
done = []
for k in (0, 1):
    for line in open(W / "out" / f"log_gpu{k}.jsonl"):
        r = json.loads(line) if line.startswith("{") else {}
        if "cat" in r and "seconds" in r:          # a finished cat (the painter's own stage lines have no "cat")
            done.append(r["cat"])
(W / "out" / "done.txt").write_text("\n".join(done) + "\n")
print(json.dumps({"painted": len(done), "minutes": round((time.time() - T0) / 60, 1)}), flush=True)
shutil.rmtree(ml / "tools")
shutil.rmtree(ml / "sellanything_ml")
