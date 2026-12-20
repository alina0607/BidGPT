# Painting more cats for BrushGPT (2026-12-10)

Owner's decisions (2026-12-10): paint with the **11-14 painter** (as it painted the 7,316 training cats, without the
11-18 pupil change); **rebuild the candidate list on the Mac**; **retrain the fixed format first, then paint**.

## The list: `candidates_whole_pass.json` (5,529 cats)

- Base: the 14,761 Kaggle crops (`brush-repaint-afhq` + `brush-repaint-cat`, downloaded to `../../kaggle_dl/`)
  minus the 7,025 already in furpal = 7,736.
- Rule: `photo2painting.rules` "whole" on the 256 crop, mask = tri 1, the crop taken as the photo
  (`variants.py`, variant A). 5,530 pass (CAT 4,453, AFHQ 1,077). The lost 12-02 list had 5,595
  (CAT 4,515, AFHQ 1,080); its script is gone, so the 62 CAT cats of difference are not explained. The same rule
  passes 6,984 of the 7,025 painted cats. Variants B and C (`variants.py`, `crop_rules.py`) were further off.
- Duplicates (`dups.py`, `dup_pairs.png`): `afhq__pixabay_cat_001440` is the held `afhq__pixabay_cat_004095`,
  dropped. 55 of the 688 held cats have no crop here and were not compared.

## Inputs: Kaggle dataset `alinachuang/paint-more-input` (folder `data/`)

- `ml/data/processed/repaint/inputs_cat/shard_NNN/<cat>.npz`: target, tri, points, box, meta from the crop shards;
  for the 3,654 cats that already had a repaint file on the Mac, all four arrays are identical (0 differ).
- `ml/data/raw/...`: the 5,529 raw photos from this Mac (1.26 GB), where `head_line.photo_path` reads them.
  The box cut of the photo matches the crop's framing; about half the crops differ in fine texture (resampling),
  and the painted furpal cats show the same share (287 of 580), so these are the photos the 11-14 painter used.
- `ml/data/processed/sketch_plan/`: the 3,586 plans this Mac already has, and `template.npz`.
  The other 1,943 cats get a plan in the kernel, before they are painted.
- `todo_more.txt`: the 5,529 cats, shuffled once (seed 0), so each session paints a fair sample.

## Kernel: `kernel/` (`alinachuang/paint-more`, T4 x2, internet on for SAM)

Code from `alinachuang/paint-whole-input` (the 11-14 snapshot that painted `paint-whole-t4-c`). One worker per T4,
`paint_stages.py --apart`; a cat without a plan gets one first (`sketch_plan.plan_one`, SAM on the CPU, saved as
`--batch` saves it). Output: `out/paint_more_gpu{0,1}.tar` (each cat's stage1-7.npz, log.jsonl and a new
`sketch_plan.npz`), `out/log_gpu*.jsonl`, `out/done.txt`.

Sessions: about 470 cats each (173 s a cat per T4, 680 minutes), so about 12 sessions. For the next session set
`START` in `kernel/run.py` to the first index of `todo_more.txt` not in any `done.txt`, then
`kaggle kernels push -p kernel`.

`dry/` is the same script with `DRY = True` (CPU, two cats: one with a plan, one without).

## Sessions

| session | START | painted | plans made here | stop | where on the Mac |
|---|---|---|---|---|---|
| 1 (2026-12-11, version 1) | 0 | 439 (GPU0 218, GPU1 221), 0 errors | 160 | time, 682.5 min | `out_s01/`; cats in `runs/paint_stages/`, plans in `data/processed/sketch_plan/kaggle/` |
| 2 (2026-12-12, version 2) | 436, `SKIP` = the 3 cats GPU1 painted past it | 438 (218, 220), 0 errors | 164 | time, 681 min | `out_s02/`; 435 cats in `runs/paint_stages/`, 3 held in `runs/paint_stages_remote/` |
| 3 (2026-12-13, version 3) | 875, `SKIP` = 2 cats | 426 (213, 213), 0 errors | 141 | time, 681 min | `out_s03/`; 424 cats in `runs/paint_stages/`, 2 held |
| 4 (2026-12-14, version 4) | 1303, `SKIP` none, `REDO` = the 5 held cats first; `STOP_MIN` 400 | 261 (133, 128), 0 errors | 87 | time, 403 min | `out_s04/`; 257 in `runs/paint_stages/` (the 5 repaints all passed, 0 pixels off), 4 held |
| 5 (2026-12-19, version 5) | 1555, `SKIP` = 782 (2 Kaggle, 780 Mac), `REDO` none; `STOP_MIN` 680 | 436 (220, 216), 0 errors | 160 | time, 681 min | `out_s05/`; all 436 in `runs/paint_stages/` |
| 6 (2026-12-20, version 6) | 1992, `SKIP` = 846 (3 Kaggle, 843 Mac), `REDO` = session 4's 4 held cats; `STOP_MIN` 680 | running | | | |

Session 1: 170 s a cat with a plan, 213 s without (the plan 43 s on the CPU, not the 164.6 s of the dry run), so 439
cats, not 470. The two GPUs take every other cat, so a session ends with one GPU a cat or two ahead: the next `START`
is the first cat not in any `done.txt`, and `SKIP` holds the cats past it that are painted.
All 439 passed the check `tools/remote_paint.py merge` makes (seven stages, every float finite, the stage-7 canvas
painted again from the saved strokes on the Mac CPU: max diff 0.033, 36 pixels off in all), run with brush-gpt's uv
Python (this Mac's own has no torch or modal), each cat's `check.json` written. The 160 plans are byte for byte the
copies in the tars. Not in git (`.gitignore`): `data/ml/` (the photos and inputs), the tars and `out_*/ml/`.

Session 2: the 3 cats held back failed the replay check by a little (`…CAT_01__00000202_019`: 13 pixels off, the
limit 10, max diff 0.0046; `…CAT_02__00000511_003` and `…CAT_03__00000810_017`: 1 pixel off each but max diff 0.151 and
0.098, the limit 0.05). Session 3 held 2 more the same way (`…CAT_02__00000509_027`, `…CAT_04__00001017_018`: 1 pixel off, max diff 0.069 and
0.087); the other 424: max diff 0.046, 37 pixels off in all.
They are in a `done.txt`; the owner (2026-12-13): paint them again. `REDO` in `kernel/run.py` puts all 5 first in
session 4. Its push (2026-12-14) failed twice on Kaggle's side ("An error occurred while saving the entity changes"),
not the quota: 7 h 17 min of 30 h were left. The third push went through. `STOP_MIN` is 400 for it, so it ends
before the quota does (a run Kaggle stops for the quota may lose its output); a full session needs about 11.4 h. Two of them had their plan made on Kaggle in session 2; the repaint
makes it again, and that plan replaces the one in `sketch_plan/kaggle/`. The held folders go once the repaint passes.
The other 435: max diff 0.031, 39 pixels off in all.

Kaggle datasets (private, one per session: a new version of a dataset uploads every file again):
`alinachuang/paint-more-s01` = `upload_s01/` (`paint_more_s01.tar`, the 439 cat folders with `check.json`, 4.3 GB, and
`done_s01.txt`). Version 1 had 4,550 macOS `._` files in it (3,233 named `._*.npz`), which this Mac's `tar tf` does not show;
version 2 is the tar made with `COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs`: 4,112 files, 0 `._` (listed on Kaggle).


## The Mac (from 2026-12-14)

The owner (2026-12-14): paint on the Mac too, alongside Kaggle. `mac/paint_mac.py` runs the same painter: the 11-14
snapshot of `paint_whole/data/ml` (its `tools` and `sellanything_ml`, copied unchanged into `mac/ml/`; the working copy's
`tools/paint_stages.py` has changed since and is not used), the inputs of `data/ml/data` linked in as the kernel links
them, `paint_stages.py --apart --no-gif`, on the M5's GPU (`--device mps`), in brush-gpt's uv Python. It paints
`todo_more.txt` from the back, and only cats that already have a sketch plan (2,748 of the 4,226 left on 2026-12-14;
there is no SAM on the Mac), so it and Kaggle (from the front) do not meet. Two processes share the GPU
(`--part 0/2`, `--part 1/2`, under `caffeinate -i`): 226 s a cat alone, 400 s a cat each with two, so about 200 s a
cat, about 430 a day. The first 5 passed the replay check with 0 pixels off (max diff 0.0005: the replay runs on the
machine that painted). Painted cats stay in `mac/ml/runs/paint_stages/` until checked; `mac/out/log_mac*.jsonl` is the
Mac's `done.txt`. `touch mac/STOP` stops both after the cat each is painting.

`next_session.py` sets `START` and `SKIP` in `kernel/run.py` from both Kaggle's `done.txt` and the Mac's logs, so a
Kaggle session never paints a cat the Mac has painted. Run it before every push from session 5 on. Session 4 (running)
paints from 1303 for 400 minutes and cannot reach the Mac's cats.

2026-12-19: the quota was back (30 h). Session 4's 4 held cats (`afhq__flickr_cat_000717`, `…CAT_01__00000206_022`,
`…CAT_03__00000832_024`, `…CAT_06__00001475_024`: 2, 22, 1, 1 pixels off) are `REDO` for session 6; session 5 was pushed
before session 4 was checked. The Mac had painted 788 cats in five days, 0 errors (about 155 a day, not 430: it was
not painting all the time); the 781 finished at the check all passed it (max diff 0.049, 51 pixels off in all) and are
in `runs/paint_stages/`. Their stage-7 l1 is the Kaggle cats' (median 0.0535 against 0.0527, p90 0.084 against 0.081).
`runs/paint_stages/`: 2,336 cats, 26 GB.

2026-12-20: session 5 painted 436 cats in 681 minutes (median 175 s a cat, stage-7 l1 median 0.051), 0 errors, and made
160 plans (now 709 in `sketch_plan/kaggle/`, none clashing). With the Mac's next 62 cats, 498 were checked: 497 passed
and are in `runs/paint_stages/`; 1 is held in `runs/paint_stages_remote/` (`afhq__pixabay_cat_000020`, a Mac cat, 1 pixel
off, max 0.152) and is `REDO` in `kernel/run.py` for session 7 (move it out of `paint_stages_remote/` before unpacking
session 7). Session 4's 4 held folders were moved out before session 5 was unpacked; session 6 repaints them.
Session 6 (version 6) was pushed with 2,695 cats on its list (4 `REDO` + the 2,691 not painted by Kaggle or the Mac).
`runs/paint_stages/`: 2,833 cats, 31 GB.
