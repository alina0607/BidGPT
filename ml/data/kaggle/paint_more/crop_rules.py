"""The §4 whole-head rule on the 256 crops (PLAN.md 12-02): the mask is the crop's tri-map (1 cat, 0 background,
2 outside the photo), the photo's edges are where tri 2 begins, and photo2painting.rules decides "whole"."""
import glob, json, sys
from dataclasses import replace
import numpy as np
from PIL import Image
sys.path.insert(0, "/Users/alina/code/photo-to-painting-dataset")
from photo2painting.ingest import measure, TIPS, TIP_SLACK
from photo2painting.rules import reasons

def photo_rect(tri):
    """The photo's rectangle on the crop; an edge that reaches the crop's border is open (the photo goes on)."""
    inside = tri != 2
    ys, xs = np.nonzero(inside)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    n = tri.shape[0]
    inf = float("inf")
    return (-inf if x0 == 0 else x0, inf if x1 == n else x1, -inf if y0 == 0 else y0, inf if y1 == n else y1)

def whole_reason(target, tri, points):
    mask = (tri == 1).astype(np.float32)
    m = measure(Image.fromarray(target), mask, points)
    x0, x1, y0, y1 = photo_rect(tri)
    d = float(np.linalg.norm(points[0] - points[1])); s = TIP_SLACK * d
    tips_in = all(x0 - s <= x <= x1 + s and y0 - s <= y <= y1 + s for x, y in points[list(TIPS)])
    if not tips_in:
        m = replace(m, tips_in_photo=False, tip_cover=0.0)
    elif not m.tips_in_photo:  # the tip lies past the crop but still inside the photo: read the cover at the crop's edge
        m = replace(m, tips_in_photo=True)
    return reasons(m, points, mask)["whole"]

out = {}
for f in sorted(glob.glob(sys.argv[1] + "/repaint_*/inputs/shard_*.npz")):
    z = np.load(f, allow_pickle=False)
    for s, i, t, tr, p in zip(z["source"], z["id"], z["target"], z["tri"], z["points"]):
        out[f"{s}__{i}"] = whole_reason(t, tr, p.astype(np.float64))
    print(f, len(out), flush=True)
json.dump(out, open(sys.argv[2], "w"))
