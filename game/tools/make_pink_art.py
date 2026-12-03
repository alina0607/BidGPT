"""Makes the pink cat cafe's art: recoloured copies of LimeZu sheets in game/assets/limezu/pink/.

LimeZu's Modern Interiors is licensed (editing is allowed, sharing the files is not), so both the originals and
these copies stay out of this repo: game/assets/limezu/ is ignored by git. Run this after copying the originals in
(from the private bidgpt-art repo), and again whenever the colours below change.

Each sheet gets one rule per colour family, in HSV: warm colours (beige, wood, orange, red) turn pink, keeping
their lightness, so outlines, shading and the wood grain stay as drawn. Greys, whites and blues are left alone.

    ml/.venv/bin/python game/tools/make_pink_art.py      (needs numpy and Pillow)
"""

from pathlib import Path

import numpy as np
from PIL import Image

LIMEZU = Path(__file__).resolve().parents[1] / "assets" / "limezu"
OUT = LIMEZU / "pink"

PINK = 343 / 360        # rose pink
DEEP = 335 / 360        # a little towards raspberry, for wood


def rgb_to_hsv(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    v = rgb.max(-1)
    c = v - rgb.min(-1)
    s = np.where(v > 0, c / np.maximum(v, 1e-9), 0)
    safe = np.maximum(c, 1e-9)
    h = np.where(v == r, ((g - b) / safe) % 6, np.where(v == g, (b - r) / safe + 2, (r - g) / safe + 4)) / 6
    return np.where(c > 0, h, 0), s, v


def hsv_to_rgb(h, s, v):
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    choices = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)]
    out = np.zeros(h.shape + (3,))
    for k, (r, g, b) in enumerate(choices):
        m = i == k
        out[m] = np.stack([r[m], g[m], b[m]], -1)
    return out


def recolor(src, dst, *, wood_hue=DEEP, wood_sat=0.55, wood_light=0.06, red_sat=0.42, red_light=0.12):
    """Warm colours (hue 10°-65°: beige, wood, orange) → pink; reds (hue under 10° or over 330°) → softer pink."""
    image = np.asarray(Image.open(src).convert("RGBA")).astype(float) / 255
    rgb, alpha = image[..., :3], image[..., 3:]
    h, s, v = rgb_to_hsv(rgb)
    coloured = s > 0.12
    warm = coloured & (h >= 10 / 360) & (h <= 65 / 360)
    red = coloured & ((h < 10 / 360) | (h > 330 / 360))
    h2, s2, v2 = h.copy(), s.copy(), v.copy()
    h2[warm], s2[warm], v2[warm] = wood_hue, s[warm] * wood_sat, np.minimum(1, v[warm] + wood_light)
    h2[red], s2[red], v2[red] = PINK, s[red] * red_sat, np.minimum(1, v[red] + red_light)
    out = np.concatenate([hsv_to_rgb(h2, s2, v2), alpha], -1)
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA").save(OUT / dst)
    print(f"{dst}: {int(warm.sum())} warm and {int(red.sum())} red pixels turned pink")


# Walls, skirting and floors: the floor light, so the furniture stands out.
recolor(LIMEZU / "48x48" / "Tileset_48x48_13.png", "room.png", wood_sat=0.55, wood_light=0.14)
# Tablecloths (red and white check → pink and white); the appliances are grey and stay grey.
recolor(LIMEZU / "tilesets_768" / "Interiors_17_768x768_TILESETS_B_C_D_E.png", "kitchen.png")
# Chairs and tables: wood with a pink tint, a little deeper than the floor so they stand out on it.
recolor(LIMEZU / "tilesets_768" / "Interiors_16_768x768_TILESETS_B_C_D_E.png", "tables.png",
        wood_sat=0.45, wood_light=0.12)
