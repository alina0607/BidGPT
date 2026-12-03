"""Makes the pink cat cafe's art: recoloured copies of LimeZu sheets in game/assets/limezu/pink/, and the door's
opening animation as a strip of frames (the engine draws PNGs, not GIFs).

LimeZu's Modern Interiors is licensed (editing is allowed, sharing the files is not), so both the originals and
these copies stay out of this repo: game/assets/limezu/ is ignored by git. Run this after copying the originals in
(from the private bidgpt-art repo), and again whenever the colours below change.

Each sheet gets one rule per colour family, in HSV: warm colours (beige, wood, orange, red) turn pink, keeping
their lightness, so outlines, shading and the wood grain stay as drawn. Greys, whites and blues are left alone.

    ml/.venv/bin/python game/tools/make_pink_art.py      (needs numpy and Pillow)
"""

from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence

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


def recolor(src, dst, **colours):
    """Writes a recoloured copy of the image file `src` to pink/`dst` (see pinken for the colours)."""
    out, warm, red = pinken(Image.open(src), **colours)
    OUT.mkdir(parents=True, exist_ok=True)
    out.save(OUT / dst)
    print(f"{dst}: {warm} warm and {red} red pixels recoloured")


def pinken(picture, *, wood_hue=DEEP, wood_sat=0.55, wood_light=0.06, red_sat=0.42, red_light=0.12):
    """Warm colours (hue 10°-65°: beige, wood, orange) → wood_hue; reds (hue under 10° or over 330°) → softer pink."""
    image = np.asarray(picture.convert("RGBA")).astype(float) / 255
    rgb, alpha = image[..., :3], image[..., 3:]
    h, s, v = rgb_to_hsv(rgb)
    coloured = s > 0.12
    warm = coloured & (h >= 10 / 360) & (h <= 65 / 360)
    red = coloured & ((h < 10 / 360) | (h > 330 / 360))
    h2, s2, v2 = h.copy(), s.copy(), v.copy()
    h2[warm], s2[warm], v2[warm] = wood_hue, s[warm] * wood_sat, np.minimum(1, v[warm] + wood_light)
    h2[red], s2[red], v2[red] = PINK, s[red] * red_sat, np.minimum(1, v[red] + red_light)
    out = np.concatenate([hsv_to_rgb(h2, s2, v2), alpha], -1)
    return Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA"), int(warm.sum()), int(red.sum())


def door_strip(src, dst, **colours):
    """The door GIF's frames side by side, at the cafe's 48 px scale, recoloured.

    The 32 px door is 16 px art drawn at 2x (every pixel is a 2 × 2 block), so it is halved and then tripled, which
    is exactly LimeZu's 48 px scale. A frame becomes 48 × 144; the closed door fills rows 57-140 of it.
    """
    frames = []
    for frame in ImageSequence.Iterator(Image.open(src)):
        art = frame.convert("RGBA")
        assert np.array_equal(np.asarray(art)[::2, ::2], np.asarray(art)[1::2, 1::2]), "not 2x pixel art"
        small = art.resize((art.width // 2, art.height // 2), Image.NEAREST)
        frames.append(small.resize((small.width * 3, small.height * 3), Image.NEAREST))
    w, h = frames[0].size
    strip = Image.new("RGBA", (w * len(frames), h))
    for i, frame in enumerate(frames):
        strip.paste(frame, (i * w, 0))
    out, warm, red = pinken(strip, **colours)
    OUT.mkdir(parents=True, exist_ok=True)
    out.save(OUT / dst)
    print(f"{dst}: {len(frames)} frames of {w} × {h}, {warm} warm pixels recoloured")


# Walls, skirting and floors: the floor light, so the furniture stands out.
recolor(LIMEZU / "48x48" / "Tileset_48x48_13.png", "room.png", wood_sat=0.55, wood_light=0.14)
# Tablecloths (red and white check → pink and white); the appliances are grey and stay grey.
recolor(LIMEZU / "tilesets_768" / "Interiors_17_768x768_TILESETS_B_C_D_E.png", "kitchen.png")
# Chairs and tables: wood with a pink tint, a little deeper than the floor so they stand out on it.
recolor(LIMEZU / "tilesets_768" / "Interiors_16_768x768_TILESETS_B_C_D_E.png", "tables.png",
        wood_sat=0.45, wood_light=0.12)
# The same room sheet in cream, for the walkway along the back wall: its floor tiles are only drawn in warm colours,
# so a pink copy would look like the rest of the floor.
recolor(LIMEZU / "48x48" / "Tileset_48x48_13.png", "cream.png", wood_hue=40 / 360, wood_sat=0.35, wood_light=0.18)
# The front door, in the tables' pink wood.
door_strip(LIMEZU / "32x32" / "animated_door_big_5_32x32.gif", "door.png", wood_sat=0.45, wood_light=0.12)
