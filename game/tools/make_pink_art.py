"""Makes the pink cat cafe's art in game/assets/limezu/pink/: recoloured copies of LimeZu sheets, the Kitchen sheet
at 48 px, and the animated GIFs (door, fridge, sink, burner, pan) as strips of frames (the engine draws PNGs).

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


def to_48(art, scale):
    """LimeZu pixel art at another scale → 48 px, pixel for pixel. scale 16: tripled. scale 32: the 32 px sheets are
    16 px art at 2x (every pixel a 2 × 2 block), so halved, then tripled. scale 48: as it is."""
    if scale == 32:
        a = np.asarray(art)
        assert np.array_equal(a[::2, ::2], a[1::2, 1::2]), "not 2x pixel art"
        art = art.resize((art.width // 2, art.height // 2), Image.NEAREST)
    if scale in (16, 32):
        art = art.resize((art.width * 3, art.height * 3), Image.NEAREST)
    return art


def sheet(src, dst, scale, **colours):
    """A sheet at 48 px; recoloured when colours are given (pass pink=True for the defaults), else as drawn."""
    pink = colours.pop("pink", False) or bool(colours)
    art = to_48(Image.open(src).convert("RGBA"), scale)
    if pink:
        art, _, _ = pinken(art, **colours)
    OUT.mkdir(parents=True, exist_ok=True)
    art.save(OUT / dst)
    print(f"{dst}: {art.width} × {art.height}{' recoloured' if pink else ''}")


def customer(dst, hair, trousers):
    """A customer: Molly (the waiter) with other hair and trousers, for every frame of her sheet. Her hair is the
    saturated, not too light warm colour (her skin is the light, paler one); her trousers and eyes are the blues.
    hair = (hue, saturation scale, value scale); trousers = (hue, saturation scale)."""
    image = np.asarray(Image.open(LIMEZU / "48x48" / "Molly_48x48.png").convert("RGBA")).astype(float) / 255
    rgb, alpha = image[..., :3], image[..., 3:]
    h, s, v = rgb_to_hsv(rgb)
    hair_px = (h >= 10 / 360) & (h <= 45 / 360) & (s > 0.45) & (v < 0.92)
    blue_px = (h >= 190 / 360) & (h <= 250 / 360) & (s > 0.15)
    h2, s2, v2 = h.copy(), s.copy(), v.copy()
    h2[hair_px], s2[hair_px], v2[hair_px] = hair[0], np.clip(s[hair_px] * hair[1], 0, 1), np.clip(v[hair_px] * hair[2], 0, 1)
    h2[blue_px], s2[blue_px] = trousers[0], np.clip(s[blue_px] * trousers[1], 0, 1)
    out = np.concatenate([hsv_to_rgb(h2, s2, v2), alpha], -1)
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray((out * 255 + 0.5).astype(np.uint8), "RGBA").save(OUT / dst)
    print(f"{dst}: {int(hair_px.sum())} hair and {int(blue_px.sum())} blue pixels recoloured")


def strip(src, dst, scale, height=None, **colours):
    """An animated GIF's frames side by side at 48 px, in a PNG (the engine draws PNGs, not GIFs). The frame size and
    count are what the game expects, so they are printed; `height` keeps only the frames' top rows; colours as for
    sheet()."""
    pink = colours.pop("pink", False) or bool(colours)
    frames = [to_48(frame.convert("RGBA"), scale) for frame in ImageSequence.Iterator(Image.open(src))]
    if height:
        frames = [frame.crop((0, 0, frame.width, height)) for frame in frames]
    w, h = frames[0].size
    art = Image.new("RGBA", (w * len(frames), h))
    for i, frame in enumerate(frames):
        art.paste(frame, (i * w, 0))
    if pink:
        art, _, _ = pinken(art, **colours)
    OUT.mkdir(parents=True, exist_ok=True)
    art.save(OUT / dst)
    print(f"{dst}: {len(frames)} frames of {w} × {h}")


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
strip(LIMEZU / "32x32" / "animated_door_big_5_32x32.gif", "door.png", 32, wood_sat=0.45, wood_light=0.12)

# The kitchen (LimeZu's Kitchen theme): counters with pink wooden fronts, and the same sheet as drawn for the food and
# the dishes (recoloured, carrots and omelettes would turn pink too).
KITCHEN = LIMEZU / "32x32" / "12_Kitchen_32x32.png"
sheet(KITCHEN, "kitchen12.png", 32, wood_sat=0.45, wood_light=0.12)
sheet(KITCHEN, "food.png", 32)
# The kitchen's animations, as drawn (they are grey steel).
strip(LIMEZU / "48x48" / "animated_fridge_grey_48x48.gif", "fridge.png", 48)
strip(LIMEZU / "48x48" / "animated_kitchen_oven_1cooker_48x48.gif", "burner.png", 48)
strip(LIMEZU / "48x48" / "animated_kitchen_pan_with_omelette_48x48.gif", "pan.png", 48)
strip(LIMEZU / "16x16" / "animated_kitchen_sink_1.gif", "sink.png", 16)
# The receptionist at the door: only her and her laptop (the top 75 rows); the game sits her behind a pink counter
# instead of the GIF's own strip of wooden desk, which doesn't join up with any counter on the sheets.
strip(LIMEZU / "48x48" / "animated_receptionist_48x48.gif", "receptionist.png", 48, height=75)

# Customers: LimeZu's only walking characters here are the chef and Molly (the waiter), so the customers are Molly
# with other hair and trousers.
customer("customer_1.png", hair=(0.08, 0.35, 0.42), trousers=(140 / 360, 1.2))   # black hair, green
customer("customer_2.png", hair=(48 / 360, 0.75, 1.25), trousers=(330 / 360, 1.1))   # blonde, plum
customer("customer_3.png", hair=(280 / 360, 0.6, 0.8), trousers=(35 / 360, 1.3))    # purple, tan
customer("customer_4.png", hair=(5 / 360, 0.95, 0.95), trousers=(170 / 360, 1.0))   # red, teal
