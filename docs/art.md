# Character art spec

What to produce so buyers (and later other characters) can be animated in the game. The format
follows the one the CS529 projects already use for the monkey, so the same sheets work in both.

## The reference: the CS529 monkey (measured)

| | Idle | Jump | Walk |
|---|---|---|---|
| File | `MonkeyIdle.png` | `MonkeyJump.png` | `MonkeyWalk.png` |
| Image | 32×32 | 32×32 | 96×96 |
| Grid (`LoadTexture(cols, rows, …)`) | 1×1 | 1×1 | 3×3 |
| Frames (`Play(count, delay, loop)`) | 1, 0 s, no loop | 1, 0 s, no loop | **8** of the 9 cells, 0.05 s (20 fps), loop |
| Mesh UV size | 1 × 1 | 1 × 1 | 1/3 × 1/3 |

- One PNG per animation state; each is a grid of equal cells; frame *i* is at column `i % cols`,
  row `i / cols` (row-major, top-left first); trailing cells may be empty (the walk's 9th).
- Indexed-color (palette) PNG with a transparent color: pixel art.
- Drawn at `Scale 128` from a 32 px cell: an exact 4× enlargement, so pixels stay square.
- The mesh's UV size must equal `1/cols × 1/rows` of the sheet, or frames bleed into each other.

## What the game needs

Buyers sit in the cards on the left of the selling screen. Their animation should follow what the
round already reports for each buyer, so nothing new has to be invented on the server:

| State | When (server event) | Frames | Frame time | Loop |
|---|---|---|---|---|
| `idle` | waiting | 4 | 0.20 s | yes |
| `talk` | asks a question, or a reply line is theirs | 4 | 0.12 s | yes, while their line is newest |
| `happy` | reaction with Δ > 0 | 6 | 0.08 s | once, then `idle` |
| `unhappy` | reaction with Δ < 0 | 6 | 0.08 s | once, then `idle` |
| `leave` | interest hits the walk-away limit | 8 | 0.05 s | once, then hidden |
| `win` | the player sells to them | 6 | 0.08 s | once, hold the last frame |

Per character: **6 PNG sheets**. The 30 buyer names share a smaller set of looks (a name maps to a
look by hash): 8 looks × 6 states = **48 sheets**.

### File format

- **PNG, 8-bit RGBA** (straight alpha, not premultiplied), sRGB. Indexed PNGs with a transparent
  color like the monkey's also load (they are converted to RGBA), but RGBA is the safer default.
- **Cell 64×64 px** (the cards are about 120 px tall; 64 px drawn at 2× = 128 px). Every state of
  every look uses the same cell size and the same **anchor: bottom center (32, 62)**, so states can
  be swapped without the character jumping.
- **Grid**: one row per sheet (`frames × 1`, e.g. 256×64 for 4 frames). That avoids the empty-cell
  bookkeeping; a CS529-style square grid also works if the metadata says how many frames are used.
- **1 px transparent margin inside each cell**, so no frame's pixels touch the next cell.
- **Facing right** (toward the conversation). Mirroring is a negative x scale, so left-facing art isn't needed.
- Pixel art, nearest-neighbor scaling only, integer zoom (1×, 2×, 3×).

### Metadata (one JSON per look)

The numbers `LoadTexture(cols, rows, file)` and `Play(count, delay, loop)` take, in a file instead of code:

```json
{
  "look": "look01",
  "cell": [64, 64],
  "anchor": [32, 62],
  "states": {
    "idle":    { "file": "look01_idle.png",    "cols": 4, "rows": 1, "frames": 4, "frame_time": 0.20, "loop": true },
    "talk":    { "file": "look01_talk.png",    "cols": 4, "rows": 1, "frames": 4, "frame_time": 0.12, "loop": true },
    "happy":   { "file": "look01_happy.png",   "cols": 6, "rows": 1, "frames": 6, "frame_time": 0.08, "loop": false },
    "unhappy": { "file": "look01_unhappy.png", "cols": 6, "rows": 1, "frames": 6, "frame_time": 0.08, "loop": false },
    "leave":   { "file": "look01_leave.png",   "cols": 8, "rows": 1, "frames": 8, "frame_time": 0.05, "loop": false },
    "win":     { "file": "look01_win.png",     "cols": 6, "rows": 1, "frames": 6, "frame_time": 0.08, "loop": false }
  }
}
```

Files: `game/assets/characters/<look>/<look>_<state>.png` + `<look>.json`.

## If the art is generated (not drawn)

Image generators produce one large, soft image at a time and are poor at keeping a character
identical across frames. What works better:

1. Generate **one** clean reference per look (front-ish, facing right, plain background).
2. Turn it into pixel art at the cell size: crop, scale down with nearest neighbor to 64 px tall,
   reduce to a small palette (≤ 32 colors), make the background transparent.
3. Make the frames from that one image: hand edits in a pixel editor (Aseprite, Piskel), or let
   the engine animate a single frame (bob for `idle`, squash for `talk`, a hop for `happy`, a
   shake for `unhappy`, slide out for `leave`). A single frame per state plus engine motion is
   the cheapest version that still reads clearly.

## In the engine

Done (2026-10-04):

- `Backend::LoadTexture(path)` / `TextureSize` / `DrawSprite(texture, UVRect, topLeft, size, alpha)`
  in the OpenGL, DGL and null backends. The null backend really decodes the PNG, so a headless run
  (and CI's end-to-end test) fails on missing or broken art.
- `sa::SpriteSheet` (frame → cell UV, row-major, clamped to the frames in use) and `sa::Animation`
  (`Play(count, frameTime, loop)`, as CS529's `Animation`), unit-tested in `engine/tests/sprite_test.cpp`
  including the monkey's 3×3 / 8-frame walk.
- Pixel art stays sharp: nearest-neighbour sampling and clamped edges (OpenGL), `DGL_TSM_POINT` /
  `DGL_AM_CLAMP` (DGL), drawn at 1× (64 px) in the buyer cards.
- `DrawSprite` takes an alpha, not a tint color: DGL mixes toward a tint where OpenGL would
  multiply, and one meaning across backends matters more than tinting.
- The server reports a `mood` per buyer (docs/protocol.md); `game/src/Characters.cpp` maps it to a
  state, plays reactions once and settles back to idle, walks a leaving buyer off with a fade, and
  picks a look per buyer from a stable hash of the name.

`scripts/make_placeholder_art.py` draws stand-in sheets for 4 looks in exactly this format (each
frame is drawn on its own cell and rejected if it reaches the 1 px margin), so real art replaces
PNGs and nothing else.

## Two themes: studio (default) and market

The game has two looks, chosen when it starts (`game/src/Stage.h`, `stage::Theme`):

| Theme | How | What it is |
|---|---|---|
| **Studio** | default | The software look: a plain canvas with a dot grid, white cards, Inter, one indigo accent, a bar across the top with the steps of a sale. No painted world and no characters on screen. |
| **Market** | `--market` | The painted market described in the rest of this file: the watercolor world, the girl, the buyers as figures. |

Each theme has its own folder of art in the same layout, so the code only swaps the folder: `game/assets/` for the
market and `game/assets/studio/` for the studio. The studio's art is **drawn by code**, by
`python3 scripts/make_studio_art.py` (flat shapes, soft shadows and the font atlas; no painted or generated
illustration), from `art/studio/Inter-Medium.ttf` and `Inter-SemiBold.ttf` (SIL OFL, `art/studio/OFL.txt`):

- `stage/background.png`, `stall.png` (the drawing canvas as a window card; the same cloth rectangle as the stall, so
  strokes, the classifier and the AI's drawings land where they did), `shelter.png` (the cat gallery; the same easel
  rectangles), `layout.json`, `round_fill.png` / `round_edge.png`;
- `ui/*.png` and `ui/skins.json`: the nine-slice cards and buttons, each skin's cut and the colour of the text on it
  (the market's cuts stay in `Stage.cpp`);
- `fonts/inter.png` / `inter.txt`: Medium up to 22 px, SemiBold above, in the format `sa::LoadFont` reads.

The palette the game draws with is in `game/src/Ui.h` (`UseStudioPalette`); the studio's own pieces (cards, avatars,
chips, the steps in the bar, and the row that lays out one buyer's reasoning) are in `game/src/Studio.h`.

**What each screen does in the studio theme**

| Screen | Studio layout |
|---|---|
| Selling round (`RoundScene.cpp`) | Three columns: the listing and the last exchange; **one row per buyer** (who they are, what they care about, their offer, how the last answer moved it, the offers so far as a step chart, and the reason in their own words; a line from an earlier exchange is marked as earlier); the player's move. Clicking a buyer's row opens "How they picture it at home". |
| Confirm (`ConfirmScene.cpp`) | The drawing in a card, the classifier's guesses as a list. |
| Buying a cat (`BuyScene.cpp`) | The sale's lines on the left, the same buyer rows in the middle (the player's own row last), the player's turn on the right. |
| Drawing, doodle board, cat gallery, comparison | The market's layout with the studio's art, palette and font (no layout of their own yet). |

Without `SetTheme` the theme is Market, so the tests see the game as it was; `main.cpp` picks Studio.

## The world and the girl

### Non-negotiable animation consistency

- Never generate or repaint one character keyframe independently and splice it into an existing animation.
  Reject it if palette, value, brush texture, outline, anatomy, head/body ratio, leg length, boot size, or
  rendering detail differs from the approved source set.
- Idle, turn, walk-away, walk-toward, run and jump use one fixed on-screen figure height and one visual palette.
  Moving along the screen's y axis must not scale a character, and changing state must never pop in size.
- Create new motion only by editing or warping pixels from the approved source set, or replace the whole action
  set with one jointly authored set. A separately generated replacement frame is not an acceptable fix.
- Before committing, run `scripts/audit_girl_animation.py` and `scripts/record_girl_animation.py`. The first
  rejects unequal phase timing, head-size pulsing, color drift and repeated silhouettes; the second records
  real gameplay with a held direction key. Also inspect its contact sheet and GIF before handoff.

Every screen is drawn in one world (`game/assets/stage/`), built from the owner's source art in `art/stage/` by
`python scripts/make_stage_art.py`:

| Source | Becomes | Notes |
|---|---|---|
| `background_strip.png` → `background_tile_crossfade.png` | `background.png` (720 high) | the strip's last 240 px cross-fade into its start, so it repeats without a seam; drawn as many times as the screen needs |
| `stall_cloth.png` (on black) | `stall.png` + `stall.json` | `cloth` is where one draws: the 1240-unit canvas the game keeps strokes in is shown there |
| `cat_shelter.png` | `shelter.png` + `shelter.json` | `easels` are the eight blank canvases, for adoptable cats later |
| `girl_idle.gif` (12 frames on cream) | `girl_idle.png` + `.json` | front view, cut out of the cream |
| `run_idle_style_v1/frames/frame-<n>.png` | `girl_run.png` + `.json` | approved eight-pose loop at 120 ms per frame, preserved without recoloring or per-pose fitting; cells 1–8 are the active loop |
| `girl_turn_v2/turn-sheet-final.png` + exact runtime idle reference | `girl_transition.png` + `.json` | 12 small-angle poses at 55 ms, reversed on return; common scale and foot registration. Replaces the historical turn's mismatched face and proportions. Cell 0 is pixel-identical to current idle. |
| `girl_walk.gif` (30 frames) | `girl_walk.png` + `.json` | `parts` away 0–11 (up the screen, from behind), turn 12–17, toward 18–29 (down, facing the camera); the turn plays backwards to turn away |
| `npc_<n>.gif` (30 frames) | `npc_<n>.png` + `.json` | a painted buyer: `parts` away 0–11 (walking up, seen from behind), turn 12–17, toward 18–29 (walking off, facing the camera) |
| `Nunito.ttf` (SIL OFL, `fonts/OFL.txt`) | `fonts/nunito.png` + `.txt` | white glyphs at six sizes, drawn in any color |

Painted buyers (`Npc.h`): the n-th buyer of a round is `npc_n` while there are drawings, the rest stay pixel
sprites. Each walks only a short distance up from the flowers at the bottom of the screen to their place in front
of the stall (0.7 s apart, always at the same figure height) and stands there seen from behind; a buyer who loses interest
turns and walks back out through the flowers. Their tag shows only while they stand there, and once they are
gone. Add a buyer by dropping `npc_<n+1>.gif` into `art/stage/` and running the script.

`layout.json` places things and is never overwritten by the script, so it can be tuned by hand: each object's
image, world x of its centre (0 is the stall), the screen y it stands on (`bottom`) and its drawn `height`; the
ground line, the girl's height and start, and the buyers' sprite scale.

The girl (`Girl.h`) moves with WASD or arrows, jumps with Space, slides with Shift, kicks with J and casts
a heart wave with K. Clicking an input focuses it; focused input consumes gameplay keys (Esc leaves it).
Horizontal running starts and stops through the idle-matched 0.66 s turn.
Jump landing, sliding, kicking and casting finish through the same 0.66 s return.
Idle keeps its original artwork/blink and adds a continuous torso breath (0–1.4 screen pixels of rise)
and 0.65-pixel sway. The head translates rigidly without scaling, and boots remain fixed; the complete
breath/sway cycle closes every 7.2 seconds. The old historical turn atlas is no longer used.
Vertical walking finishes the current half-step over 0.30 s, keeping a rear-facing planted idle when appropriate.
Every direction and action uses the
same fixed figure height. There are no limits on where she may go yet. The camera stays put while she is in the middle of
the screen and follows her past it. Faces (sheepish, angry, anxious;
see `Stage.h`) are drawn only if `girl_<face>.png` exists; the old ones were in the previous drawing style.

Painted art is sampled smoothly (`TextureFilter::Smooth`), so every sheet cell has a transparent border; the
buyers' pixel art stays crisp (`TextureFilter::Pixel`).
