"""Writes game/assets/cafe/cafe.tmj, the first cat cafe room, as a Tiled map (JSON).

The map is only tile numbers: the LimeZu images it points at are licensed and are not in this repo
(get them from the private bidgpt-art repo into game/assets/limezu/). Open the result in Tiled to keep
editing it by hand; run this again only to start over.

Tile numbers: 0 = empty, and a tile set's numbers start at its firstgid (Tiled's rule). `cell(set, id)` below
takes the cell number printed on the sheet (row by row from 0) and adds the set's firstgid.

    python game/tools/make_cafe_map.py
"""

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "assets" / "cafe" / "cafe.tmj"
COLS, ROWS, TILE = 20, 12, 48

# name, image (relative to the map), size in pixels, solid cells. The pink sheets are made by make_pink_art.py.
SETS = [
    ("room", "../limezu/pink/room.png", (480, 672), []),
    ("tables", "../limezu/pink/tables.png", (768, 768),
     [36, 68]),             # chair seats (their backrests, 20 and 52, can be walked behind)
    ("kitchen", "../limezu/pink/kitchen.png", (768, 768),
     [22, 23, 38, 39,       # fridges, below their tops (6, 7)
      136,                  # cooktop
      169, 170, 171,        # glass display counter (its bottom edge, 185-187, is a thin strip: walkable)
      32, 33, 34]),         # table with a pink check cloth (its hem, 48-50, is walkable like the counter's edge)
    ("decor", "../limezu/tilesets_768/Interiors_2_768x768_TILESETS_B_C_D_E.png", (768, 768),
     [114,         # small plant
      115, 116]),  # palm pot (its leaves, 99 and 100, hang over the cell behind it)
    ("cream", "../limezu/pink/cream.png", (480, 672), []),   # the room sheet in cream, for the walkway
]

first_gid = {}
gid = 1
for name, _, (w, h), _ in SETS:
    first_gid[name] = gid
    gid += (w // TILE) * (h // TILE)


def cell(tile_set, number):
    return first_gid[tile_set] + number


def grid():
    return [[0] * COLS for _ in range(ROWS)]


def put(layer, col, row, tile_set, number):
    layer[row][col] = cell(tile_set, number)


def block(layer, col, row, tile_set, rows_of_numbers):
    """Places a multi-cell piece: rows_of_numbers[r][c] goes to (col + c, row + r); 0 leaves a cell empty."""
    for r, numbers in enumerate(rows_of_numbers):
        for c, number in enumerate(numbers):
            if number:
                put(layer, col + c, row + r, tile_set, number)


# Floor: the 3 × 2 wood pattern (pink wood), under the whole room (the walls cover the top two rows). The first row
# in front of the back wall is a walkway from the door, in cream tiles, and nothing stands on it.
WALKWAY = 2
floor = grid()
for row in range(ROWS):
    for col in range(COLS):
        put(floor, col, row, "room", 40 + col % 3 + 10 * (row % 2))
for col in range(1, COLS - 1):
    put(floor, col, WALKWAY, "cream", 91)

# Walls (solid layer): the back wall is two cells high (pink, with a white top and a skirting board), the side walls
# one cell wide. The front of the room is cut away, so you see in; the map's edge stops you there.
walls = grid()
for col in range(1, COLS - 1):
    end = 24 if col == 1 else 26 if col == COLS - 2 else 25
    put(walls, col, 0, "room", end)
    put(walls, col, 1, "room", end + 10)
for row in range(ROWS):
    put(walls, 0, row, "room", 113)
    put(walls, COLS - 1, row, "room", 123)

# Chairs and furniture are both sorted layers (drawn row by row between the characters). The chairs come first, so a
# table drawn after them covers the front of a seat that is tucked under its cloth.
#
# Pieces are placed whole: every cell a piece's pixels reach is included. LimeZu's 768 sheets don't always line up
# with the 48 px grid; the cloth table, for one, starts 27 px into its first cell and is three cells wide.
chairs = grid()
furniture = grid()
# Everything stands south of the walkway. A tall piece's top (a fridge's, the palm's leaves) is drawn in the cell
# behind it, so it shows over the walkway's edge, but its solid cells are all further down.
block(furniture, 2, 2, "kitchen", [[6, 7], [22, 23], [38, 39]])        # two fridges
put(furniture, 5, 3, "kitchen", 136)                                   # cooktop
block(furniture, 2, 6, "kitchen", [[169, 170, 171], [185, 186, 187]])  # the counter where customers order
for col, row in [(8, 5), (13, 5), (8, 9), (13, 9)]:                    # four tables with a chair each side
    block(furniture, col, row, "kitchen", [[32, 33, 34], [48, 49, 50]])
    block(chairs, col, row, "tables", [[20], [36]])                    # faces right, at the cloth's left edge
    block(chairs, col + 2, row, "tables", [[52], [68]])                # faces left, at its right edge
block(furniture, 17, 2, "decor", [[99, 100], [115, 116]])              # palm in the corner
put(furniture, 1, 11, "decor", 114)
put(furniture, 18, 11, "decor", 114)

# The front door is in the back wall, between the two columns of tables. It is not a tile: the game draws it (an
# animation, game/assets/limezu/pink/door.png) with the bottom middle of the door at this point.
DOOR = {"name": "door", "point": True, "x": 12 * TILE, "y": WALKWAY * TILE, "type": "", "rotation": 0, "visible": True}
SOLID = {cell(name, n) for name, _, _, solid in SETS for n in solid}
assert not SOLID & set(furniture[WALKWAY] + chairs[WALKWAY]), "something solid is standing on the walkway"


def layer(name, cells, solid=False, sorted_=False):
    props = []
    if solid:
        props.append({"name": "solid", "type": "bool", "value": True})
    if sorted_:
        props.append({"name": "sorted", "type": "bool", "value": True})
    return {"type": "tilelayer", "name": name, "x": 0, "y": 0, "width": COLS, "height": ROWS,
            "opacity": 1, "visible": True, "properties": props, "data": [n for r in cells for n in r]}


def spawn(name, col, row):
    """A point at the middle of a cell's bottom edge: where a character's feet go."""
    return {"name": name, "point": True, "x": (col + 0.5) * TILE, "y": (row + 1) * TILE - 2,
            "type": "", "rotation": 0, "visible": True}


def tile_set(name, image, size, solid):
    w, h = size
    return {"name": name, "firstgid": first_gid[name], "image": image, "imagewidth": w, "imageheight": h,
            "tilewidth": TILE, "tileheight": TILE, "margin": 0, "spacing": 0, "columns": w // TILE,
            "tilecount": (w // TILE) * (h // TILE),
            "tiles": [{"id": n, "properties": [{"name": "solid", "type": "bool", "value": True}]} for n in solid]}


tmj = {
    "type": "map", "version": "1.10", "orientation": "orthogonal", "renderorder": "right-down", "infinite": False,
    "width": COLS, "height": ROWS, "tilewidth": TILE, "tileheight": TILE, "nextlayerid": 6, "nextobjectid": 4,
    "tilesets": [tile_set(*s) for s in SETS],
    "layers": [layer("floor", floor), layer("walls", walls, solid=True), layer("chairs", chairs, sorted_=True),
               layer("furniture", furniture, sorted_=True),
               {"type": "objectgroup", "name": "spawns", "x": 0, "y": 0, "opacity": 1, "visible": True,
                "draworder": "topdown", "objects": [dict(spawn("player", 3, 5), id=1), dict(spawn("customer", 3, 8), id=2), dict(DOOR, id=3)]}],
}
for i, entry in enumerate(tmj["layers"], 1):
    entry["id"] = i

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(tmj, indent=1) + "\n", encoding="utf-8")
print(f"wrote {OUT} ({COLS} × {ROWS} cells of {TILE} px)")
