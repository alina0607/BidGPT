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
    ("kitchen12", "../limezu/pink/kitchen12.png", (768, 1872),
     [41, 42, 43, 130, 132, 133, 134]),   # LimeZu's Kitchen theme, pink wooden fronts; the reception counter blocks
    ("food", "../limezu/pink/food.png", (768, 1872), []),             # the same sheet as drawn, for the food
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


# The kitchen is the top-left corner, laid out like LimeZu's sample kitchen: a line of counters, stove and fridge
# against the back wall, one row of floor for the cook, and a long white table in front of it. The table's right
# half is the pass: the cook puts dishes there, and the waiter takes them from the dining room side.
KITCHEN = range(1, 9)       # its columns
BACK, COOK, PASS = 1, 3, 4  # rows: counter tops (over the wall's skirting), the cook's floor, the long table's top

# Floor: the 3 × 2 wood pattern (pink wood), under the whole room (the walls cover the top two rows). Cream tiles for
# the kitchen floor and for the walkway from the door along the back wall, where nothing stands.
WALKWAY = 2
floor = grid()
for row in range(ROWS):
    for col in range(COLS):
        put(floor, col, row, "room", 40 + col % 3 + 10 * (row % 2))
for col in range(KITCHEN.stop, COLS - 1):
    put(floor, col, WALKWAY, "cream", 91)
for col in KITCHEN:
    for row in (BACK + 1, COOK):   # under the counters too: their fronts leave a strip of floor showing
        put(floor, col, row, "cream", 91)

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

# Counters (a solid, sorted layer): each is a top (a row of left, middle and right pieces) over a row of cabinet
# fronts. The kitchen sheet's numbers are the 32 px sheet's (16 a row), which make_pink_art.py scales to 48 px.
counters = grid()
put(counters, 1, BACK, "kitchen12", 184)                     # stove: four burners,
put(counters, 1, BACK + 1, "kitchen12", 200)                 # an oven below
block(counters, 2, BACK, "kitchen12", [[100, 136, 137, 102],  # steel counter with the sink in it
                                       [131, 132, 133, 134]])
block(counters, 7, BACK, "kitchen12", [[100, 102], [131, 134]])
block(counters, 1, PASS, "kitchen12", [[20, 21, 21, 21, 21, 21, 21, 22],   # the long white table
                                       [131, 132, 133, 132, 133, 132, 133, 134]])
# The fridge (column 6) is an animation the game draws; this invisible solid layer stands in for it.
blockers = grid()
put(blockers, 6, BACK + 1, "room", 1)

# Things standing on the counters (a sorted layer drawn over them).
tops = grid()
block(tops, 5, BACK - 1, "kitchen", [[199], [215]])          # rice cooker (clear of the pan's handle, col 2)
put(tops, 8, BACK, "kitchen", 166)                           # microwave
put(tops, 1, PASS, "food", 556)                              # oranges
block(tops, 2, PASS, "food", [[586, 587]])                   # cutting board: where the cook chops
put(tops, 4, PASS, "food", 588)                              # knife

# Chairs and furniture are both sorted layers (drawn row by row between the characters). The chairs come first, so a
# table drawn after them covers the front of a seat that is tucked under its cloth.
#
# Pieces are placed whole: every cell a piece's pixels reach is included. LimeZu's 768 sheets don't always line up
# with the 48 px grid; the cloth table, for one, starts 27 px into its first cell and is three cells wide.
chairs = grid()
furniture = grid()
TABLES = [(2, 8), (7, 8), (12, 8), (16, 8)]                             # top-left cells of tables 1-4
for col, row in TABLES:                                                # each with a chair either side
    block(furniture, col, row, "kitchen", [[32, 33, 34], [48, 49, 50]])
    block(chairs, col, row, "tables", [[20], [36]])                    # faces right, at the cloth's left edge
    block(chairs, col + 2, row, "tables", [[52], [68]])                # faces left, at its right edge
block(furniture, 1, 10, "decor", [[99, 100], [115, 116]])              # palm in the corner
put(furniture, 18, 11, "decor", 114)

# The reception counter, to the right of the door: everyone who comes in goes there first, and the receptionist (an
# animation the game draws, sitting behind it on the walkway) gives them a table. Its top is a row, its front the
# next; customers stand on the floor below its front, in a line going left towards the door.
RECEPTION = (15, 3)     # the receptionist's cell on the counter's top row
block(furniture, 14, 3, "kitchen12", [[41, 42, 42, 43], [130, 132, 133, 134]])
put(blockers, RECEPTION[0], WALKWAY, "room", 1)   # her chair, on the walkway behind the counter

SOLID = {cell(name, n) for name, _, _, solid in SETS for n in solid}
walkway = [furniture[WALKWAY][c] for c in range(KITCHEN.stop, COLS - 1)] + [chairs[WALKWAY][c] for c in range(COLS)]
assert not SOLID & set(walkway), "something solid is standing on the walkway"
assert not any(counters[COOK]) and not any(tops[COOK]), "something is standing on the cook's floor"


def spawn(name, col, row):
    """A point at the middle of a cell's bottom edge: where a character's feet go."""
    return {"name": name, "point": True, "x": (col + 0.5) * TILE, "y": (row + 1) * TILE - 2,
            "type": "", "rotation": 0, "visible": True}


def area(name, col, row, cols, rows):
    """A rectangle of whole cells (a Tiled rectangle object): a kitchen station or a table."""
    return {"name": name, "x": col * TILE, "y": row * TILE, "width": cols * TILE, "height": rows * TILE,
            "type": "", "rotation": 0, "visible": True}


def point(name, x, y):
    return {"name": name, "point": True, "x": x, "y": y, "type": "", "rotation": 0, "visible": True}


# Where things are, for the game: characters' start points, the door, the kitchen stations (the cells the cook faces
# to use them) and the tables (the cells of their cloths). The game draws the stations' animations over them.
OBJECTS = [
    spawn("player", 4, COOK), spawn("waiter", 10, 6),
    area("reception", *RECEPTION, 1, 1),
    # The front door: not a tile, the game draws it (door.png) with the middle of its bottom edge here.
    point("door", 12 * TILE, WALKWAY * TILE),
    area("stove", 1, BACK, 1, 2), area("sink", 3, BACK, 2, 2), area("fridge", 6, BACK - 1, 1, 3),
    area("board", 2, PASS, 2, 1), area("pass", 5, PASS, 4, 1),
] + [area("table", col, row, 3, 2) for col, row in TABLES]


def layer(name, cells, solid=False, sorted_=False, visible=True):
    props = []
    if solid:
        props.append({"name": "solid", "type": "bool", "value": True})
    if sorted_:
        props.append({"name": "sorted", "type": "bool", "value": True})
    return {"type": "tilelayer", "name": name, "x": 0, "y": 0, "width": COLS, "height": ROWS,
            "opacity": 1, "visible": visible, "properties": props, "data": [n for r in cells for n in r]}


def tile_set(name, image, size, solid):
    w, h = size
    return {"name": name, "firstgid": first_gid[name], "image": image, "imagewidth": w, "imageheight": h,
            "tilewidth": TILE, "tileheight": TILE, "margin": 0, "spacing": 0, "columns": w // TILE,
            "tilecount": (w // TILE) * (h // TILE),
            "tiles": [{"id": n, "properties": [{"name": "solid", "type": "bool", "value": True}]} for n in solid]}


LAYERS = [layer("floor", floor), layer("walls", walls, solid=True),
          layer("blockers", blockers, solid=True, visible=False),
          layer("counters", counters, solid=True, sorted_=True), layer("tops", tops, sorted_=True),
          layer("chairs", chairs, sorted_=True), layer("furniture", furniture, sorted_=True),
          {"type": "objectgroup", "name": "places", "x": 0, "y": 0, "opacity": 1, "visible": True,
           "draworder": "topdown", "objects": [dict(o, id=i) for i, o in enumerate(OBJECTS, 1)]}]
tmj = {
    "type": "map", "version": "1.10", "orientation": "orthogonal", "renderorder": "right-down", "infinite": False,
    "width": COLS, "height": ROWS, "tilewidth": TILE, "tileheight": TILE,
    "nextlayerid": len(LAYERS) + 1, "nextobjectid": len(OBJECTS) + 1,
    "tilesets": [tile_set(*s) for s in SETS], "layers": LAYERS,
}
for i, entry in enumerate(tmj["layers"], 1):
    entry["id"] = i

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(tmj, indent=1) + "\n", encoding="utf-8")
print(f"wrote {OUT} ({COLS} × {ROWS} cells of {TILE} px)")
