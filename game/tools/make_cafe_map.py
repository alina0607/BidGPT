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

# name, image (relative to the map), size in pixels, solid cells
SETS = [
    ("room", "../limezu/48x48/Tileset_48x48_13.png", (480, 672), []),
    ("tables", "../limezu/tilesets_768/Interiors_16_768x768_TILESETS_B_C_D_E.png", (768, 768),
     [149, 150, 165, 166,   # beige table, 2 × 2
      38, 69]),             # chair seats (their backrests, 22 and 53, can be walked behind)
    ("kitchen", "../limezu/tilesets_768/Interiors_17_768x768_TILESETS_B_C_D_E.png", (768, 768),
     [22, 23, 38, 39,                  # fridges, below their tops (6, 7)
      136,                             # cooktop
      169, 170, 171]),                 # glass display counter (its bottom edge, 185-187, is a thin strip: walkable)
    ("decor", "../limezu/tilesets_768/Interiors_2_768x768_TILESETS_B_C_D_E.png", (768, 768),
     [114,         # small plant
      115, 116]),  # palm pot (its leaves, 99 and 100, hang over the wall)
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
    """Places a multi-cell piece: rows_of_numbers[r][c] goes to (col + c, row + r)."""
    for r, numbers in enumerate(rows_of_numbers):
        for c, number in enumerate(numbers):
            put(layer, col + c, row + r, tile_set, number)


# Floor: the 3 × 2 wood pattern, under the whole room (the walls cover the top two rows).
floor = grid()
for row in range(ROWS):
    for col in range(COLS):
        put(floor, col, row, "room", 40 + col % 3 + 10 * (row % 2))

# Walls (solid layer): the back wall is two cells high, the side walls one cell wide. The front of the room is cut
# away, so you see in; the map's edge stops you there.
walls = grid()
for col in range(1, COLS - 1):
    end = 64 if col == 1 else 66 if col == COLS - 2 else 65
    put(walls, col, 0, "room", end)
    put(walls, col, 1, "room", end + 10)
for row in range(ROWS):
    put(walls, 0, row, "room", 113)
    put(walls, COLS - 1, row, "room", 123)

# Furniture (sorted layer: drawn row by row between the characters).
furniture = grid()
block(furniture, 2, 1, "kitchen", [[6, 7], [22, 23], [38, 39]])        # two fridges against the back wall
block(furniture, 5, 1, "kitchen", [[120], [136]])                      # hood and cooktop
block(furniture, 2, 5, "kitchen", [[169, 170, 171], [185, 186, 187]])  # the counter where customers order
for col, row in [(9, 4), (14, 4), (9, 8), (14, 8)]:                    # four tables with a chair each side
    block(furniture, col, row, "tables", [[149, 150], [165, 166]])
    block(furniture, col - 1, row, "tables", [[22], [38]])
    block(furniture, col + 2, row, "tables", [[53], [69]])
block(furniture, 17, 1, "decor", [[99, 100], [115, 116]])              # palm in the corner
put(furniture, 1, 10, "decor", 114)
put(furniture, 18, 10, "decor", 114)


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
    "width": COLS, "height": ROWS, "tilewidth": TILE, "tileheight": TILE, "nextlayerid": 5, "nextobjectid": 3,
    "tilesets": [tile_set(*s) for s in SETS],
    "layers": [layer("floor", floor), layer("walls", walls, solid=True), layer("furniture", furniture, sorted_=True),
               {"type": "objectgroup", "name": "spawns", "x": 0, "y": 0, "opacity": 1, "visible": True,
                "draworder": "topdown", "objects": [dict(spawn("player", 3, 4), id=1), dict(spawn("customer", 3, 7), id=2)]}],
}
for i, entry in enumerate(tmj["layers"], 1):
    entry["id"] = i

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(tmj, indent=1) + "\n", encoding="utf-8")
print(f"wrote {OUT} ({COLS} × {ROWS} cells of {TILE} px)")
