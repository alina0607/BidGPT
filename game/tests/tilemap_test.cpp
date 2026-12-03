// Tiled maps: reading tile numbers and tile sets, solid cells, and moving a box against them.
// Also loads the cafe map from the assets, which needs only its JSON (the LimeZu images are not in the repo).

#include "TileMap.h"

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <vector>

namespace
{

int failures = 0;

void Check(bool ok, const char* what)
{
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    failures += ok ? 0 : 1;
}

bool Near(sa::Vec2 a, float x, float y) { return std::fabs(a.x - x) < 1e-4f && std::fabs(a.y - y) < 1e-4f; }

// 6 × 4 cells of 16 px. Walls all round ("solid" layer), and on the furniture layer a solid tile at (3, 1)
// (tile 1 of the second set, marked solid) and a plain one at (2, 2), stored horizontally flipped.
//   row 0  # # # # # #
//   row 1  # . . F . #
//   row 2  # . p . . #
//   row 3  # # # # # #
const char* kMap = R"({
  "orientation": "orthogonal", "infinite": false, "width": 6, "height": 4, "tilewidth": 16, "tileheight": 16,
  "tilesets": [
    {"name": "walls", "firstgid": 1, "image": "walls.png", "imagewidth": 160, "imageheight": 32,
     "tilewidth": 16, "tileheight": 16, "tilecount": 10, "columns": 10},
    {"name": "things", "firstgid": 11, "image": "things.png", "imagewidth": 64, "imageheight": 64,
     "tilewidth": 16, "tileheight": 16, "tilecount": 16, "columns": 4,
     "tiles": [{"id": 1, "properties": [{"name": "solid", "type": "bool", "value": true}]},
               {"id": 2, "properties": [{"name": "solid", "type": "bool", "value": false}]}]}
  ],
  "layers": [
    {"type": "tilelayer", "name": "walls", "width": 6, "height": 4,
     "properties": [{"name": "solid", "type": "bool", "value": true}],
     "data": [1,1,1,1,1,1, 1,0,0,0,0,1, 1,0,0,0,0,1, 1,1,1,1,1,1]},
    {"type": "objectgroup", "name": "spawns",
     "objects": [{"name": "player", "point": true, "x": 40, "y": 44}]},
    {"type": "tilelayer", "name": "furniture", "width": 6, "height": 4,
     "properties": [{"name": "sorted", "type": "bool", "value": true}],
     "data": [0,0,0,0,0,0, 0,0,0,12,0,0, 0,0,2147483661,0,0,0, 0,0,0,0,0,0]}
  ]
})";

std::string Replace(std::string text, const std::string& from, const std::string& to)
{
    text.replace(text.find(from), from.size(), to);
    return text;
}

} // namespace

int main(int argc, char** argv)
{
    tiles::TileMap map;
    Check(map.Parse(kMap, "dir"), "a Tiled map with two embedded tile sets parses");
    Check(map.Cols() == 6 && map.Rows() == 4 && map.TileWidth() == 16, "size and tile size");
    Check(map.Layers().size() == 2, "both tile layers are kept (the object layer is not a tile layer)");
    Check(map.Spawns().size() == 1 && Near(map.SpawnPoint("player", {}), 40, 44), "a spawn point from the object layer");
    Check(Near(map.SpawnPoint("cat", {1, 2}), 1, 2), "a missing spawn gives the fallback");
    Check(map.Layers()[0].solid && !map.Layers()[0].sorted && map.Layers()[1].sorted, "layer properties");

    int id = -1;
    Check(map.Find(0, &id) == nullptr, "0 is an empty cell");
    Check(map.Find(1, &id) == &map.TileSets()[0] && id == 0, "1 is the first cell of the first set");
    Check(map.Find(12, &id) == &map.TileSets()[1] && id == 1, "12 is cell 1 of the set starting at 11");
    Check(map.Find(27, &id) == nullptr, "a number past the last set's tiles is unknown");
    Check(map.Layers()[1].gids[14] == 13, "the flip flag is stripped from the tile number");

    // Column 1, row 1 of a 4 × 4 sheet of 64 × 64 px: from 0.25 to 0.5, half a pixel (1/128) in from each edge.
    const sa::UVRect cell = map.TileSets()[1].Cell(5);
    Check(std::fabs(cell.offset.x - (0.25f + 1 / 128.0f)) < 1e-6f && std::fabs(cell.offset.y - (0.25f + 1 / 128.0f)) < 1e-6f &&
              std::fabs(cell.size.x - (0.25f - 1 / 64.0f)) < 1e-6f, "a tile's texture coordinates, half a pixel in");

    Check(map.IsSolid(0, 0) && map.IsSolid(5, 3) && !map.IsSolid(1, 1), "wall cells are solid, floor isn't");
    Check(map.IsSolid(3, 1), "a tile marked solid in its tile set blocks");
    Check(!map.IsSolid(2, 2), "a tile not marked solid on a non-solid layer doesn't");
    Check(map.IsSolid(-1, 1) && map.IsSolid(6, 1) && map.IsSolid(1, 4), "outside the map is solid");

    Check(!map.Hits({{16, 16}, {16, 16}}), "a box filling a floor cell only touches the walls");
    Check(map.Hits({{15.5f, 16}, {16, 16}}), "half a pixel into the wall hits it");

    const sa::Vec2 feet{8, 8};
    Check(Near(map.Move({{17, 17}, feet}, {20, 0}), 37, 17), "free floor: moves the whole way");
    Check(Near(map.Move({{37, 17}, feet}, {20, 0}), 40, 17), "stops flush against the solid table at (3, 1)");
    Check(Near(map.Move({{17, 33}, feet}, {200, 0}), 72, 33), "a fast move doesn't jump through walls");
    Check(Near(map.Move({{17, 33}, feet}, {-5, 10}), 16, 40), "diagonal into a corner: flush on both axes");
    Check(Near(map.Move({{20, 40}, feet}, {5, 5}), 25, 40), "pushing into the floor's edge still slides along it");
    Check(Near(map.Move({{40, 17}, feet}, {-3, 0}), 37, 17), "a box flush against a wall can move away");
    Check(Near(map.Move({{17, 17}, feet}, {0, -40}), 17, 16), "up into the top wall");

    std::vector<tiles::Cell> path;
    bool steps = map.FindPath({1, 1}, {4, 1}, path) && path.size() == 5 && path.back() == tiles::Cell{4, 1};
    tiles::Cell at{1, 1};
    for (const tiles::Cell c : path)   // one cell up, down, left or right at a time, never into a solid one
    {
        steps = steps && std::abs(c.col - at.col) + std::abs(c.row - at.row) == 1 && !map.IsSolid(c.col, c.row);
        at = c;
    }
    Check(steps, "a path around the solid table at (3, 1): 5 steps, each to a free neighbour");
    Check(!map.FindPath({1, 1}, {3, 1}, path) && !map.FindPath({1, 1}, {0, 0}, path), "no path into a solid cell");
    Check(map.FindPath({2, 2}, {2, 2}, path) && path.empty(), "already there: an empty path");
    Check(!map.FindPath({-5, 1}, {1, 1}, path), "no path from outside the map");
    Check(map.CellAt({17.0f, 31.9f}) == tiles::Cell{1, 1} && map.CellAt({-1.0f, 0.0f}) == tiles::Cell{-1, 0},
          "the cell a pixel is in");

    tiles::TileMap rects;
    Check(rects.Parse(Replace(kMap, R"("point": true, "x": 40, "y": 44)", R"("x": 16, "y": 16, "width": 32, "height": 16)"),
                      ".") && Near(rects.Spawns()[0].size, 32, 16),
          "a rectangle object keeps its size");

    tiles::TileMap bad;
    Check(!bad.Parse(Replace(kMap, R"("name": "walls", "firstgid": 1,)", R"("source": "walls.tsj", "firstgid": 1,)"), "."),
          "a tile set in its own file is refused");
    Check(bad.Error().find("Embed") != std::string::npos, "and the error says to embed it");
    Check(!bad.Parse(Replace(kMap, R"("type": "tilelayer", "name": "walls",)",
                             R"("type": "tilelayer", "name": "walls", "encoding": "base64",)"), "."),
          "a compressed layer is refused");
    Check(!bad.Parse(Replace(kMap, "1,1,1,1,1,1, 1,0", "1,1,1,1,1, 1,0"), "."), "a layer with a missing cell is refused");
    Check(!bad.Parse("not json", ".") && !bad.Load("/nonexistent/map.tmj"), "not JSON, no file: errors, no crash");

    if (argc > 1)
    {
        tiles::TileMap cafe;
        const bool loaded = cafe.Load(std::string(argv[1]) + "/cafe/cafe.tmj");
        Check(loaded, "the cafe map loads");
        if (!loaded)
            std::printf("  %s\n", cafe.Error().c_str());
        // The kitchen is the top-left corner (columns 1-8); from there the row in front of the back wall is a
        // walkway, clear up to the receptionist's chair behind the reception counter.
        tiles::Cell desk{-1, -1};
        for (const tiles::Spawn& place : cafe.Spawns())
            if (place.name == "reception")
                desk = cafe.CellAt(place.pos);
        Check(desk.col > 9, "the cafe has a reception counter");
        bool walkway = loaded;
        for (int col = 9; col < desk.col; ++col)
            walkway = walkway && !cafe.IsSolid(col, 2);
        Check(walkway && cafe.IsSolid(desk.col, 2), "the cafe's walkway is clear up to the receptionist's chair");
        // The waiter can get from the waiter's spot to the dining room side of every place on the pass, and to the
        // cell in front of every table (the row below its cloth); the cook to the floor below every station.
        bool reach = loaded;
        const tiles::Cell waiter = cafe.CellAt(cafe.SpawnPoint("waiter", {}));
        const tiles::Cell cook = cafe.CellAt(cafe.SpawnPoint("player", {}));
        for (const tiles::Spawn& place : cafe.Spawns())
        {
            const tiles::Cell first = cafe.CellAt(place.pos);
            const int cols = static_cast<int>(place.size.x) / cafe.TileWidth();
            const int rows = static_cast<int>(place.size.y) / cafe.TileHeight();
            for (int c = first.col; c < first.col + cols; ++c)
            {
                if (place.name == "pass")   // a place on the long table: its front is below, the waiter below that
                    reach = reach && cafe.FindPath(waiter, {c, first.row + 2}, path) && cafe.FindPath(cook, {c, first.row - 1}, path);
                else if (place.name == "board")
                    reach = reach && cafe.FindPath(cook, {c, first.row - 1}, path);
                else if (place.name == "stove" || place.name == "sink" || place.name == "fridge")
                    reach = reach && cafe.FindPath(cook, {c, first.row + rows}, path);
            }
            if (place.name == "table")
                reach = reach && cafe.FindPath(waiter, {first.col + 1, first.row + rows}, path);
        }
        Check(reach, "the cafe's waiter reaches the pass and every table, the cook every station");
        // Customers: from the door to the floor below the reception counter's front (and the line to its left), from
        // there to behind every table (the row above its cloth), and back to the door.
        const tiles::Cell door = cafe.CellAt(cafe.SpawnPoint("door", {}) + sa::Vec2{12.0f, 6.0f});
        const tiles::Cell talk{desk.col, desk.row + 2};
        bool visit = loaded && desk.col > 0;
        for (int k = 0; k < 4; ++k)
            visit = visit && cafe.FindPath(door, {talk.col - k, talk.row}, path);
        for (const tiles::Spawn& place : cafe.Spawns())
            if (place.name == "table")
            {
                const tiles::Cell behind{cafe.CellAt(place.pos).col + 1, cafe.CellAt(place.pos).row - 1};
                visit = visit && cafe.FindPath(talk, behind, path) && cafe.FindPath(behind, door, path);
            }
        Check(visit, "a customer walks from the door to the reception counter, to every table and out again");
        Check(cafe.SpawnPoint("door", {-1.0f, -1.0f}).y == 2.0f * static_cast<float>(cafe.TileHeight()),
              "the cafe's door stands at the foot of the back wall");
    }

    std::printf(failures ? "%d failure(s)\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
