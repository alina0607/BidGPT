#pragma once

// Grid maps for the top-down cat cafe, read from Tiled (https://www.mapeditor.org) maps saved as JSON.
// Tile numbers follow Tiled: 0 is an empty cell, and tile set T covers numbers T.firstGid ..
// T.firstGid + T.tileCount - 1, so number N of T is the cell N - firstGid of T's image, row by row.
// Collision is binary: a cell is solid or it isn't, and a box moves one axis at a time.

#include "sa/Backend.h"
#include "sa/Math.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tiles
{

struct TileSet
{
    std::string name;
    std::string image;              // the image file, as the map wrote it (relative to the map's folder)
    unsigned firstGid = 1;
    int tileCount = 0;
    int columns = 1;
    int tileWidth = 0;
    int tileHeight = 0;
    sa::Vec2 imageSize;             // pixels, as the map wrote it (Tiled stores it, so no image is needed to cut cells)
    std::vector<bool> solid;        // per local tile id: the tile has the bool property "solid" set
    sa::TextureId texture = 0;      // 0 until LoadTextures, and if the image can't be read

    // Texture coordinates of local tile `id`.
    sa::UVRect Cell(int id) const;
};

struct TileLayer
{
    std::string name;
    std::vector<std::uint32_t> gids;    // cols × rows tile numbers, row by row from the top-left
    bool visible = true;
    bool solid = false;     // layer property "solid": every non-empty cell blocks (walls)
    bool sorted = false;    // layer property "sorted": drawn row by row between the characters (furniture)
};

// A named object from an object layer, in map pixels: a point (Tiled: Insert Point), e.g. where the player starts,
// or a rectangle (Insert Rectangle), e.g. a kitchen station. A point's size is 0.
struct Spawn
{
    std::string name;
    sa::Vec2 pos;       // a point, or a rectangle's top-left
    sa::Vec2 size;
};

// A cell of the grid.
struct Cell
{
    int col = 0;
    int row = 0;
    bool operator==(const Cell&) const = default;
};

// A rectangle in map pixels: x right, y down, from the map's top-left corner.
struct Box
{
    sa::Vec2 pos;   // top-left
    sa::Vec2 size;
};

class TileMap
{
public:
    // Reads a .tmj file. False on failure, with the reason in Error().
    bool Load(const std::string& path);
    // The same from the file's text; `dir` is the folder image paths are relative to.
    bool Parse(std::string_view json, const std::string& dir);
    const std::string& Error() const { return error_; }

    // Loads every tile set's image. False if any can't be read (the map still draws the rest).
    bool LoadTextures(sa::Backend& backend);

    int Cols() const { return cols_; }
    int Rows() const { return rows_; }
    int TileWidth() const { return tileWidth_; }
    int TileHeight() const { return tileHeight_; }
    sa::Vec2 PixelSize() const;
    const std::vector<TileLayer>& Layers() const { return layers_; }
    const std::vector<TileSet>& TileSets() const { return tileSets_; }
    const std::vector<Spawn>& Spawns() const { return spawns_; }
    // The first spawn called `name`, or `fallback` if there is none.
    sa::Vec2 SpawnPoint(std::string_view name, sa::Vec2 fallback) const;

    // The tile set that tile number `gid` belongs to and its local id there; nullptr for 0 or an unknown number.
    const TileSet* Find(std::uint32_t gid, int* localId) const;

    // Is the cell solid? Cells outside the map are, so nothing walks off it.
    bool IsSolid(int col, int row) const;
    // Does the box overlap a solid cell? Touching a cell's edge is not overlapping.
    bool Hits(const Box& box) const;
    // Moves the box by `delta`, x first and then y, stopping it flush against the first solid cell on each axis.
    // Sliding along a wall keeps the other axis's movement. The box must not start inside a solid cell.
    sa::Vec2 Move(const Box& box, sa::Vec2 delta) const;

    // The cell a map pixel is in (outside the map gives cells outside it).
    Cell CellAt(sa::Vec2 pixel) const;
    // A shortest walk from `from` to `to` through cells that aren't solid, moving up, down, left or right: the cells
    // after `from`, ending with `to` (empty if they are the same cell). False if `to` is solid or can't be reached.
    bool FindPath(Cell from, Cell to, std::vector<Cell>& path) const;

    // Draws rows [firstRow, lastRow) of a layer with the map's top-left corner at `origin` (window pixels).
    void DrawRows(sa::Backend& backend, const TileLayer& layer, sa::Vec2 origin, int firstRow, int lastRow) const;
    void Draw(sa::Backend& backend, const TileLayer& layer, sa::Vec2 origin) const
    {
        DrawRows(backend, layer, origin, 0, rows_);
    }

private:
    float MoveAxis(const Box& box, float delta, bool horizontal) const;

    int cols_ = 0;
    int rows_ = 0;
    int tileWidth_ = 0;
    int tileHeight_ = 0;
    std::vector<TileSet> tileSets_;
    std::vector<TileLayer> layers_;
    std::vector<Spawn> spawns_;
    std::vector<bool> solid_;   // cols × rows, from the solid layers and the tiles marked solid
    std::string dir_;
    std::string error_;
};

} // namespace tiles
