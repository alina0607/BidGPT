#include "TileMap.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <deque>
#include <fstream>
#include <sstream>

namespace tiles
{
namespace
{

using nlohmann::json;

// Tiled keeps flip / rotation flags in the top bits of a tile number. Flipped tiles are drawn unflipped.
constexpr std::uint32_t kGidMask = 0x0FFFFFFFu;

// A bool from Tiled's custom properties: [{"name": "solid", "type": "bool", "value": true}, ...].
bool BoolProperty(const json& owner, std::string_view name)
{
    if (!owner.contains("properties") || !owner["properties"].is_array())
        return false;
    for (const json& p : owner["properties"])
        if (p.value("name", "") == name && p.contains("value") && p["value"].is_boolean())
            return p["value"].get<bool>();
    return false;
}

int FloorDiv(float value, int size) { return static_cast<int>(std::floor(value / static_cast<float>(size))); }
// The last cell a span ending at `end` reaches into (a span ending exactly on a cell edge doesn't reach the next cell).
int LastCell(float end, int size) { return static_cast<int>(std::ceil(end / static_cast<float>(size))) - 1; }

} // namespace

sa::UVRect TileSet::Cell(int id) const
{
    const int col = id % columns;
    const int row = id / columns;
    const float w = imageSize.x > 0.0f ? static_cast<float>(tileWidth) / imageSize.x : 1.0f;
    const float h = imageSize.y > 0.0f ? static_cast<float>(tileHeight) / imageSize.y : 1.0f;
    // Half a pixel in from each edge: when the window scales the picture by a fraction, the edge of a cell would
    // otherwise sample its neighbour on the sheet (a dark outline showing as a thin line across the floor).
    const float insetX = imageSize.x > 0.0f ? 0.5f / imageSize.x : 0.0f;
    const float insetY = imageSize.y > 0.0f ? 0.5f / imageSize.y : 0.0f;
    return {{static_cast<float>(col) * w + insetX, static_cast<float>(row) * h + insetY}, {w - 2 * insetX, h - 2 * insetY}};
}

bool TileMap::Load(const std::string& path)
{
    std::ifstream file(path);
    if (!file)
    {
        error_ = "can't open " + path;
        return false;
    }
    std::stringstream text;
    text << file.rdbuf();
    const size_t slash = path.find_last_of("/\\");
    return Parse(text.str(), slash == std::string::npos ? "." : path.substr(0, slash));
}

bool TileMap::Parse(std::string_view text, const std::string& dir)
{
    *this = TileMap{};
    dir_ = dir;
    const json map = json::parse(text, nullptr, false);
    if (map.is_discarded() || !map.is_object())
    {
        error_ = "not JSON";
        return false;
    }
    if (map.value("orientation", "orthogonal") != "orthogonal" || map.value("infinite", false))
    {
        error_ = "only fixed-size orthogonal maps are supported";
        return false;
    }
    cols_ = map.value("width", 0);
    rows_ = map.value("height", 0);
    tileWidth_ = map.value("tilewidth", 0);
    tileHeight_ = map.value("tileheight", 0);
    if (cols_ <= 0 || rows_ <= 0 || tileWidth_ <= 0 || tileHeight_ <= 0)
    {
        error_ = "the map needs width, height, tilewidth and tileheight";
        return false;
    }

    for (const json& t : map.value("tilesets", json::array()))
    {
        if (t.contains("source"))
        {
            error_ = "tile set " + t.value("source", "") + " is a separate file: embed it (Tiled: Map > Embed Tilesets)";
            return false;
        }
        TileSet set;
        set.name = t.value("name", "");
        set.image = t.value("image", "");
        set.firstGid = t.value("firstgid", 1u);
        set.tileCount = t.value("tilecount", 0);
        set.columns = std::max(1, t.value("columns", 1));
        set.tileWidth = t.value("tilewidth", tileWidth_);
        set.tileHeight = t.value("tileheight", tileHeight_);
        set.imageSize = {t.value("imagewidth", 0.0f), t.value("imageheight", 0.0f)};
        if (set.image.empty() || set.tileCount <= 0)
        {
            error_ = "tile set '" + set.name + "' needs one image (a collection of images is not supported)";
            return false;
        }
        set.solid.assign(static_cast<size_t>(set.tileCount), false);
        for (const json& tile : t.value("tiles", json::array()))
        {
            const int id = tile.value("id", -1);
            if (id >= 0 && id < set.tileCount)
                set.solid[static_cast<size_t>(id)] = BoolProperty(tile, "solid");
        }
        tileSets_.push_back(std::move(set));
    }
    // Find() looks a number up by the last tile set starting at or before it.
    std::sort(tileSets_.begin(), tileSets_.end(), [](const TileSet& a, const TileSet& b) { return a.firstGid < b.firstGid; });

    for (const json& l : map.value("layers", json::array()))
    {
        if (l.value("type", "") == "objectgroup")
        {
            for (const json& o : l.value("objects", json::array()))
                spawns_.push_back({o.value("name", ""), {o.value("x", 0.0f), o.value("y", 0.0f)},
                                   {o.value("width", 0.0f), o.value("height", 0.0f)}});
            continue;
        }
        if (l.value("type", "") != "tilelayer")
            continue;   // image and group layers are not used yet
        TileLayer layer;
        layer.name = l.value("name", "");
        if (l.value("encoding", "csv") != "csv")
        {
            error_ = "layer '" + layer.name + "' is compressed: save tile layers as CSV (Map Properties > Tile Layer Format)";
            return false;
        }
        layer.visible = l.value("visible", true);
        layer.solid = BoolProperty(l, "solid");
        layer.sorted = BoolProperty(l, "sorted");
        for (const json& gid : l.value("data", json::array()))
        {
            if (!gid.is_number_unsigned())
            {
                error_ = "layer '" + layer.name + "' has a cell that is not a tile number";
                return false;
            }
            layer.gids.push_back(static_cast<std::uint32_t>(gid.get<std::uint64_t>()) & kGidMask);
        }
        if (layer.gids.size() != static_cast<size_t>(cols_) * static_cast<size_t>(rows_))
        {
            error_ = "layer '" + layer.name + "' doesn't have width × height cells";
            return false;
        }
        layers_.push_back(std::move(layer));
    }

    solid_.assign(static_cast<size_t>(cols_) * static_cast<size_t>(rows_), false);
    for (const TileLayer& layer : layers_)
        for (size_t i = 0; i < layer.gids.size(); ++i)
        {
            int id = 0;
            const TileSet* set = Find(layer.gids[i], &id);
            if (layer.gids[i] != 0 && (layer.solid || (set && set->solid[static_cast<size_t>(id)])))
                solid_[i] = true;
        }
    return true;
}

sa::Vec2 TileMap::SpawnPoint(std::string_view name, sa::Vec2 fallback) const
{
    for (const Spawn& spawn : spawns_)
        if (spawn.name == name)
            return spawn.pos;
    return fallback;
}

bool TileMap::LoadTextures(sa::Backend& backend)
{
    bool all = true;
    for (TileSet& set : tileSets_)
    {
        set.texture = backend.LoadTexture(dir_ + "/" + set.image, sa::TextureFilter::Pixel);
        all = all && set.texture != 0;
    }
    return all;
}

sa::Vec2 TileMap::PixelSize() const
{
    return {static_cast<float>(cols_ * tileWidth_), static_cast<float>(rows_ * tileHeight_)};
}

const TileSet* TileMap::Find(std::uint32_t gid, int* localId) const
{
    if (gid == 0)
        return nullptr;
    for (auto it = tileSets_.rbegin(); it != tileSets_.rend(); ++it)
        if (gid >= it->firstGid)
        {
            const int id = static_cast<int>(gid - it->firstGid);
            if (id >= it->tileCount)
                return nullptr;
            if (localId)
                *localId = id;
            return &*it;
        }
    return nullptr;
}

bool TileMap::IsSolid(int col, int row) const
{
    if (col < 0 || row < 0 || col >= cols_ || row >= rows_)
        return true;
    return solid_[static_cast<size_t>(row) * static_cast<size_t>(cols_) + static_cast<size_t>(col)];
}

bool TileMap::Hits(const Box& box) const
{
    for (int row = FloorDiv(box.pos.y, tileHeight_); row <= LastCell(box.pos.y + box.size.y, tileHeight_); ++row)
        for (int col = FloorDiv(box.pos.x, tileWidth_); col <= LastCell(box.pos.x + box.size.x, tileWidth_); ++col)
            if (IsSolid(col, row))
                return true;
    return false;
}

float TileMap::MoveAxis(const Box& box, float delta, bool horizontal) const
{
    const int tile = horizontal ? tileWidth_ : tileHeight_;
    const int across = horizontal ? tileHeight_ : tileWidth_;
    const float size = horizontal ? box.size.x : box.size.y;
    const float start = horizontal ? box.pos.y : box.pos.x;      // the box's span on the other axis
    const float end = start + (horizontal ? box.size.y : box.size.x);
    float pos = horizontal ? box.pos.x : box.pos.y;

    // Steps of at most half a tile, so the leading edge can't jump over a whole cell.
    const float maxStep = static_cast<float>(tile) * 0.5f;
    const int steps = std::max(1, static_cast<int>(std::ceil(std::fabs(delta) / maxStep)));
    const float step = delta / static_cast<float>(steps);
    for (int s = 0; s < steps; ++s)
    {
        const float next = pos + step;
        // The one row (or column) of cells the leading edge moved into.
        const int lead = step > 0.0f ? LastCell(next + size, tile) : FloorDiv(next, tile);
        bool blocked = false;
        for (int c = FloorDiv(start, across); c <= LastCell(end, across) && !blocked; ++c)
            blocked = horizontal ? IsSolid(lead, c) : IsSolid(c, lead);
        if (!blocked)
        {
            pos = next;
            continue;
        }
        // Flush against the cell: its near edge, minus the box when moving towards +x / +y.
        pos = step > 0.0f ? static_cast<float>(lead * tile) - size : static_cast<float>((lead + 1) * tile);
        break;
    }
    return pos;
}

sa::Vec2 TileMap::Move(const Box& box, sa::Vec2 delta) const
{
    Box moved = box;
    if (delta.x != 0.0f)
        moved.pos.x = MoveAxis(moved, delta.x, true);
    if (delta.y != 0.0f)
        moved.pos.y = MoveAxis(moved, delta.y, false);
    return moved.pos;
}

Cell TileMap::CellAt(sa::Vec2 pixel) const
{
    return {FloorDiv(pixel.x, tileWidth_), FloorDiv(pixel.y, tileHeight_)};
}

bool TileMap::FindPath(Cell from, Cell to, std::vector<Cell>& path) const
{
    path.clear();
    if (IsSolid(to.col, to.row) || from.col < 0 || from.row < 0 || from.col >= cols_ || from.row >= rows_)
        return false;
    if (from == to)
        return true;
    // Breadth first from `to`, so following the links from `from` walks forwards. `from` itself may be solid (a
    // character standing half on a counter's edge still gets home).
    const auto index = [&](Cell c) { return static_cast<size_t>(c.row) * static_cast<size_t>(cols_) + static_cast<size_t>(c.col); };
    std::vector<int> next(static_cast<size_t>(cols_) * static_cast<size_t>(rows_), -1);   // the step towards `to`
    std::deque<Cell> open{to};
    next[index(to)] = static_cast<int>(index(to));
    constexpr Cell kSteps[] = {{0, -1}, {1, 0}, {0, 1}, {-1, 0}};
    while (!open.empty() && next[index(from)] < 0)
    {
        const Cell c = open.front();
        open.pop_front();
        for (const Cell step : kSteps)
        {
            const Cell n{c.col + step.col, c.row + step.row};
            if (n.col < 0 || n.row < 0 || n.col >= cols_ || n.row >= rows_ || next[index(n)] >= 0)
                continue;
            if (n == from || !IsSolid(n.col, n.row))
            {
                next[index(n)] = static_cast<int>(index(c));
                open.push_back(n);
            }
        }
    }
    if (next[index(from)] < 0)
        return false;
    for (Cell c = from; !(c == to);)
    {
        const int i = next[index(c)];
        c = {i % cols_, i / cols_};
        path.push_back(c);
    }
    return true;
}

void TileMap::DrawRows(sa::Backend& backend, const TileLayer& layer, sa::Vec2 origin, int firstRow, int lastRow) const
{
    if (!layer.visible)
        return;
    for (int row = std::max(0, firstRow); row < std::min(rows_, lastRow); ++row)
        for (int col = 0; col < cols_; ++col)
        {
            int id = 0;
            const TileSet* set = Find(layer.gids[static_cast<size_t>(row * cols_ + col)], &id);
            if (!set || !set->texture)
                continue;
            // Tiled anchors a tile at its cell's bottom-left corner, so taller tiles reach up into the row above.
            const sa::Vec2 topLeft{origin.x + static_cast<float>(col * tileWidth_),
                                   origin.y + static_cast<float>((row + 1) * tileHeight_ - set->tileHeight)};
            const sa::Vec2 size{static_cast<float>(set->tileWidth), static_cast<float>(set->tileHeight)};
            backend.DrawSprite(set->texture, set->Cell(id), topLeft, size);
        }
}

} // namespace tiles
