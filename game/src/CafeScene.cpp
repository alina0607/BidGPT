// The cat cafe, seen from above: a room made of tiles (game/assets/cafe/cafe.tmj, a Tiled map) that the chef
// walks around in. A prototype: walls and furniture block, characters are drawn in front of or behind the
// furniture by where their feet are, and the front door opens when someone walks up to it.
//
// The art is LimeZu's Modern Interiors (48 px), which is licensed and not in this repo: copy it from the private
// bidgpt-art repo into game/assets/limezu/, then run game/tools/make_pink_art.py for the cafe's pink copies.
// Without it the room is drawn as grey blocks and still plays.

#include "Characters.h"
#include "Scenes.h"
#include "TileMap.h"

#include "sa/Sprite.h"
#include "sa/Text.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace
{

constexpr float kWalkSpeed = 190.0f;    // px / s
constexpr float kWalkFps = 10.0f;
// The part of a character that collides: a flat box at the feet, so heads can pass in front of furniture.
constexpr sa::Vec2 kFeet{28.0f, 14.0f};

// LimeZu's character sheets: 24 × 3 cells of 48 × 96. Row 0 starts with one still frame per direction, row 2 is
// the walk, 6 frames per direction. Both go right, up, left, down.
enum Facing
{
    kRight,
    kUp,
    kLeft,
    kDown,
};
constexpr sa::Vec2 kCharacterSize{48.0f, 96.0f};
constexpr int kSheetCols = 24;
constexpr int kWalkFrames = 6;

struct Walker
{
    sa::SpriteSheet sheet;
    sa::Vec2 feet;      // middle of the feet, map pixels
    Facing facing = kDown;
    bool walking = false;
    float time = 0.0f;
    sa::Color stand{0.45f, 0.35f, 0.3f, 1.0f};   // drawn as a block when there is no art

    tiles::Box Box() const { return {{feet.x - kFeet.x / 2, feet.y - kFeet.y}, kFeet}; }

    int Frame() const
    {
        if (!walking)
            return facing;
        return 2 * kSheetCols + facing * kWalkFrames + static_cast<int>(time * kWalkFps) % kWalkFrames;
    }

    void Draw(sa::Backend& b, sa::Vec2 origin) const
    {
        const sa::Vec2 topLeft{std::round(origin.x + feet.x - kCharacterSize.x / 2),
                               std::round(origin.y + feet.y - kCharacterSize.y + 4)};   // the art's feet sit 4 px up
        if (sheet.texture)
            sheet.Draw(b, Frame(), topLeft, kCharacterSize);
        else
            b.DrawRect({topLeft.x + 12, topLeft.y + 40}, {24, 56}, stand);
    }
};

// The front door: LimeZu's animated door, made into a strip of 5 frames of 48 × 144 by make_pink_art.py (closed,
// three swinging, open). The closed door fills rows 57-140 of a frame; the frames between swing out past its top.
constexpr int kDoorFrames = 5;
constexpr sa::Vec2 kDoorFrame{48.0f, 144.0f};
constexpr float kDoorBottom = 141.0f;     // the door's bottom edge, in frame pixels
constexpr float kDoorHeight = 84.0f;      // the closed door, and the doorway behind it
constexpr float kDoorStep = 0.1f;         // seconds per frame, as in the GIF
// Feet this close open it: within 40 px to either side of its middle and 64 px in front of the wall.
constexpr sa::Vec2 kDoorReach{40.0f, 64.0f};

struct Door
{
    bool present = false;   // the map has a "door" point
    sa::Vec2 pos;           // the middle of the door's bottom edge, map pixels
    sa::SpriteSheet sheet;
    int frame = 0;          // 0 closed … kDoorFrames - 1 open
    float timer = 0.0f;

    bool Near(sa::Vec2 feet) const
    {
        return std::fabs(feet.x - pos.x) < kDoorReach.x && feet.y >= pos.y && feet.y - pos.y < kDoorReach.y;
    }

    // One frame every kDoorStep towards open (someone near) or closed, so walking away halfway reverses it.
    void Update(bool open, float dt)
    {
        const int target = open ? kDoorFrames - 1 : 0;
        if (frame == target)
        {
            timer = 0.0f;
            return;
        }
        for (timer += dt; timer >= kDoorStep && frame != target; timer -= kDoorStep)
            frame += target > frame ? 1 : -1;
    }

    void Draw(sa::Backend& b, sa::Vec2 origin) const
    {
        const sa::Vec2 bottom{origin.x + pos.x, origin.y + pos.y};
        // The doorway, seen where the door has swung away.
        b.DrawRect({bottom.x - kDoorFrame.x / 2, bottom.y - kDoorHeight}, {kDoorFrame.x, kDoorHeight},
                   {0.24f, 0.17f, 0.21f, 1.0f});
        if (sheet.texture)
        {
            // LimeZu drew the door for a wall three cells high; this one is two, so the swinging frames would poke
            // out over its top. Everything above the map's top edge is cut off.
            const float cut = std::clamp(kDoorBottom - pos.y, 0.0f, kDoorFrame.y);
            const float u = static_cast<float>(frame) / kDoorFrames;
            b.DrawSprite(sheet.texture, {{u, cut / kDoorFrame.y}, {1.0f / kDoorFrames, 1.0f - cut / kDoorFrame.y}},
                         {bottom.x - kDoorFrame.x / 2, bottom.y - kDoorBottom + cut}, {kDoorFrame.x, kDoorFrame.y - cut});
        }
        else   // no art: a door that gets narrower as it opens
        {
            const float w = kDoorFrame.x * (1.0f - static_cast<float>(frame) / (kDoorFrames - 1)) + 4.0f;
            b.DrawRect({bottom.x - kDoorFrame.x / 2, bottom.y - kDoorHeight}, {w, kDoorHeight}, {0.7f, 0.5f, 0.55f, 1.0f});
        }
    }
};

sa::SpriteSheet LoadCharacter(sa::Backend& b, const std::string& path)
{
    sa::SpriteSheet sheet;
    sheet.texture = b.LoadTexture(path, sa::TextureFilter::Pixel);
    sheet.cols = kSheetCols;
    sheet.rows = 3;
    sheet.frames = kSheetCols * 3;
    return sheet;
}

class CafeScene : public sa::Scene
{
public:
    explicit CafeScene(GameContext& ctx) : ctx_(ctx) {}

    void OnEnter(sa::Engine& engine) override
    {
        sa::Backend& b = engine.GetBackend();
        const std::string assets = AssetDir();
        sa::LoadFont(b, assets + "/studio/fonts/inter.png", assets + "/studio/fonts/inter.txt");
        if (!map_.Load(assets + "/cafe/cafe.tmj"))
        {
            problem_ = "The cafe map didn't load: " + map_.Error();
            return;
        }
        if (!map_.LoadTextures(b))
            problem_ = "No LimeZu art: copy it into game/assets/limezu/, then run game/tools/make_pink_art.py";
        origin_ = {std::round((kWidth - map_.PixelSize().x) / 2), std::round((kHeight - map_.PixelSize().y) / 2)};

        const float tile = static_cast<float>(map_.TileWidth());
        player_.sheet = LoadCharacter(b, assets + "/limezu/48x48/Chef_Alex_48x48.png");
        player_.feet = map_.SpawnPoint("player", {tile * 1.5f, tile * 3.0f});
        player_.stand = {0.95f, 0.95f, 0.95f, 1.0f};
        customer_.sheet = LoadCharacter(b, assets + "/limezu/48x48/Molly_48x48.png");
        customer_.feet = map_.SpawnPoint("customer", {tile * 3.5f, tile * 8.0f});
        customer_.facing = kUp;
        customer_.stand = {0.85f, 0.45f, 0.55f, 1.0f};

        door_.present = map_.SpawnPoint("door", {-1.0f, -1.0f}).x >= 0.0f;
        door_.pos = map_.SpawnPoint("door", {});
        door_.sheet.texture = b.LoadTexture(assets + "/limezu/pink/door.png", sa::TextureFilter::Pixel);
        door_.sheet.cols = kDoorFrames;
        door_.sheet.rows = 1;
        door_.sheet.frames = kDoorFrames;
    }

    void Update(sa::Engine& engine, double dt) override
    {
        sa::Backend& b = engine.GetBackend();
        if (b.KeyPressed(sa::Key::Escape))
            engine.Quit();
        if (map_.Cols() == 0)
            return;
        (void)ctx_;   // the customers will talk through ctx_.client (BidGPT), as in the market

        const auto held = [&](sa::Key a, sa::Key c) { return b.KeyDown(a) || b.KeyDown(c); };
        sa::Vec2 dir{(held(sa::Key::Right, sa::Key::D) ? 1.0f : 0.0f) - (held(sa::Key::Left, sa::Key::A) ? 1.0f : 0.0f),
                     (held(sa::Key::Down, sa::Key::S) ? 1.0f : 0.0f) - (held(sa::Key::Up, sa::Key::W) ? 1.0f : 0.0f)};
        player_.walking = dir.x != 0.0f || dir.y != 0.0f;
        if (player_.walking)
        {
            // On a diagonal keep facing the way you were if it is one of the two, so the sprite doesn't flicker.
            if (dir.x != 0.0f && dir.y != 0.0f)
            {
                const Facing h = dir.x > 0 ? kRight : kLeft, v = dir.y > 0 ? kDown : kUp;
                if (player_.facing != h && player_.facing != v)
                    player_.facing = v;
                dir = dir * (1.0f / std::sqrt(2.0f));
            }
            else
                player_.facing = dir.x > 0 ? kRight : dir.x < 0 ? kLeft : dir.y > 0 ? kDown : kUp;
            const tiles::Box box = player_.Box();
            const sa::Vec2 moved = map_.Move(box, dir * (kWalkSpeed * static_cast<float>(dt)));
            player_.feet = player_.feet + (moved - box.pos);
            player_.time += static_cast<float>(dt);
        }
        else
            player_.time = 0.0f;

        if (door_.present)
            door_.Update(door_.Near(player_.feet) || door_.Near(customer_.feet), static_cast<float>(dt));
    }

    void Render(sa::Engine& engine) override
    {
        sa::Backend& b = engine.GetBackend();
        b.DrawRect({0, 0}, {kWidth, kHeight}, {0.16f, 0.14f, 0.13f, 1.0f});
        if (map_.Cols() > 0)
            DrawRoom(b);
        sa::DrawText(b, {24, 18}, "Cat Cafe  (prototype)", 2.2f, {0.98f, 0.94f, 0.86f, 1.0f});
        sa::DrawText(b, {24, kHeight - 36}, "Arrows / WASD: walk      Esc: quit", 1.6f, {0.8f, 0.76f, 0.7f, 1.0f});
        if (!problem_.empty())
            sa::DrawText(b, {24, 50}, problem_, 1.6f, {1.0f, 0.65f, 0.5f, 1.0f});
    }

private:
    void DrawRoom(sa::Backend& b)
    {
        for (const tiles::TileLayer& layer : map_.Layers())
            if (!layer.sorted)
                map_.Draw(b, layer, origin_);
        if (!problem_.empty())   // no images: show what blocks
            for (int row = 0; row < map_.Rows(); ++row)
                for (int col = 0; col < map_.Cols(); ++col)
                    if (map_.IsSolid(col, row))
                        b.DrawRect({origin_.x + static_cast<float>(col * map_.TileWidth()),
                                    origin_.y + static_cast<float>(row * map_.TileHeight())},
                                   {static_cast<float>(map_.TileWidth()), static_cast<float>(map_.TileHeight())},
                                   {0.55f, 0.52f, 0.5f, 1.0f});
        // The door is part of the back wall, so it is drawn before anything that stands in front of the wall.
        if (door_.present)
            door_.Draw(b, origin_);

        // Furniture row by row from the back; before each row, the characters whose feet are above its bottom
        // edge. So a character stands in front of everything in the rows behind it and behind the rows in front.
        std::vector<const Walker*> walkers{&player_, &customer_};
        std::sort(walkers.begin(), walkers.end(), [](const Walker* a, const Walker* c) { return a->feet.y < c->feet.y; });
        size_t next = 0;
        for (int row = 0; row < map_.Rows(); ++row)
        {
            const float bottom = static_cast<float>((row + 1) * map_.TileHeight());
            for (; next < walkers.size() && walkers[next]->feet.y < bottom; ++next)
                walkers[next]->Draw(b, origin_);
            for (const tiles::TileLayer& layer : map_.Layers())
                if (layer.sorted)
                    map_.DrawRows(b, layer, origin_, row, row + 1);
        }
        for (; next < walkers.size(); ++next)
            walkers[next]->Draw(b, origin_);
    }

    GameContext& ctx_;
    tiles::TileMap map_;
    sa::Vec2 origin_;
    Walker player_;
    Walker customer_;
    Door door_;
    std::string problem_;
};

} // namespace

std::unique_ptr<sa::Scene> MakeCafeScene(GameContext& ctx) { return std::make_unique<CafeScene>(ctx); }
