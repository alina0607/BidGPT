// The cat cafe, seen from above: a room made of tiles (game/assets/cafe/cafe.tmj, a Tiled map). You are the cook in
// the kitchen (the top-left corner): take vegetables from the fridge, wash them at the sink, chop them on the board,
// cook them on the stove and put the dish on the pass, the long table's right half. The waiter takes it from the
// dining room side to the customer who ordered it. Customers come in at the front door and go to the reception
// counter first, where the receptionist gives them a table number; they walk to that table, order, eat and leave.
// Walls and furniture block, characters are drawn in front of or behind the furniture by where their feet are, and
// the front door opens when someone walks up to it.
//
// The art is LimeZu's Modern Interiors (48 px), which is licensed and not in this repo: copy it from the private
// bidgpt-art repo into game/assets/limezu/, then run game/tools/make_pink_art.py for the cafe's copies (pink
// sheets, and the animated GIFs as strips of frames). Without it the room is drawn as grey blocks and still plays.

#include "Characters.h"
#include "Scenes.h"
#include "TileMap.h"

#include "sa/Sprite.h"
#include "sa/Text.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <functional>
#include <string>
#include <vector>

namespace
{

constexpr float kWalkSpeed = 190.0f;     // px / s, the cook
constexpr float kWaiterSpeed = 150.0f;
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

sa::Vec2 Ahead(Facing f)
{
    constexpr std::array<sa::Vec2, 4> kAhead{{{1, 0}, {0, -1}, {-1, 0}, {0, 1}}};
    return kAhead[static_cast<size_t>(f)];
}

// What a character carries, drawn in their hands. The pictures are cells of food.png (LimeZu's Kitchen sheet at
// 48 px, 16 cells a row).
enum class Item
{
    None,
    Vegetables,   // from the fridge
    Washed,       // after the sink
    Chopped,      // after the board
    Dish,         // after the stove
};
constexpr int kFoodCols = 16;
constexpr int kFoodRows = 39;

int Picture(Item item)
{
    switch (item)
    {
    case Item::Vegetables:
    case Item::Washed: return 573;   // carrots
    case Item::Chopped: return 290;  // chopped vegetables on a plate
    case Item::Dish: return 384;     // the omelette, served
    case Item::None: break;
    }
    return -1;
}

void DrawFood(sa::Backend& b, sa::TextureId food, int cell, sa::Vec2 topLeft, float size)
{
    if (cell < 0)
        return;
    if (!food)   // no art: a plate
    {
        b.DrawRect({topLeft.x + size * 0.2f, topLeft.y + size * 0.35f}, {size * 0.6f, size * 0.3f}, {0.97f, 0.92f, 0.75f, 1.0f});
        return;
    }
    // Half a pixel in from the cell's edges (48 px cells), as TileSet::Cell does, so neighbours don't bleed in.
    const sa::Vec2 cellSize{1.0f / kFoodCols, 1.0f / kFoodRows};
    const sa::Vec2 inset{cellSize.x / 96.0f, cellSize.y / 96.0f};
    b.DrawSprite(food, {{static_cast<float>(cell % kFoodCols) * cellSize.x + inset.x, static_cast<float>(cell / kFoodCols) * cellSize.y + inset.y},
                        cellSize - inset * 2.0f},
                 topLeft, {size, size});
}

// A strip of equal frames side by side (an animated GIF, as make_pink_art.py saves it).
struct Strip
{
    sa::TextureId texture = 0;
    sa::Vec2 frame;
    int frames = 1;

    void Draw(sa::Backend& b, int i, sa::Vec2 topLeft) const
    {
        if (!texture)
            return;
        const float w = 1.0f / static_cast<float>(frames);
        const sa::Vec2 inset{w * 0.5f / frame.x, 0.5f / frame.y};   // half a pixel, so the next frame doesn't bleed in
        b.DrawSprite(texture, {{static_cast<float>(i % frames) * w + inset.x, inset.y}, {w - 2 * inset.x, 1.0f - 2 * inset.y}},
                     topLeft, frame);
    }
};

Strip LoadStrip(sa::Backend& b, const std::string& path, sa::Vec2 frame, int frames)
{
    return {b.LoadTexture(path, sa::TextureFilter::Pixel), frame, frames};
}

struct Walker
{
    sa::SpriteSheet sheet;
    sa::Vec2 feet;      // middle of the feet, map pixels
    Facing facing = kDown;
    bool walking = false;
    float time = 0.0f;
    Item carrying = Item::None;
    sa::Color stand{0.45f, 0.35f, 0.3f, 1.0f};   // drawn as a block when there is no art

    tiles::Box Box() const { return {{feet.x - kFeet.x / 2, feet.y - kFeet.y}, kFeet}; }

    int Frame() const
    {
        if (!walking)
            return facing;
        return 2 * kSheetCols + facing * kWalkFrames + static_cast<int>(time * kWalkFps) % kWalkFrames;
    }

    // With what they carry: held in front of them, so behind them when they face away.
    void Draw(sa::Backend& b, sa::Vec2 origin, sa::TextureId food) const
    {
        const sa::Vec2 topLeft{std::round(origin.x + feet.x - kCharacterSize.x / 2),
                               std::round(origin.y + feet.y - kCharacterSize.y + 4)};   // the art's feet sit 4 px up
        const sa::Vec2 hands{topLeft.x + 6, topLeft.y + 42};
        if (facing == kUp)
            DrawFood(b, food, Picture(carrying), hands, 36);
        if (sheet.texture)
            sheet.Draw(b, Frame(), topLeft, kCharacterSize);
        else
            b.DrawRect({topLeft.x + 12, topLeft.y + 40}, {24, 56}, stand);
        if (facing != kUp)
            DrawFood(b, food, Picture(carrying), {hands.x, hands.y + 6}, 36);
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

// The kitchen's animations (LimeZu's GIFs). The fridge is always drawn (its first frame is the closed fridge); the
// sink, burner and pan are drawn over the counter's own picture only while they are in use.
constexpr float kFridgeTimes[] = {0.5f, 0.1f, 0.1f, 0.1f, 0.1f, 0.5f, 0.1f, 0.1f, 0.1f, 0.1f};   // the GIF's
constexpr int kFridgeOpen = 5;    // the frame it is wide open: the vegetables come out
constexpr float kStationFps = 10.0f;
constexpr float kWashTime = 2.0f;
constexpr float kChopTime = 2.0f;
constexpr float kCookTime = 4.0f;

// The steps, in order: the cook does one at a station, holding what the step before gave.
enum class Task
{
    None,
    Fridge,   // the fridge opens and shuts; vegetables
    Wash,     // at the sink
    Chop,     // at the board (LimeZu has no chopping animation: the cook stands at the board for kChopTime)
};

struct Station
{
    std::string name;   // fridge, sink, board, stove, pass
    tiles::Box area;    // the cells it covers, map pixels
};

// A customer's visit, in order: in at the front door, into the line at the reception counter, a table number from
// the receptionist, to that table (they stand behind it), an order, the meal, and out the way they came.
enum class Visit
{
    Gone,       // not in the cafe: a free slot
    Arriving,   // outside, while the door opens
    InLine,     // walking to, or standing in, the line in front of the reception counter
    Talking,    // at the counter: asks for a table, and the receptionist gives one
    ToTable,
    Choosing,   // at the table, a moment before ordering
    Waiting,    // ordered: a bubble with the dish over their head until the waiter brings it
    Eating,     // the dish is on their table
    Leaving,    // back to the door
    Exiting,    // out through it
};

struct Customer
{
    Walker body;
    Visit visit = Visit::Gone;
    std::vector<tiles::Cell> path;
    tiles::Cell spot{-1, -1};   // their place in the line, while in it
    int arrival = 0;            // the order they came in: the line is first come first served
    int table = -1;             // index into tables_, from the receptionist until they leave it
    float timer = 0.0f;
};
constexpr float kCustomerSpeed = 110.0f;
constexpr float kAskTime = 1.4f;      // "A table, please!"
constexpr float kAnswerTime = 1.6f;   // "Table 2, please!"
constexpr float kChooseTime = 2.0f;
constexpr float kEatTime = 8.0f;
constexpr int kLineLength = 4;        // no one else comes in while this many are waiting for a table
constexpr float kArrivalGaps[] = {7.0f, 11.0f, 6.0f, 9.0f, 8.0f};   // seconds between customers, in turn
// customer_1.png … customer_4.png (make_pink_art.py: Molly with other hair and clothes), and their colour when there
// is no art.
constexpr int kCustomerLooks = 4;
constexpr std::array<sa::Color, kCustomerLooks> kCustomerColours{{{0.3f, 0.55f, 0.4f, 1.0f},
                                                                  {0.6f, 0.35f, 0.55f, 1.0f},
                                                                  {0.5f, 0.4f, 0.7f, 1.0f},
                                                                  {0.3f, 0.6f, 0.6f, 1.0f}}};

// The receptionist: LimeZu's GIF of a girl typing at a laptop, its top 75 rows (make_pink_art.py), sitting behind
// the reception counter with the laptop on its top.
constexpr int kReceptionistFrames = 7;
constexpr sa::Vec2 kReceptionistFrame{48.0f, 75.0f};
constexpr float kReceptionistLift = 45.0f;   // her frame's top is this far above the top of the counter's cell
constexpr float kReceptionistFps = 8.0f;

// A dish on the pass, and who it is for (-1: nobody has ordered it yet).
struct PassPlace
{
    bool dish = false;
    int customer = -1;
};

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
        tile_ = static_cast<float>(map_.TileWidth());

        const std::string art = assets + "/limezu/";
        player_.sheet = LoadCharacter(b, art + "48x48/Chef_Alex_48x48.png");
        player_.feet = map_.SpawnPoint("player", {tile_ * 4.5f, tile_ * 4.0f});
        player_.facing = kUp;
        player_.stand = {0.95f, 0.95f, 0.95f, 1.0f};
        waiter_.sheet = LoadCharacter(b, art + "48x48/Molly_48x48.png");
        waiter_.feet = map_.SpawnPoint("waiter", {tile_ * 10.5f, tile_ * 7.0f});
        waiter_.stand = {0.85f, 0.45f, 0.55f, 1.0f};
        waiterHome_ = map_.CellAt(waiter_.feet);
        for (int i = 0; i < kCustomerLooks; ++i)
            customerSheets_[static_cast<size_t>(i)] = LoadCharacter(b, art + "pink/customer_" + std::to_string(i + 1) + ".png");
        receptionist_ = LoadStrip(b, art + "pink/receptionist.png", kReceptionistFrame, kReceptionistFrames);

        food_ = b.LoadTexture(art + "pink/food.png", sa::TextureFilter::Pixel);
        fridge_ = LoadStrip(b, art + "pink/fridge.png", {96, 144}, 10);
        sink_ = LoadStrip(b, art + "pink/sink.png", {96, 48}, 3);
        burner_ = LoadStrip(b, art + "pink/burner.png", {48, 48}, 4);
        pan_ = LoadStrip(b, art + "pink/pan.png", {96, 96}, 8);

        for (const tiles::Spawn& s : map_.Spawns())
        {
            if (s.name == "table")
                tables_.push_back({s.pos, s.size});
            else if (s.size.x > 0.0f)
                stations_.push_back({s.name, {s.pos, s.size}});
        }
        // Customers talk to the receptionist from the floor below the counter's front (the counter's top is the
        // receptionist's cell, its front the next row).
        if (const Station* reception = Find("reception"))
        {
            const tiles::Cell desk = map_.CellAt(reception->area.pos);
            talkSpot_ = {desk.col, desk.row + 2};
        }
        if (const Station* pass = Find("pass"))
            passPlaces_.assign(static_cast<size_t>(pass->area.size.x / tile_), {});

        door_.present = map_.SpawnPoint("door", {-1.0f, -1.0f}).x >= 0.0f;
        door_.pos = map_.SpawnPoint("door", {});
        door_.sheet.texture = b.LoadTexture(art + "pink/door.png", sa::TextureFilter::Pixel);
        door_.sheet.cols = kDoorFrames;
        door_.sheet.rows = 1;
        door_.sheet.frames = kDoorFrames;
        doorStep_ = door_.pos + sa::Vec2{12.0f, 6.0f};   // just inside the doorway: where customers appear and vanish
        doorCell_ = map_.CellAt(doorStep_);
    }

    void Update(sa::Engine& engine, double delta) override
    {
        sa::Backend& b = engine.GetBackend();
        if (b.KeyPressed(sa::Key::Escape))
            engine.Quit();
        if (map_.Cols() == 0)
            return;
        (void)ctx_;   // the customers will talk through ctx_.client (BidGPT), as in the market
        const float dt = static_cast<float>(delta);
        time_ += dt;

        UpdateCook(b, dt);
        UpdateKitchen(dt);
        UpdateCustomers(dt);
        UpdateWaiter(dt);
        if (door_.present)
        {
            bool someone = door_.Near(player_.feet) || door_.Near(waiter_.feet);
            for (const Customer& c : customers_)
                someone = someone || (c.visit != Visit::Gone && door_.Near(c.body.feet));
            door_.Update(someone, dt);
        }
    }

    void Render(sa::Engine& engine) override
    {
        sa::Backend& b = engine.GetBackend();
        b.DrawRect({0, 0}, {kWidth, kHeight}, {0.16f, 0.14f, 0.13f, 1.0f});
        if (map_.Cols() > 0)
            DrawRoom(b);
        const sa::Color text{0.98f, 0.94f, 0.86f, 1.0f};
        sa::DrawText(b, {24, 18}, "Cat Cafe  (prototype)", 2.2f, text);
        sa::DrawText(b, {kWidth - 230, 18}, "Served: " + std::to_string(served_), 2.0f, text);
        sa::DrawText(b, {24, kHeight - 62}, Hint(), 1.7f, {1.0f, 0.85f, 0.9f, 1.0f});
        sa::DrawText(b, {24, kHeight - 36}, "Arrows / WASD: walk      Space: use what you face      Esc: quit", 1.6f,
                     {0.8f, 0.76f, 0.7f, 1.0f});
        if (!problem_.empty())
            sa::DrawText(b, {24, 50}, problem_, 1.6f, {1.0f, 0.65f, 0.5f, 1.0f});
    }

private:
    // --- the cook (you) -------------------------------------------------------------------------------------------

    void UpdateCook(sa::Backend& b, float dt)
    {
        if (task_ != Task::None)   // busy at a station: stands still until it is done
        {
            player_.walking = false;
            taskTime_ += dt;
            if (task_ == Task::Fridge)
            {
                if (fridgeFrame_ >= kFridgeOpen)
                    player_.carrying = Item::Vegetables;
                if (fridgeFrame_ == 0)
                    task_ = Task::None;
            }
            else if (taskTime_ >= (task_ == Task::Wash ? kWashTime : kChopTime))
            {
                player_.carrying = task_ == Task::Wash ? Item::Washed : Item::Chopped;
                task_ = Task::None;
            }
            return;
        }
        if (b.KeyPressed(sa::Key::Space))
            Use();

        const auto held = [&](sa::Key a, sa::Key c) { return b.KeyDown(a) || b.KeyDown(c); };
        sa::Vec2 dir{(held(sa::Key::Right, sa::Key::D) ? 1.0f : 0.0f) - (held(sa::Key::Left, sa::Key::A) ? 1.0f : 0.0f),
                     (held(sa::Key::Down, sa::Key::S) ? 1.0f : 0.0f) - (held(sa::Key::Up, sa::Key::W) ? 1.0f : 0.0f)};
        player_.walking = dir.x != 0.0f || dir.y != 0.0f;
        if (!player_.walking)
        {
            player_.time = 0.0f;
            return;
        }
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
        const sa::Vec2 moved = map_.Move(box, dir * (kWalkSpeed * dt));
        player_.feet = player_.feet + (moved - box.pos);
        player_.time += dt;
    }

    // The station the cook faces, and the cell of it: looks a little way ahead of the feet, then further (a counter's
    // top is a cell beyond its front).
    const Station* Faced(tiles::Cell* cell) const
    {
        for (const float reach : {20.0f, 40.0f, 60.0f})
        {
            const tiles::Cell c = map_.CellAt(player_.feet + Ahead(player_.facing) * reach);
            for (const Station& s : stations_)
                if (Contains(s.area, c))
                {
                    *cell = c;
                    return &s;
                }
        }
        return nullptr;
    }

    // Space: the next step, if what you face is the station for it.
    void Use()
    {
        tiles::Cell cell;
        const Station* s = Faced(&cell);
        if (!s)
            return;
        Item& hands = player_.carrying;
        if (s->name == "fridge" && hands == Item::None && fridgeFrame_ == 0)
        {
            task_ = Task::Fridge;
            fridgeFrame_ = 1;
            fridgeTime_ = 0.0f;
        }
        else if (s->name == "sink" && hands == Item::Vegetables)
            Start(Task::Wash);
        else if (s->name == "board" && hands == Item::Washed)
            Start(Task::Chop);
        else if (s->name == "stove" && hands == Item::Chopped && !cooking_ && !cooked_)
        {
            hands = Item::None;   // into the pan: the cook can do something else while it cooks
            cooking_ = true;
            cookTime_ = 0.0f;
        }
        else if (s->name == "stove" && hands == Item::None && cooked_)
        {
            hands = Item::Dish;
            cooked_ = false;
        }
        else if (s->name == "pass" && hands == Item::Dish)
        {
            PassPlace& place = passPlaces_[static_cast<size_t>(cell.col - map_.CellAt(s->area.pos).col)];
            if (place.dish)
                return;
            place = {true, NextOrder()};
            hands = Item::None;
        }
    }

    void Start(Task t)
    {
        task_ = t;
        taskTime_ = 0.0f;
    }

    // What to do next, for the line at the bottom of the screen.
    std::string Hint() const
    {
        switch (player_.carrying)
        {
        case Item::Vegetables: return "Wash the vegetables at the sink.";
        case Item::Washed: return "Chop them on the cutting board (the long table, left).";
        case Item::Chopped: return cooking_ || cooked_ ? "The stove is busy: wait for the pan." : "Cook them on the stove.";
        case Item::Dish: return "Put the dish on the pass (the long table, right) for the waiter.";
        case Item::None: break;
        }
        if (cooked_)
            return "The omelette is done: take it from the stove.";
        if (cooking_)
            return "Cooking...  get the next vegetables meanwhile.";
        return "Take vegetables from the fridge (Space, facing it).";
    }

    // --- the kitchen's animations -----------------------------------------------------------------------------------

    void UpdateKitchen(float dt)
    {
        if (fridgeFrame_ != 0)   // the cook opened it: plays once through, back to the closed frame
            for (fridgeTime_ += dt; fridgeFrame_ != 0 && fridgeTime_ >= kFridgeTimes[fridgeFrame_];)
            {
                fridgeTime_ -= kFridgeTimes[fridgeFrame_];
                fridgeFrame_ = (fridgeFrame_ + 1) % static_cast<int>(std::size(kFridgeTimes));
            }
        if (cooking_ && (cookTime_ += dt) >= kCookTime)
        {
            cooking_ = false;
            cooked_ = true;
        }
    }

    // --- customers and the waiter ---------------------------------------------------------------------------------

    void UpdateCustomers(float dt)
    {
        if ((nextArrival_ -= dt) <= 0.0f)   // the next one comes in, if there is a table for them; else try again soon
            nextArrival_ = Arrive() ? kArrivalGaps[static_cast<size_t>(arrivals_) % std::size(kArrivalGaps)] : 1.0f;

        // The line, first come first served: the first at the counter, the others behind them going left.
        std::vector<Customer*> line;
        for (Customer& c : customers_)
            if (c.visit == Visit::InLine || c.visit == Visit::Talking)
                line.push_back(&c);
        std::sort(line.begin(), line.end(), [](const Customer* a, const Customer* c) { return a->arrival < c->arrival; });
        for (size_t k = 0; k < line.size(); ++k)
        {
            Customer& c = *line[k];
            if (c.visit == Visit::Talking)
            {
                Talk(c, dt);
                continue;
            }
            const tiles::Cell spot{talkSpot_.col - static_cast<int>(k), talkSpot_.row};
            if (!(spot == c.spot))   // a new place in the line: the first time, or someone ahead has gone to a table
            {
                c.spot = spot;
                map_.FindPath(map_.CellAt(c.body.feet), spot, c.path);
            }
            if (!c.path.empty())
                Step(c.body, c.path, kCustomerSpeed, dt);
            else
            {
                c.body.walking = false;
                c.body.facing = k == 0 ? kUp : kRight;   // at the counter, or looking at the line ahead
                if (k == 0)
                {
                    c.visit = Visit::Talking;
                    c.timer = 0.0f;
                }
            }
        }

        for (size_t i = 0; i < customers_.size(); ++i)
        {
            Customer& c = customers_[i];
            switch (c.visit)
            {
            case Visit::Arriving:   // in once the door is open
                if (door_.frame == kDoorFrames - 1)
                    c.visit = Visit::InLine;
                break;
            case Visit::ToTable:
                if (!c.path.empty())
                    Step(c.body, c.path, kCustomerSpeed, dt);
                else
                {
                    c.body.walking = false;
                    c.body.facing = kDown;   // behind the table, facing the room
                    c.visit = Visit::Choosing;
                    c.timer = kChooseTime;
                }
                break;
            case Visit::Choosing:
                if ((c.timer -= dt) <= 0.0f)
                {
                    c.visit = Visit::Waiting;
                    orders_.push_back(static_cast<int>(i));
                    // A dish already waiting on the pass for nobody is theirs.
                    for (PassPlace& p : passPlaces_)
                        if (p.dish && p.customer < 0)
                        {
                            p.customer = NextOrder();
                            break;
                        }
                }
                break;
            case Visit::Eating:
                if ((c.timer -= dt) <= 0.0f)   // the plate goes, and so do they: the table is free again
                {
                    c.visit = Visit::Leaving;
                    c.table = -1;
                    map_.FindPath(map_.CellAt(c.body.feet), doorCell_, c.path);
                }
                break;
            case Visit::Leaving:
                if (!c.path.empty())
                    Step(c.body, c.path, kCustomerSpeed, dt);
                else
                    c.visit = Visit::Exiting;
                break;
            case Visit::Exiting:   // up into the doorway, and gone
                if (MoveTowards(c.body, doorStep_, kCustomerSpeed, dt))
                    c.visit = Visit::Gone;
                break;
            default: break;
            }
        }
    }

    // A new customer at the door, if every customer already in (or coming in) has a table and one is still free, and
    // the line isn't too long. They wear the next of the customers' looks in turn.
    bool Arrive()
    {
        if (!door_.present || talkSpot_.col < 0)
            return false;
        int pending = 0, seated = 0;
        for (const Customer& c : customers_)
        {
            if (c.visit == Visit::Arriving || c.visit == Visit::InLine || c.visit == Visit::Talking)
                ++pending;
            else if (c.table >= 0)
                ++seated;
        }
        if (pending + seated >= static_cast<int>(tables_.size()) || pending >= kLineLength)
            return false;
        auto slot = std::find_if(customers_.begin(), customers_.end(), [](const Customer& c) { return c.visit == Visit::Gone; });
        if (slot == customers_.end())
            slot = customers_.insert(customers_.end(), Customer{});
        Customer& c = *slot;
        c = {};
        const size_t look = static_cast<size_t>(arrivals_ % kCustomerLooks);
        c.body.sheet = customerSheets_[look];
        c.body.stand = kCustomerColours[look];
        c.body.feet = doorStep_;
        c.visit = Visit::Arriving;
        c.arrival = arrivals_++;
        return true;
    }

    // At the counter: they ask, the receptionist looks for a free table and says its number, and off they go to it.
    void Talk(Customer& c, float dt)
    {
        c.timer += dt;
        if (c.timer < kAskTime)
            return;
        if (c.table < 0)
        {
            c.table = FreeTable();
            if (c.table < 0)   // none free (Arrive lets no one in without one, so only if that changes): wait
            {
                c.timer = kAskTime;
                return;
            }
        }
        if (c.timer >= kAskTime + kAnswerTime)
        {
            const tiles::Cell first = map_.CellAt(tables_[static_cast<size_t>(c.table)].pos);
            map_.FindPath(map_.CellAt(c.body.feet), {first.col + 1, first.row - 1}, c.path);   // behind its cloth
            c.visit = Visit::ToTable;
        }
    }

    // The lowest-numbered table nobody has been given (-1 if none).
    int FreeTable() const
    {
        for (size_t t = 0; t < tables_.size(); ++t)
            if (std::none_of(customers_.begin(), customers_.end(), [&](const Customer& c) { return c.table == static_cast<int>(t); }))
                return static_cast<int>(t);
        return -1;
    }

    // The customer who ordered first and has no dish on its way yet (-1 if none).
    int NextOrder()
    {
        if (orders_.empty())
            return -1;
        const int c = orders_.front();
        orders_.pop_front();
        return c;
    }

    enum class Errand
    {
        Home,       // at the waiting spot, or walking back to it
        ToPass,     // to the dining room side of a dish on the pass
        ToTable,    // with the dish, to the customer's table
    };

    void UpdateWaiter(float dt)
    {
        if (pause_ > 0.0f)   // reaching over the pass or the table
        {
            pause_ -= dt;
            return;
        }
        if (errand_ == Errand::Home && path_.empty())
            for (size_t i = 0; i < passPlaces_.size(); ++i)
                if (passPlaces_[i].dish && passPlaces_[i].customer >= 0)
                {
                    // The cell on the dining room side: the pass's top row, its front, then the floor.
                    const tiles::Cell place = map_.CellAt(Find("pass")->area.pos);
                    if (Walk({place.col + static_cast<int>(i), place.row + 2}))
                    {
                        errand_ = Errand::ToPass;
                        place_ = static_cast<int>(i);
                    }
                    break;
                }

        if (!path_.empty())
        {
            Step(waiter_, path_, kWaiterSpeed, dt);
            return;
        }
        waiter_.walking = false;
        if (errand_ == Errand::ToPass)   // arrived: take the dish
        {
            waiter_.facing = kUp;
            PassPlace& p = passPlaces_[static_cast<size_t>(place_)];
            waiter_.carrying = Item::Dish;
            customer_ = p.customer;
            p = {};
            pause_ = 0.4f;
            const tiles::Box& table = tables_[static_cast<size_t>(customers_[static_cast<size_t>(customer_)].table)];
            const tiles::Cell first = map_.CellAt(table.pos);
            Walk({first.col + 1, first.row + static_cast<int>(table.size.y / tile_)});   // in front of its cloth
            errand_ = Errand::ToTable;
        }
        else if (errand_ == Errand::ToTable)   // arrived: serve
        {
            waiter_.facing = kUp;
            waiter_.carrying = Item::None;
            Customer& c = customers_[static_cast<size_t>(customer_)];
            c.visit = Visit::Eating;
            c.timer = kEatTime;
            ++served_;
            pause_ = 0.4f;
            Walk(waiterHome_);
            errand_ = Errand::Home;
        }
        else if (map_.CellAt(waiter_.feet) == waiterHome_)
            waiter_.facing = kDown;
    }

    // Sets off along the shortest path to a cell; false if there is none.
    bool Walk(tiles::Cell to)
    {
        return map_.FindPath(map_.CellAt(waiter_.feet), to, path_);
    }

    // Towards the next cell of a path: the middle of its bottom, where feet stand.
    void Step(Walker& w, std::vector<tiles::Cell>& path, float speed, float dt) const
    {
        const tiles::Cell next = path.front();
        if (MoveTowards(w, {(static_cast<float>(next.col) + 0.5f) * tile_, (static_cast<float>(next.row) + 1.0f) * tile_ - 6.0f}, speed, dt))
            path.erase(path.begin());
    }

    // A walker straight towards a point, facing the way it goes; true once there.
    static bool MoveTowards(Walker& w, sa::Vec2 target, float speed, float dt)
    {
        const sa::Vec2 d = target - w.feet;
        const float distance = std::sqrt(d.x * d.x + d.y * d.y);
        const float step = speed * dt;
        w.walking = true;
        w.time += dt;
        if (std::fabs(d.x) > 0.5f || std::fabs(d.y) > 0.5f)
            w.facing = std::fabs(d.x) > std::fabs(d.y) ? (d.x > 0 ? kRight : kLeft) : (d.y > 0 ? kDown : kUp);
        if (distance <= step)
        {
            w.feet = target;
            return true;
        }
        w.feet = w.feet + d * (step / distance);
        return false;
    }

    // --- drawing --------------------------------------------------------------------------------------------------

    void DrawRoom(sa::Backend& b)
    {
        for (const tiles::TileLayer& layer : map_.Layers())
            if (!layer.sorted)
                map_.Draw(b, layer, origin_);
        if (!problem_.empty())   // no images: show what blocks
            for (int row = 0; row < map_.Rows(); ++row)
                for (int col = 0; col < map_.Cols(); ++col)
                    if (map_.IsSolid(col, row))
                        b.DrawRect(At(col, row), {tile_, tile_}, {0.55f, 0.52f, 0.5f, 1.0f});
        // The door is part of the back wall, so it is drawn before anything that stands in front of the wall.
        if (door_.present)
            door_.Draw(b, origin_);

        // Everything else row by row from the back: each row's furniture, then what stands on it (the kitchen's
        // animations, dishes), with the characters whose feet are above the row's bottom edge drawn before it. So a
        // character stands in front of everything in the rows behind it and behind the rows in front.
        struct Figure
        {
            float feetY;
            std::function<void()> draw;
        };
        std::vector<Figure> figures{{player_.feet.y, [&] { player_.Draw(b, origin_, food_); }},
                                    {waiter_.feet.y, [&] { waiter_.Draw(b, origin_, food_); }}};
        for (const Customer& c : customers_)
            if (c.visit != Visit::Gone && c.visit != Visit::Arriving)
                figures.push_back({c.body.feet.y, [&] { c.body.Draw(b, origin_, food_); }});
        std::stable_sort(figures.begin(), figures.end(), [](const Figure& a, const Figure& c) { return a.feetY < c.feetY; });
        size_t next = 0;
        for (int row = 0; row < map_.Rows(); ++row)
        {
            const float bottom = static_cast<float>(row + 1) * tile_;
            for (; next < figures.size() && figures[next].feetY < bottom; ++next)
                figures[next].draw();
            for (const tiles::TileLayer& layer : map_.Layers())
                if (layer.sorted)
                    map_.DrawRows(b, layer, origin_, row, row + 1);
            DrawOnRow(b, row);
        }
        for (; next < figures.size(); ++next)
            figures[next].draw();

        // Over everything: the customers' orders and the progress of what is being done.
        for (const Customer& c : customers_)
        {
            if (c.visit == Visit::Waiting)
                DrawBubble(b, c.body.feet);
            else if (c.visit == Visit::Talking && c.timer < kAskTime)
                Say(b, c.body.feet + sa::Vec2{0, -98}, "A table, please!");
            else if (c.visit == Visit::Talking)   // the receptionist answers, over her head
                Say(b, ReceptionistTop() + sa::Vec2{0, -2},
                    c.table >= 0 ? "Table " + std::to_string(c.table + 1) + ", please!" : "Just a moment, please!");
        }
        if (task_ == Task::Wash || task_ == Task::Chop)
            DrawProgress(b, player_.feet + sa::Vec2{0, -100}, taskTime_ / (task_ == Task::Wash ? kWashTime : kChopTime));
        if (const Station* stove = Find("stove"); stove && cooking_)
            DrawProgress(b, stove->area.pos + sa::Vec2{tile_ / 2, -tile_ * 0.4f}, cookTime_ / kCookTime);
    }

    // What stands on the furniture of a row: drawn after that row's tiles.
    void DrawOnRow(sa::Backend& b, int row)
    {
        for (const Station& s : stations_)
        {
            const tiles::Cell first = map_.CellAt(s.area.pos);
            const int last = first.row + static_cast<int>(s.area.size.y / tile_) - 1;
            const sa::Vec2 at = At(first.col, first.row);
            if (s.name == "fridge" && row == last)   // 3 cells high, the door swings out over the cell to its right
                fridge_.Draw(b, fridgeFrame_, at);
            else if (s.name == "sink" && row == first.row && task_ == Task::Wash)
                sink_.Draw(b, Loop(), at);
            else if (s.name == "stove" && row == first.row && (cooking_ || cooked_))
            {
                burner_.Draw(b, Loop(), at);
                // The pan is drawn on a 2 × 2 cell canvas: on the burners, its handle out over the next cell.
                pan_.Draw(b, cooked_ ? pan_.frames - 1 : static_cast<int>(cookTime_ / kCookTime * static_cast<float>(pan_.frames)),
                          {at.x, at.y - tile_});
            }
            else if (s.name == "reception" && row == first.row)
                DrawReceptionist(b, at);
            else if (s.name == "pass" && row == first.row)
                for (size_t i = 0; i < passPlaces_.size(); ++i)
                    if (passPlaces_[i].dish)
                        DrawFood(b, food_, Picture(Item::Dish), {at.x + static_cast<float>(i) * tile_, at.y - 6}, tile_);
        }
        for (size_t i = 0; i < tables_.size(); ++i)
        {
            const tiles::Box& t = tables_[i];
            if (map_.CellAt(t.pos).row != row)
                continue;
            DrawTableNumber(b, origin_ + t.pos + sa::Vec2{t.size.x / 2, t.size.y - 20}, static_cast<int>(i) + 1);
            for (const Customer& c : customers_)   // a dish being eaten, in the middle of the cloth
                if (c.visit == Visit::Eating && c.table == static_cast<int>(i))
                    DrawFood(b, food_, Picture(Item::Dish), origin_ + t.pos + sa::Vec2{t.size.x / 2 - tile_ / 2, 2}, tile_);
        }
    }

    // The receptionist behind the counter's top cell, her laptop on it (a block when there is no art).
    void DrawReceptionist(sa::Backend& b, sa::Vec2 cellTopLeft) const
    {
        const sa::Vec2 topLeft{cellTopLeft.x, cellTopLeft.y - kReceptionistLift};
        if (receptionist_.texture)
            receptionist_.Draw(b, static_cast<int>(time_ * kReceptionistFps), topLeft);
        else
            b.DrawRect({topLeft.x + 12, topLeft.y + 6}, {24, 40}, {0.9f, 0.6f, 0.7f, 1.0f});
    }

    // The middle of the top of the receptionist's head, map pixels.
    sa::Vec2 ReceptionistTop() const
    {
        const Station* reception = Find("reception");
        if (!reception)
            return {};
        return reception->area.pos + sa::Vec2{tile_ / 2, -kReceptionistLift};
    }

    // A table's number on a little card, centred on a screen point.
    void DrawTableNumber(sa::Backend& b, sa::Vec2 centre, int number) const
    {
        const std::string text = std::to_string(number);
        constexpr float kScale = 1.5f;
        b.DrawRect(centre - sa::Vec2{11, 11}, {22, 22}, {0.45f, 0.25f, 0.33f, 1.0f});
        b.DrawRect(centre - sa::Vec2{9, 9}, {18, 18}, {1.0f, 0.97f, 0.95f, 1.0f});
        sa::DrawText(b, {std::round(centre.x - sa::TextWidth(text, kScale) / 2), std::round(centre.y - sa::kGlyphSize * kScale / 2)},
                     text, kScale, {0.45f, 0.25f, 0.33f, 1.0f});
    }

    // A speech bubble with a line of text, its tail at a map point (above someone's head).
    void Say(sa::Backend& b, sa::Vec2 mapPoint, const std::string& text) const
    {
        constexpr float kScale = 1.5f;
        const sa::Vec2 size{std::round(sa::TextWidth(text, kScale)) + 16, sa::kGlyphSize * kScale + 12};
        const sa::Vec2 tail = origin_ + mapPoint;
        const sa::Vec2 at{std::clamp(std::round(tail.x - size.x / 2), 4.0f, kWidth - size.x - 4), std::round(tail.y - size.y - 6)};
        const sa::Color ink{0.25f, 0.2f, 0.25f, 1.0f};
        b.DrawRect(at - sa::Vec2{2, 2}, size + sa::Vec2{4, 4}, ink);
        b.DrawRect(at, size, {1.0f, 0.98f, 0.96f, 1.0f});
        b.DrawRect({std::round(tail.x - 4), at.y + size.y}, {8, 6}, ink);
        sa::DrawText(b, at + sa::Vec2{8, 6}, text, kScale, ink);
    }

    // An order: a speech bubble with the dish, over a customer's head.
    void DrawBubble(sa::Backend& b, sa::Vec2 feet) const
    {
        const sa::Vec2 at = origin_ + feet + sa::Vec2{-4, -132};
        const sa::Color ink{0.25f, 0.2f, 0.25f, 1.0f};
        b.DrawRect(at - sa::Vec2{2, 2}, {48, 44}, ink);
        b.DrawRect(at, {44, 40}, {1.0f, 0.98f, 0.96f, 1.0f});
        b.DrawRect(at + sa::Vec2{6, 40}, {8, 6}, ink);
        DrawFood(b, food_, Picture(Item::Dish), at + sa::Vec2{-2, -4}, 48);
    }

    // A bar filling up, centred over a map point.
    void DrawProgress(sa::Backend& b, sa::Vec2 mapPoint, float done) const
    {
        const sa::Vec2 at = origin_ + mapPoint + sa::Vec2{-22, 0};
        b.DrawRect(at - sa::Vec2{2, 2}, {48, 12}, {0.25f, 0.2f, 0.25f, 1.0f});
        b.DrawRect(at, {44 * std::clamp(done, 0.0f, 1.0f), 8}, {1.0f, 0.55f, 0.7f, 1.0f});
    }

    // --- small helpers --------------------------------------------------------------------------------------------

    int Loop() const { return static_cast<int>(time_ * kStationFps); }   // a looping animation's frame (Strip wraps it)
    sa::Vec2 At(int col, int row) const { return origin_ + sa::Vec2{static_cast<float>(col) * tile_, static_cast<float>(row) * tile_}; }

    bool Contains(const tiles::Box& area, tiles::Cell c) const
    {
        const sa::Vec2 middle{(static_cast<float>(c.col) + 0.5f) * tile_, (static_cast<float>(c.row) + 0.5f) * tile_};
        return middle.x > area.pos.x && middle.x < area.pos.x + area.size.x && middle.y > area.pos.y &&
               middle.y < area.pos.y + area.size.y;
    }

    const Station* Find(std::string_view name) const
    {
        for (const Station& s : stations_)
            if (s.name == name)
                return &s;
        return nullptr;
    }

    GameContext& ctx_;
    tiles::TileMap map_;
    sa::Vec2 origin_;
    float tile_ = 48.0f;
    float time_ = 0.0f;
    std::string problem_;

    Walker player_;
    Task task_ = Task::None;
    float taskTime_ = 0.0f;

    std::vector<Station> stations_;
    std::vector<tiles::Box> tables_;
    sa::TextureId food_ = 0;
    Strip fridge_, sink_, burner_, pan_;
    int fridgeFrame_ = 0;       // 0: shut, at rest
    float fridgeTime_ = 0.0f;
    bool cooking_ = false;
    bool cooked_ = false;       // done, in the pan, until the cook takes it
    float cookTime_ = 0.0f;
    std::vector<PassPlace> passPlaces_;   // one per cell of the pass, left to right

    std::vector<Customer> customers_;
    std::array<sa::SpriteSheet, kCustomerLooks> customerSheets_;
    Strip receptionist_;
    tiles::Cell talkSpot_{-1, -1};   // where the first in line stands to talk to the receptionist
    float nextArrival_ = 1.0f;       // seconds until the next customer comes in
    int arrivals_ = 0;
    std::deque<int> orders_;    // customers waiting, first come first served, whose dish hasn't been made yet
    int served_ = 0;

    Walker waiter_;
    tiles::Cell waiterHome_;
    Errand errand_ = Errand::Home;
    std::vector<tiles::Cell> path_;
    int place_ = -1;            // the place on the pass the waiter is going to
    int customer_ = -1;         // the customer the waiter is serving
    float pause_ = 0.0f;

    Door door_;
    sa::Vec2 doorStep_;         // just inside the doorway, map pixels
    tiles::Cell doorCell_;
};

} // namespace

std::unique_ptr<sa::Scene> MakeCafeScene(GameContext& ctx) { return std::make_unique<CafeScene>(ctx); }
