#pragma once

#include "Crowd.h"
#include "Stage.h"
#include "Ui.h"

#include "sa/Backend.h"
#include "sa/Text.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <map>
#include <string>
#include <vector>

// The studio theme's own pieces (Stage.h, Theme::Studio): flat cards, a buyer's avatar, small labelled chips,
// the steps of a sale in the top bar, and the row that lays out one buyer's reasoning.

namespace studio
{

constexpr float kMargin = 24.0f;
constexpr float kTop = ui::kBarHeight + 20.0f;      // where a screen's content starts, under the bar
constexpr float kBottom = 700.0f;

// A flat white card with a hairline edge (the skinned ui::Panel has a shadow and wide insets; rows inside a
// column use this instead).
inline void Card(sa::Backend& b, sa::Vec2 pos, sa::Vec2 size, sa::Color fill = ui::kWhite, sa::Color edge = ui::kRule)
{
    if (!stage::DrawRounded(b, pos, size, fill, edge))
    {
        b.DrawRect({pos.x - 1, pos.y - 1}, {size.x + 2, size.y + 2}, edge);
        b.DrawRect(pos, size, fill);
    }
}

// The same colour for the same buyer every time, from six that read well under white text.
inline sa::Color AvatarColor(const std::string& name)
{
    static const sa::Color kColors[] = {
        {0.310f, 0.275f, 0.898f, 1.0f}, {0.576f, 0.200f, 0.918f, 1.0f}, {0.859f, 0.153f, 0.467f, 1.0f},
        {0.051f, 0.580f, 0.533f, 1.0f}, {0.851f, 0.467f, 0.024f, 1.0f}, {0.008f, 0.518f, 0.780f, 1.0f},
    };
    unsigned hash = 2166136261u;
    for (unsigned char c : name)
        hash = (hash ^ c) * 16777619u;
    return kColors[hash % 6];
}

// A buyer's avatar: a rounded square in their colour with their initial; grey once they have left.
inline void Avatar(sa::Backend& b, sa::Vec2 pos, float size, const std::string& name, bool present = true)
{
    const sa::Color color = present ? AvatarColor(name) : ui::kBorder;
    Card(b, pos, {size, size}, color, color);
    const std::string initial = name.empty() ? "?" : name.substr(0, 1);
    const float scale = size / 20.0f;
    sa::DrawText(b, {pos.x + (size - sa::TextWidth(initial, scale)) / 2, pos.y + (size - sa::kGlyphSize * scale) / 2},
                 initial, scale, ui::kWhite);
}

// A small rounded label; returns its width.
inline float Chip(sa::Backend& b, sa::Vec2 pos, const std::string& text, sa::Color ink, sa::Color wash,
                  float scale = 1.3f)
{
    const float w = sa::TextWidth(text, scale) + 16, h = sa::kGlyphSize * scale + 10;
    Card(b, pos, {w, h}, wash, wash);
    sa::DrawText(b, {pos.x + 8, pos.y + 5}, text, scale, ink);
    return w;
}

// The four steps of a sale at the right of the top bar, the current one in ink on a wash.
inline void Steps(sa::Backend& b, int current)
{
    static const char* const kSteps[] = {"Draw", "Identify", "Negotiate", "Close"};
    constexpr float kScale = 1.4f, kGap = 10.0f;
    float width = 0;
    for (const char* step : kSteps)
        width += sa::TextWidth(std::string("0  ") + step, kScale) + 20 + kGap;
    float x = 1280.0f - kMargin - width + kGap;
    const float y = (ui::kBarHeight - (sa::kGlyphSize * kScale + 10)) / 2;
    for (int i = 0; i < 4; ++i)
    {
        const std::string label = std::to_string(i + 1) + "  " + kSteps[i];
        const bool now = i == current;
        x += Chip(b, {x, y}, label, now ? ui::kAccent : i < current ? ui::kInk : ui::kMuted,
                  now ? ui::kAccentWash : ui::kWash, kScale) + kGap;
    }
}

// What a buyer row shows besides the server's state: the offers so far, oldest first, their latest line, and
// whether they said it in the last exchange (an older line is shown as such, so it is never read as the
// reason for the latest move).
struct BuyerTrail
{
    std::vector<double> offers;
    std::string said;
    bool fresh = false;
};

// One buyer's reasoning in a row: who they are and what they care about on the left, their offer and how the
// last answer moved it on the right, the offers so far as a small step chart, and underneath the reason in
// their own words. `asking` marks the buyer whose question is open; `hovered` the row under the mouse.
inline void BuyerRow(sa::Backend& b, sa::Vec2 pos, sa::Vec2 size, const nlohmann::json& buyer, const BuyerTrail& trail,
                     bool asking, bool hovered)
{
    const std::string name = buyer["name"];
    const bool present = buyer["present"].get<bool>();
    const std::string mood = buyer.value("mood", "idle");
    const sa::Color ink = present ? ui::kInk : ui::kMuted;
    Card(b, pos, size, asking ? ui::kAccentWash : hovered ? ui::kWash : ui::kWhite, asking ? ui::kAccent : ui::kRule);

    constexpr float kPad = 16.0f, kAvatar = 40.0f, kRight = 206.0f;
    Avatar(b, {pos.x + kPad, pos.y + kPad}, kAvatar, name, present);
    const float textX = pos.x + kPad + kAvatar + 12;
    const float textW = size.x - (textX - pos.x) - kRight - kPad;
    sa::DrawText(b, {textX, pos.y + 13}, name, 2.0f, ink);
    float chipX = textX + sa::TextWidth(name, 2.0f) + 10;
    if (const std::string model = ModelLabel(buyer); !model.empty())
        chipX += Chip(b, {chipX, pos.y + 13}, model, ui::kMuted, ui::kWash, 1.2f) + 6;
    if (mood == "won")
        Chip(b, {chipX, pos.y + 13}, "Bought it", ui::kGood, ui::kGoodWash, 1.2f);
    else if (!present)
        Chip(b, {chipX, pos.y + 13}, "Walked away", ui::kMuted, ui::kWash, 1.2f);
    else if (asking)
        Chip(b, {chipX, pos.y + 13}, "Asking now", ui::kAccent, ui::kWhite, 1.2f);

    std::string persona = buyer.value("persona", "");
    if (const size_t who = persona.find(", who "); who != std::string::npos)
        persona = persona.substr(who + 6);
    if (!persona.empty())
        persona[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(persona[0])));
    float y = pos.y + 38;
    for (const std::string& line : WrapLines(persona, textW, 1, 1.4f))
        sa::DrawText(b, {textX, y}, line, 1.4f, ui::kMuted);
    y += sa::LineHeight(1.4f);
    std::string cares;
    for (const auto& t : buyer.value("traits", nlohmann::json::array()))
        cares += (cares.empty() ? "Cares about: " : ", ") + t.get<std::string>();
    for (const std::string& line : WrapLines(cares, textW, 1, 1.3f))
        sa::DrawText(b, {textX, y}, line, 1.3f, ui::kMuted);

    // The offer, right-aligned, with the last move under it and the offers so far as a step chart.
    const float right = pos.x + size.x - kPad;
    const std::string offer = !buyer["offer"].is_null() ? Money(buyer["offer"].get<double>()) : std::string("-");
    sa::DrawText(b, {right - sa::TextWidth(offer, 3.0f), pos.y + 12}, offer, 3.0f, ink);
    const nlohmann::json moved = buyer.value("change", nlohmann::json());
    const double amount = moved.is_object() ? moved.value("amount", 0.0) : 0.0;
    if (present && amount >= 0.5)
    {
        const std::string text = "+" + Money(amount, false);
        Chip(b, {right - sa::TextWidth(text, 1.3f) - 16, pos.y + 44}, text, ui::kGood, ui::kGoodWash);
    }
    else if (present && amount <= -0.5)
    {
        const std::string text = "-" + Money(-amount, false);
        Chip(b, {right - sa::TextWidth(text, 1.3f) - 16, pos.y + 44}, text, ui::kBad, ui::kBadWash);
    }
    else if (present && trail.offers.size() > 1)
        sa::DrawText(b, {right - sa::TextWidth("no change", 1.3f), pos.y + 49}, "no change", 1.3f, ui::kMuted);
    if (trail.offers.size() > 1)
    {
        const auto [low, high] = std::minmax_element(trail.offers.begin(), trail.offers.end());
        const float chartW = 96.0f, chartH = 14.0f, chartX = right - chartW - 86, chartY = pos.y + 48;
        const double span = std::max(1.0, *high - *low);
        const float step = chartW / static_cast<float>(trail.offers.size() - 1);
        sa::Vec2 last{};
        for (size_t i = 0; i < trail.offers.size(); ++i)
        {
            const sa::Vec2 p{chartX + step * static_cast<float>(i),
                             chartY + chartH - static_cast<float>((trail.offers[i] - *low) / span) * chartH};
            if (i > 0)
                b.DrawLine(last, p, 2.0f, present ? ui::kAccent : ui::kBorder);
            last = p;
        }
        b.DrawRect({last.x - 2.5f, last.y - 2.5f}, {5, 5}, present ? ui::kAccent : ui::kBorder);
    }

    // The reason: what moved them (the engine's short label, when there is one) and what they said.
    const float reasonY = pos.y + 80;
    const size_t lines = static_cast<size_t>(std::max(1.0f, (size.y - 84) / sa::LineHeight(1.4f)));
    const bool liked = moved.is_object() && moved.value("liked", false);
    const sa::Color bar = amount >= 0.5 ? ui::kGood : amount <= -0.5 || !present ? ui::kBad : ui::kBorder;
    b.DrawRect({pos.x + kPad, reasonY}, {3, static_cast<float>(lines) * sa::LineHeight(1.4f) - 4}, bar);
    float reasonX = pos.x + kPad + 12;
    if (moved.is_object() && moved.contains("reaction"))
        reasonX += Chip(b, {reasonX, reasonY - 3}, (liked ? "+ " : "- ") + moved["reaction"].get<std::string>(),
                        liked ? ui::kGood : ui::kBad, liked ? ui::kGoodWash : ui::kBadWash, 1.2f) + 8;
    const std::string said = trail.said.empty() ? std::string("Has not said anything yet.")
                             : trail.fresh      ? "\"" + trail.said + "\""
                                                : "Said nothing this time. Earlier: \"" + trail.said + "\"";
    float lineY = reasonY;
    bool first = true;
    for (const std::string& line : WrapLines(said, right - reasonX, lines, 1.4f))
    {
        sa::DrawText(b, {first ? reasonX : pos.x + kPad + 12, lineY}, line, 1.4f, trail.fresh ? ink : ui::kMuted);
        lineY += sa::LineHeight(1.4f);
        first = false;
    }
}

} // namespace studio
