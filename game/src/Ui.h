#pragma once

#include "Stage.h"

#include "sa/Backend.h"
#include "sa/Text.h"

#include <algorithm>
#include <string>

namespace ui
{

// The palette. These start as the market theme's (docs/art.md): warm paper panels, brown ink, pink buttons.
// The studio theme replaces them once, when the art is loaded (UseStudioPalette), before anything is drawn.
inline sa::Color kBackground{0.96f, 0.95f, 0.92f, 1.0f};
inline sa::Color kInk{0.32f, 0.20f, 0.18f, 1.0f};
inline sa::Color kMuted{0.56f, 0.42f, 0.37f, 1.0f};
inline sa::Color kPanel{1.0f, 0.98f, 0.957f, 0.94f};
inline sa::Color kBorder{0.50f, 0.34f, 0.29f, 1.0f};
inline sa::Color kAccent{0.80f, 0.33f, 0.45f, 1.0f};       // the player's lines, the cursor
inline sa::Color kButton{0.93f, 0.56f, 0.64f, 1.0f};
inline sa::Color kButtonHover{0.84f, 0.42f, 0.52f, 1.0f};
inline sa::Color kButtonOff{0.80f, 0.74f, 0.71f, 1.0f};
inline sa::Color kGood{0.16f, 0.52f, 0.30f, 1.0f};
inline sa::Color kBad{0.78f, 0.24f, 0.24f, 1.0f};
inline constexpr sa::Color kWhite{1.0f, 1.0f, 1.0f, 1.0f};
// Studio only: the hairline between rows, the wash behind a number, the tint of a question or a selected row.
inline constexpr sa::Color kRule{0.894f, 0.894f, 0.933f, 1.0f};
inline constexpr sa::Color kWash{0.957f, 0.957f, 0.976f, 1.0f};
inline constexpr sa::Color kAccentWash{0.933f, 0.941f, 1.0f, 1.0f};
inline constexpr sa::Color kGoodWash{0.898f, 0.965f, 0.933f, 1.0f};
inline constexpr sa::Color kBadWash{0.996f, 0.922f, 0.922f, 1.0f};

// The studio theme's colours (scripts/make_studio_art.py draws its art in the same ones): near-black ink on
// white cards, grey secondary text, one indigo accent.
inline void UseStudioPalette()
{
    kBackground = {0.969f, 0.969f, 0.984f, 1.0f};
    kInk = {0.043f, 0.047f, 0.071f, 1.0f};
    kMuted = {0.424f, 0.439f, 0.510f, 1.0f};
    kPanel = {1.0f, 1.0f, 1.0f, 0.98f};
    kBorder = {0.839f, 0.839f, 0.894f, 1.0f};
    kAccent = {0.310f, 0.275f, 0.898f, 1.0f};
    kButton = kAccentWash;
    kButtonHover = {0.878f, 0.890f, 1.0f, 1.0f};
    kButtonOff = {0.941f, 0.941f, 0.961f, 1.0f};
    kGood = {0.020f, 0.588f, 0.412f, 1.0f};
    kBad = {0.863f, 0.149f, 0.149f, 1.0f};
}

enum class ButtonStyle
{
    Pink,
    Cream,
    Green,
};

struct Button
{
    sa::Vec2 pos;
    sa::Vec2 size;
    std::string label;
    bool enabled = true;
    ButtonStyle style = ButtonStyle::Pink;

    bool Contains(sa::Vec2 p) const
    {
        return p.x >= pos.x && p.x <= pos.x + size.x && p.y >= pos.y && p.y <= pos.y + size.y;
    }
};

// Turns "mouse is down" into "mouse was clicked this frame". Call Update once per frame.
class Mouse
{
public:
    void Update(sa::Backend& backend)
    {
        const bool down = backend.MouseDown(sa::MouseButton::Left);
        clicked_ = down && !wasDown_;
        wasDown_ = down;
        position_ = backend.MousePosition();
    }
    bool Clicked(const Button& b) const { return clicked_ && b.enabled && b.Contains(position_); }
    bool JustPressed() const { return clicked_; }
    sa::Vec2 Position() const { return position_; }

private:
    bool wasDown_ = true;   // ignore a click that is still held from the previous scene
    bool clicked_ = false;
    sa::Vec2 position_{};
};

inline void Panel(sa::Backend& b, sa::Vec2 pos, sa::Vec2 size, sa::Color fill = kPanel)
{
    if (stage::DrawUiSkin(b, stage::UiSkin::Panel, pos, size))
        return;
    if (stage::DrawRounded(b, pos, size, fill, kBorder))
        return;
    b.DrawRect({pos.x - 1, pos.y - 1}, {size.x + 2, size.y + 2}, kBorder);
    b.DrawRect(pos, size, fill);
}

// The panel size that holds `content` clear of the frame and flowers, and where content starts in it.
inline sa::Vec2 PanelFit(sa::Backend& b, sa::Vec2 content) { return stage::UiSkinFit(b, stage::UiSkin::Panel, content); }
inline sa::Vec2 PanelInset(sa::Backend& b, sa::Vec2 size)
{
    const auto in = stage::UiSkinInsets(b, stage::UiSkin::Panel, size);
    return {in.left, in.top};
}

// The studio theme's bar across the top of every screen: the product's mark and name, then the screen's title.
constexpr float kBarHeight = 60.0f;
inline void AppBar(sa::Backend& b, const std::string& text)
{
    b.DrawRect({0, 0}, {10000, kBarHeight}, {1.0f, 1.0f, 1.0f, 0.92f});
    b.DrawRect({0, kBarHeight}, {10000, 1}, kRule);
    const sa::Vec2 mark{24, 16};
    if (!stage::DrawRounded(b, mark, {28, 28}, kAccent, kAccent))
        b.DrawRect(mark, {28, 28}, kAccent);
    sa::DrawText(b, {mark.x + 14 - sa::TextWidth("S", 1.8f) / 2, mark.y + 14 - sa::kGlyphSize * 1.8f / 2}, "S", 1.8f,
                 kWhite);
    const float nameX = mark.x + 40, y = (kBarHeight - sa::kGlyphSize * 1.8f) / 2;
    sa::DrawText(b, {nameX, y}, "Sell Anything", 1.8f, kInk);
    const float slash = nameX + sa::TextWidth("Sell Anything", 1.8f) + 12;
    sa::DrawText(b, {slash, y}, "/", 1.8f, kBorder);
    sa::DrawText(b, {slash + 18, y}, text, 1.8f, kMuted);
}

// A screen's title, on a small panel in the top-left corner (the studio theme: in the bar across the top).
inline void Title(sa::Backend& b, const std::string& text)
{
    if (stage::Studio())
    {
        AppBar(b, text);
        return;
    }
    const float scale = 2.5f;
    const float width = std::max(360.0f, sa::TextWidth(text, scale) + 100);
    const float height = 64;
    if (!stage::DrawUiSkin(b, stage::UiSkin::Title, {14, 8}, {width, height}))
        Panel(b, {14, 8}, {width, height});
    sa::DrawText(b, {62, 8 + (height - sa::kGlyphSize * scale) / 2}, text, scale, kInk);
}

inline void DrawButton(sa::Backend& b, const Button& button, sa::Vec2 mouse, float scale = 2.0f)
{
    const bool hovered = button.enabled && button.Contains(mouse);
    const float alpha = !button.enabled ? 0.55f : hovered ? 0.86f : 1.0f;
    const stage::UiSkin skin = button.style == ButtonStyle::Green ? stage::UiSkin::ButtonGreen
                                 : button.style == ButtonStyle::Cream ? stage::UiSkin::ButtonCream
                                                                      : stage::UiSkin::Button;
    if (!stage::DrawUiSkin(b, skin, button.pos, button.size, alpha))
    {
        const sa::Color fill = !button.enabled ? kButtonOff : hovered ? kButtonHover : kButton;
        if (!stage::DrawRounded(b, button.pos, button.size, fill, kButtonHover))
            b.DrawRect(button.pos, button.size, fill);
    }
    const float textHeight = sa::kGlyphSize * scale;
    const float maxWidth = button.size.x - 28;
    std::string label = button.label;
    if (sa::TextWidth(label, scale) > maxWidth)
    {
        while (!label.empty() && sa::TextWidth(label + "...", scale) > maxWidth)
            label.pop_back();
        label += "...";
    }
    const float x = button.pos.x + (button.size.x - sa::TextWidth(label, scale)) / 2;
    sa::DrawText(b, {x, button.pos.y + (button.size.y - textHeight) / 2}, label, scale,
                 button.enabled || stage::UiSkinText(skin).r > 0.9f ? stage::UiSkinText(skin) : kMuted);
}

inline void SpeechPanel(sa::Backend& b, sa::Vec2 pos, sa::Vec2 size, bool question = false)
{
    const sa::Color tint = !question ? kWhite : stage::Studio() ? kAccentWash : sa::Color{0.78f, 0.92f, 0.70f, 1.0f};
    if (!stage::DrawUiSkin(b, stage::UiSkin::Speech, pos, size, 1.0f, tint))
        Panel(b, pos, size);
}

} // namespace ui
