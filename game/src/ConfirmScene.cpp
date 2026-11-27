#include "Scenes.h"
#include "Studio.h"
#include "Ui.h"

#include "sa/Text.h"

#include <string>
#include <vector>

namespace
{

// The studio theme's layout: the drawing's card on the left, the guesses in a column beside it.
constexpr float kDrawingW = 560.0f;
constexpr float kGuessX = 624.0f;
constexpr float kGuessW = 520.0f;

class ConfirmScene final : public sa::Scene
{
public:
    explicit ConfirmScene(GameContext& ctx) : ctx_(ctx) {}

    void Update(sa::Engine& engine, double dt) override
    {
        sa::Backend& b = engine.GetBackend();
        ctx_.girl.Update(b, static_cast<float>(dt));
        ctx_.shelter.Update(b, static_cast<float>(dt));
        mouse_.Update(b);
        ++frame_;
        if (b.KeyPressed(sa::Key::Escape))
        {
            engine.Quit();
            return;
        }
        if (waiting_)
        {
            if (auto reply = ctx_.client.Poll())
            {
                waiting_ = false;
                if ((*reply)["type"] == "round_state")
                    engine.SetScene(MakeRoundScene(ctx_, *reply));
                else
                    error_ = ReplyError(ctx_, engine, *reply);
            }
            return;
        }
        const auto buttons = Buttons();
        for (size_t i = 0; i < ctx_.candidates.size(); ++i)
        {
            if (mouse_.Clicked(buttons[i]) || (ctx_.autoplay && i == 0 && frame_ == 45))
            {
                ctx_.client.Send({{"type", "round_start"},
                                  {"session", ctx_.NewSession()},
                                  {"item", ctx_.candidates[i].label},
                                  {"buyers", 4}});
                waiting_ = true;
                error_.clear();
                return;
            }
        }
        if (mouse_.Clicked(buttons.back()))
            engine.SetScene(MakeCanvasScene(ctx_));
    }

    void Render(sa::Engine& engine) override
    {
        sa::Backend& b = engine.GetBackend();
        if (stage::Studio())
        {
            RenderStudio(b);
            return;
        }
        stage::DrawWorld(b);
        stage::DrawOnCloth(b, ctx_.drawing, ui::kInk);
        ctx_.girl.Draw(b);
        ui::Title(b, "Is it one of these?");
        ui::Panel(b, {40, 100}, {440, 500}, ui::kWhite);
        DrawStrokesInBox(b, ctx_.drawing, {40, 100}, {440, 440}, 4.0f, ui::kInk);
        sa::DrawText(b, {60, 560}, "Your drawing", 2.0f, ui::kMuted);
        if (waiting_ || !error_.empty())
            ui::Panel(b, {520, 486}, {720, 64});

        const auto buttons = Buttons();
        for (const auto& button : buttons)
            ui::DrawButton(b, button, mouse_.Position(), 2.5f);
        if (waiting_)
            sa::DrawText(b, {540, 500}, "Calling the buyers over...", 2.0f, ui::kMuted);
        else if (!error_.empty())
            sa::DrawWrapped(b, {540, 500}, error_, 700, 1.5f, ui::kBad);
    }

private:
    // The studio theme: the drawing in a card on the left, the classifier's guesses as a list on the right.
    void RenderStudio(sa::Backend& b) const
    {
        stage::DrawBackdrop(b);
        ui::Title(b, "Identify the drawing");
        studio::Steps(b, 1);
        const sa::Vec2 card{studio::kMargin, studio::kTop};
        ui::Panel(b, card, {kDrawingW, studio::kBottom - studio::kTop + 6});
        sa::DrawText(b, {card.x + 24, card.y + 20}, "Your drawing", 1.4f, ui::kMuted);
        studio::Card(b, {card.x + 24, card.y + 48}, {kDrawingW - 48, 500}, ui::kWash, ui::kRule);
        DrawStrokesInBox(b, ctx_.drawing, {card.x + 44, card.y + 68}, {kDrawingW - 88, 460}, 4.0f, ui::kInk);
        sa::DrawText(b, {kGuessX, studio::kTop + 4}, "What is it?", 2.4f, ui::kInk);
        sa::DrawText(b, {kGuessX, studio::kTop + 40}, "The sketch classifier's three best guesses. Pick the right one.",
                     1.5f, ui::kMuted);
        const auto buttons = Buttons();
        for (const auto& button : buttons)
            ui::DrawButton(b, button, mouse_.Position(), 1.9f);
        const float y = buttons.back().pos.y + buttons.back().size.y + 22;
        if (waiting_)
            sa::DrawText(b, {kGuessX, y}, "Calling the buyers over...", 1.6f, ui::kAccent);
        else if (!error_.empty())
            sa::DrawWrapped(b, {kGuessX, y}, error_, kGuessW, 1.5f, ui::kBad);
    }

    std::vector<ui::Button> Buttons() const
    {
        std::vector<ui::Button> out;
        if (stage::Studio())
        {
            // The likeliest guess is the strong button; the rest, and "none of these", are plain.
            float y = studio::kTop + 84;
            for (const Candidate& c : ctx_.candidates)
            {
                out.push_back({{kGuessX, y}, {kGuessW, 56},
                               c.label + "   " + std::to_string(static_cast<int>(c.prob * 100 + 0.5f)) + "%", !waiting_,
                               out.empty() ? ui::ButtonStyle::Pink : ui::ButtonStyle::Cream});
                y += 68;
            }
            out.push_back({{kGuessX, y + 16}, {kGuessW, 48}, "None of these - draw again", !waiting_,
                           ui::ButtonStyle::Cream});
            return out;
        }
        float y = 120;
        for (const Candidate& c : ctx_.candidates)
        {
            out.push_back({{540, y}, {680, 70},
                           c.label + "  (" + std::to_string(static_cast<int>(c.prob * 100 + 0.5f)) + "%)",
                           !waiting_});
            y += 90;
        }
        out.push_back({{540, y + 20}, {680, 60}, "None of these - draw again", !waiting_});
        return out;
    }

    GameContext& ctx_;
    ui::Mouse mouse_;
    bool waiting_ = false;
    std::string error_;
    int frame_ = 0;
};

} // namespace

std::unique_ptr<sa::Scene> MakeConfirmScene(GameContext& ctx) { return std::make_unique<ConfirmScene>(ctx); }
