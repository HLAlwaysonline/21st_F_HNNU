#include "hmi_menu.hpp"
#include <algorithm>
#include <cmath>
#include <sstream>

namespace hmi
{
namespace
{
const std::vector<int> speed_fields{6, 7, 8, 0, 3, 4};
const std::vector<int> turn_fields{2, 5, 1, 9, 10, 11};
const char* names[] = {"BASE m/s", "TURN MAX m/s", "YAW KP", "L PWM MAX", "R PWM MAX", "YAW KD",
    "SPEED KP", "SPEED KI", "SPEED KD", "YAW HIGH KP", "LOW ERROR px", "HIGH ERROR px"};
const double scales[] = {1000, 1000, 100, 1, 1, 1000, 1, 1, 1, 100, 100, 100};
const double steps[] = {.001, .01, .1, 1, 10, 100};
std::vector<int> core(const cruise::Profile& p)
{
    std::istringstream in(cruise::settings_values(p.control));
    std::vector<int> result(13); // 编辑既有菜单字段时保留上位机设置的视觉比例。
    for (int& value : result) in >> value;
    return result;
}
}
void Menu::refresh()
{
    const auto current = access_.read();
    if (!loaded_ || current.revision != snapshot_.revision)
    {
        if (page_ == Page::Gears) selected_ = static_cast<int>(current.selected - 1);
        if (page_ == Page::Speed || page_ == Page::Turn)
        {
            if (!dirty_ && !editing_)
            { draft_ = current.current; draft_revision_ = current.revision; }
            else status_ = "CHANGED; BACK RELOAD";
        }
        snapshot_ = current;
        loaded_ = true;
    }
}
void Menu::save()
{
    if (const char* error = access_.write(cruise::ProfileAction::Save, snapshot_.selected, draft_revision_, draft_))
        status_ = std::string("SAVE FAILED: ") + error;
    else { dirty_ = false; refresh(); status_ = "SAVED TO GEAR"; draft_revision_ = snapshot_.revision; }
}
void Menu::key(Key key)
{
    refresh();
    if (key == Key::None) return;
    if (key == Key::Back)
    {
        page_ = Page::Home; selected_ = 0; editing_ = confirming_ = dirty_ = false;
        status_ = "DRAFT DISCARDED";
        return;
    }
    const int direction = key == Key::Up ? -1 : 1;
    if (page_ == Page::Home)
    {
        if (confirming_)
        {
            confirming_ = false;
            if (key == Key::Ok && cruise::profile_valid(snapshot_.current) && snapshot_.revision == confirm_revision_)
            { start_(snapshot_.revision); status_ = "START REQUESTED"; }
            else status_ = "START CANCELLED";
        }
        else if (key != Key::Ok) selected_ = (selected_ + direction + 5) % 5;
        else if (selected_ == 0)
        {
            if (cruise::profile_valid(snapshot_.current)) { confirming_ = true; confirm_revision_ = snapshot_.revision; }
            else status_ = "INVALID PARAMETERS";
        }
        else
        {
            page_ = static_cast<Page>(selected_);
            selected_ = page_ == Page::Gears ? static_cast<int>(snapshot_.selected - 1) : 0;
            draft_ = snapshot_.current; draft_revision_ = snapshot_.revision;
            dirty_ = false;
            status_ = "OK SELECT; HOLD BACK";
        }
        return;
    }
    if (page_ == Page::Image) return;
    if (page_ == Page::Gears)
    {
        const int count = static_cast<int>(snapshot_.gears.size());
        if (key != Key::Ok) selected_ = (selected_ + direction + count + 2) % (count + 2);
        else
        {
            const auto action = selected_ < count ? cruise::ProfileAction::Select :
                selected_ == count ? cruise::ProfileAction::Save : cruise::ProfileAction::Add;
            const auto id = action == cruise::ProfileAction::Select ? selected_ + 1 : snapshot_.selected;
            if (const char* error = access_.write(action, id, snapshot_.revision, snapshot_.current))
                status_ = std::string("FAILED: ") + error;
            else { status_ = "SAVED"; refresh(); }
        }
        return;
    }
    const auto& fields = page_ == Page::Speed ? speed_fields : turn_fields;
    const int count = static_cast<int>(fields.size());
    if (editing_)
    {
        if (key == Key::Ok) { editing_ = false; status_ = "DRAFT; SELECT SAVE"; }
        else
        {
            auto values = core(draft_);
            const int field = fields[selected_];
            const int delta = std::max(1L, std::lround(steps[step_] * scales[field]));
            values[field] = std::max(0, std::min(100000, values[field] + (key == Key::Up ? delta : -delta)));
            std::ostringstream out;
            for (int value : values) out << value << ' ';
            std::istringstream input(out.str());
            // 与现有调参入口共用范围及跨字段约束，非法修改不进入草稿。
            auto c = draft_.control;
            c.schedule.enabled = false;
            if (cruise::parse_settings(input, c)) { draft_.control = c; dirty_ = true; }
            else status_ = "VALUE OUT OF RANGE";
        }
    }
    else if (key != Key::Ok) selected_ = (selected_ + direction + count + 2) % (count + 2);
    else if (selected_ < count) { editing_ = true; status_ = "UP +; DOWN -; OK END"; }
    else if (selected_ == count) step_ = (step_ + 1) % 6;
    else save();
}
std::vector<std::string> Menu::lines() const
{
    std::vector<std::string> rows;
    rows.push_back("2K301 GEAR " + std::to_string(snapshot_.selected) + (cruise::selected_matches(snapshot_) ? " SAVED" : " DRAFT"));
    if (page_ == Page::Home)
    {
        if (confirming_) return {rows[0], "START CRUISE?", "OK AGAIN TO START", "UP/DOWN CANCEL"};
        const char* labels[] = {"START", "IMAGE", "GEARS", "SPEED PID", "TURN PD"};
        for (int i = 0; i < 5; ++i) rows.push_back(std::string(i == selected_ ? "> " : "  ") + labels[i]);
    }
    else if (page_ == Page::Image) rows.push_back("IMAGE; HOLD OK BACK");
    else
    {
        std::vector<std::string> items;
        if (page_ == Page::Gears)
        {
            for (std::size_t i = 0; i < snapshot_.gears.size(); ++i)
                items.push_back("GEAR " + std::to_string(i + 1) + (snapshot_.gears[i].calibrated ? " READY" : " UNTUNED"));
            items.push_back("SAVE CURRENT GEAR"); items.push_back("ADD GEAR");
        }
        else
        {
            const auto& fields = page_ == Page::Speed ? speed_fields : turn_fields;
            const auto values = core(draft_);
            for (int field : fields)
            {
                std::ostringstream out; out << names[field] << ' ' << values[field] / scales[field];
                items.push_back(out.str());
            }
            std::ostringstream step; step << "STEP " << steps[step_]; items.push_back(step.str());
            items.push_back("SAVE CURRENT GEAR");
        }
        const int first = std::max(0, selected_ - 5);
        for (int i = first; i < std::min(static_cast<int>(items.size()), first + 7); ++i)
            rows.push_back(std::string(i == selected_ ? editing_ ? "* " : "> " : "  ") + items[i]);
    }
    rows.push_back(status_);
    return rows;
}
}
