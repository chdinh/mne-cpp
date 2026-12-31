//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     command_history.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    CommandHistory: the undo and redo stacks of an application.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "command_history.h"

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <algorithm>
#include <utility>

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;
using namespace mne::viz;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

CommandHistory::CommandHistory(std::size_t limit)
: m_limit(std::max<std::size_t>(limit, 1))
{
}

//=============================================================================================================

void CommandHistory::push(UndoableChange change)
{
    {
        const std::lock_guard lock(m_mutex);
        m_undo.push_back(std::move(change));
        m_redo.clear();
        while (m_undo.size() > m_limit) {
            m_undo.pop_front();
        }
    }
    changed();
}

//=============================================================================================================

void CommandHistory::push_checked(std::string command, std::string label, CheckedAction undo, CheckedAction redo)
{
    // Keep the existing UndoableChange layout. Both the wrapping and target lookup take place here
    // inside mne_viz, so application code never needs to know how the checked actions are stored.
    push(UndoableChange{std::move(command), std::move(label), std::move(undo), std::move(redo)});
}

//=============================================================================================================

std::optional<std::string> CommandHistory::undo()
{
    std::string ignored;
    return try_undo(ignored);
}

//=============================================================================================================

std::optional<std::string> CommandHistory::redo()
{
    std::string ignored;
    return try_redo(ignored);
}

//=============================================================================================================

std::optional<std::string> CommandHistory::try_undo(std::string& reason)
{
    return apply(true, reason);
}

//=============================================================================================================

std::optional<std::string> CommandHistory::try_redo(std::string& reason)
{
    return apply(false, reason);
}

//=============================================================================================================

std::optional<std::string> CommandHistory::apply(bool undoing, std::string& reason)
{
    reason.clear();
    UndoableChange change;
    {
        const std::lock_guard lock(m_mutex);
        const auto take = [&change](auto& stack) {
            if (stack.empty()) {
                return false;
            }
            change = std::move(stack.back());
            stack.pop_back();
            return true;
        };
        if (!(undoing ? take(m_undo) : take(m_redo))) {
            return std::nullopt;
        }
    }
    // The change runs outside the lock: it may ask the history, e.g. through the registry.
    auto& action = undoing ? change.undo : change.redo;
    if (const auto* checked = action.target<CheckedAction>()) {
        if (auto result = (*checked)(); !result) {
            reason = result.error().empty() ? "The document no longer permits this change." : std::move(result.error());
        }
    } else if (action) {
        action();
    }
    std::string label = change.label;
    {
        const std::lock_guard lock(m_mutex);
        // Roll a refusal back onto the same stack. No notification or change of label is due.
        const bool toRedo = reason.empty() ? undoing : !undoing;
        if (toRedo) {
            m_redo.push_back(std::move(change));
        } else {
            m_undo.push_back(std::move(change));
        }
    }
    if (!reason.empty()) {
        return std::nullopt;
    }
    changed();
    return label;
}

//=============================================================================================================

void CommandHistory::clear()
{
    {
        const std::lock_guard lock(m_mutex);
        m_undo.clear();
        m_redo.clear();
    }
    changed();
}

//=============================================================================================================

bool CommandHistory::can_undo() const
{
    const std::lock_guard lock(m_mutex);
    return !m_undo.empty();
}

//=============================================================================================================

bool CommandHistory::can_redo() const
{
    const std::lock_guard lock(m_mutex);
    return !m_redo.empty();
}

//=============================================================================================================

std::string CommandHistory::undo_label() const
{
    const std::lock_guard lock(m_mutex);
    return m_undo.empty() ? std::string() : m_undo.back().label;
}

//=============================================================================================================

std::string CommandHistory::redo_label() const
{
    const std::lock_guard lock(m_mutex);
    return m_redo.empty() ? std::string() : m_redo.back().label;
}

//=============================================================================================================

JSONObject CommandHistory::to_json() const
{
    const std::lock_guard lock(m_mutex);
    JSONArray undo;
    for (auto it = m_undo.rbegin(); it != m_undo.rend(); ++it) {
        undo.append(it->label);
    }
    JSONArray redo;
    for (auto it = m_redo.rbegin(); it != m_redo.rend(); ++it) {
        redo.append(it->label);
    }
    return JSONObject{{"undo", undo}, {"redo", redo}};
}

//=============================================================================================================

void CommandHistory::set_listener(std::function<void()> listener)
{
    const std::lock_guard lock(m_mutex);
    m_listener = std::move(listener);
}

//=============================================================================================================

void CommandHistory::changed()
{
    std::function<void()> listener;
    {
        const std::lock_guard lock(m_mutex);
        listener = m_listener;
    }
    if (listener) {
        listener();
    }
}
