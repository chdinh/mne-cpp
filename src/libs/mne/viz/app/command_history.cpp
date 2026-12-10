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

std::optional<std::string> CommandHistory::undo()
{
    UndoableChange change;
    {
        const std::lock_guard lock(m_mutex);
        if (m_undo.empty()) {
            return std::nullopt;
        }
        change = std::move(m_undo.back());
        m_undo.pop_back();
    }
    // The change runs outside the lock: it may ask the history, e.g. through the registry
    if (change.undo) {
        change.undo();
    }
    std::string label = change.label;
    {
        const std::lock_guard lock(m_mutex);
        m_redo.push_back(std::move(change));
    }
    changed();
    return label;
}

//=============================================================================================================

std::optional<std::string> CommandHistory::redo()
{
    UndoableChange change;
    {
        const std::lock_guard lock(m_mutex);
        if (m_redo.empty()) {
            return std::nullopt;
        }
        change = std::move(m_redo.back());
        m_redo.pop_back();
    }
    if (change.redo) {
        change.redo();
    }
    std::string label = change.label;
    {
        const std::lock_guard lock(m_mutex);
        m_undo.push_back(std::move(change));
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
