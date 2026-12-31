//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     command_history.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    CommandHistory: undo and redo of the commands of an application (D49, D50): every undoable command
 *           leaves a change with its inverse, which edit.undo and edit.redo walk.
 */

#ifndef VIZ_COMMAND_HISTORY_H
#define VIZ_COMMAND_HISTORY_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/json.h>
#include <mne/viz/viz_global.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstddef>
#include <deque>
#include <expected>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne::viz
//=============================================================================================================

namespace mne::viz
{

//=============================================================================================================
/**
 * @brief What an undoable command changed: how to take it back and how to make it again.
 *
 * @snippet ex_viz_application/main.cpp application_usage
 *
 * @since 3.0.0
 */
struct UndoableChange
{
    std::string command{};        /**< The id of the command that made it, e.g. "example.frequency". */
    std::string label{};          /**< What it did, for "Undo <label>", e.g. "Set frequency to 10 Hz". */
    std::function<void()> undo{}; /**< Takes the change back. */
    std::function<void()> redo{}; /**< Makes it again after an undo. */
};

//=============================================================================================================
/**
 * @brief The undo and redo stacks of an application. A new change clears what could be redone; the oldest change
 * goes when the history is full. Queries are thread-safe (the registry evaluates whether edit.undo applies from the
 * control channel's threads); undo() and redo() run the changes on the caller's thread, the application's.
 *
 * @snippet ex_viz_application/main.cpp frame_usage
 *
 * @since 3.0.0
 */
class VIZSHARED_EXPORT CommandHistory
{
public:
    //=========================================================================================================
    /**
     * @param[in] limit     The number of changes kept; at least 1.
     *
     * @since 3.0.0
     */
    explicit CommandHistory(std::size_t limit = 100);

    CommandHistory(const CommandHistory&) = delete;
    CommandHistory& operator=(const CommandHistory&) = delete;
    CommandHistory(CommandHistory&&) = delete;
    CommandHistory& operator=(CommandHistory&&) = delete;

    //=========================================================================================================
    /**
     * Records a change that was just made; what could be redone is dropped.
     *
     * @param[in] change    The change with its inverse.
     *
     * @since 3.0.0
     */
    void push(UndoableChange change);

    /** An action that either applies in full or leaves the document unchanged and explains why. @since 3.0.0 */
    using CheckedAction = std::function<std::expected<void, std::string>()>;

    /**
     * Records a change whose actions can be refused, e.g. when a required file has been replaced.
     * Returning an error leaves the change on its original stack for retry. The actions run on the
     * application's thread and must not edit the history themselves.
     * @param[in] command Registry id of the command that made the change.
     * @param[in] label Description shown in the undo and redo controls.
     * @param[in] undo Restore the preceding state or explain why it cannot be restored.
     * @param[in] redo Reapply the change or explain why it cannot be applied.
     * @since 3.0.0
     */
    void push_checked(std::string command, std::string label, CheckedAction undo, CheckedAction redo);

    /** Try to undo the next change without advancing past a refusal.
     * @param[out] reason Explanation on refusal, empty on success or when the stack is empty.
     * @return Label of the applied change, or no value when nothing changed.
     * @since 3.0.0
     */
    std::optional<std::string> try_undo(std::string& reason);

    /** Try to redo the next change without advancing past a refusal.
     * @param[out] reason Explanation on refusal, empty on success or when the stack is empty.
     * @return Label of the applied change, or no value when nothing changed.
     * @since 3.0.0
     */
    std::optional<std::string> try_redo(std::string& reason);

    //=========================================================================================================
    /**
     * Takes the last change back.
     *
     * @return Its label, or nothing if refused or there is nothing to undo.
     *
     * @since 3.0.0
     */
    std::optional<std::string> undo();

    //=========================================================================================================
    /**
     * Makes the last undone change again.
     *
     * @return Its label, or nothing if refused or there is nothing to redo.
     *
     * @since 3.0.0
     */
    std::optional<std::string> redo();

    /** Forgets every change, e.g. when a new document is opened. @since 3.0.0 */
    void clear();

    /** @return Whether there is a change to undo. @since 3.0.0 */
    [[nodiscard]] bool can_undo() const;

    /** @return Whether there is a change to redo. @since 3.0.0 */
    [[nodiscard]] bool can_redo() const;

    /** @return The label of the change undo() takes back; empty if none. @since 3.0.0 */
    [[nodiscard]] std::string undo_label() const;

    /** @return The label of the change redo() makes again; empty if none. @since 3.0.0 */
    [[nodiscard]] std::string redo_label() const;

    /** @return {"undo": [labels, last first], "redo": [labels, next first]}. @since 3.0.0 */
    [[nodiscard]] JSONObject to_json() const;

    //=========================================================================================================
    /**
     * @param[in] listener  Called after every push, undo, redo and clear; empty for none.
     *
     * @since 3.0.0
     */
    void set_listener(std::function<void()> listener);

private:
    std::optional<std::string> apply(bool undoing, std::string& reason);
    void changed();

    mutable std::mutex m_mutex;
    std::deque<UndoableChange> m_undo;
    std::vector<UndoableChange> m_redo;
    std::size_t m_limit;
    std::function<void()> m_listener;
};

} // namespace mne::viz

#endif // VIZ_COMMAND_HISTORY_H
