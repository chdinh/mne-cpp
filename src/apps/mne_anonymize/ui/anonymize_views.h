//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     anonymize_views.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    The views of MNE Anonymize, drawn by mne_viz: the fields of a file before and after, the opened files and
 *           the log.
 */

#ifndef MNE_ANONYMIZE_VIEWS_H
#define MNE_ANONYMIZE_VIEWS_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <anonymize_session.h>

#include <mne/viz/viz.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <functional>
#include <string>
#include <utility>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

//=============================================================================================================
/**
 * @brief The base of the views: the session, the theme and the size of the view, which it fills.
 *
 * @since 3.0.0
 */
class AnonymizeFigure : public viz::SceneFigure
{
public:
    /** @param[in] session  The session; it outlives the figure. */
    explicit AnonymizeFigure(const AnonymizeSession& session);

    /** @param[in] theme    The window's theme. */
    void set_theme(const viz::Theme& theme);

    /** Draws the session again. */
    void refresh();

    viz::Rect bounds() const override;
    bool zoomable() const override;
    void resize(double width, double height) override;

protected:
    /** @param[in] height  Height of what was drawn; a change refits the host. */
    void set_content_height(double height) const;

    const AnonymizeSession& m_session;    /**< The session shown. */
    viz::Theme m_theme;                   /**< The window's theme. */
    double m_width = 600.0;               /**< Width of the view. */
    double m_height = 400.0;              /**< Height of the view. */
    mutable double m_contentHeight = 0.0; /**< Height of what was drawn last, so the host scrolls it. */
};

//=============================================================================================================
/**
 * @brief The fields of the file shown: its name, size, FIFF version, output and state, a warning about MRI data,
 * and the personal information by group, each field as in the file and as written - struck through and replaced, or
 * kept.
 *
 * @since 3.0.0
 */
class AnonymizeFieldsFigure : public AnonymizeFigure
{
public:
    using AnonymizeFigure::AnonymizeFigure;

    void draw(viz::Canvas& canvas, const viz::TextMetrics& metrics, const viz::Font& font) const override;
};

//=============================================================================================================
/**
 * @brief The opened files, each with its state and the fields that change; a click shows a file.
 *
 * @since 3.0.0
 */
class AnonymizeFilesFigure : public AnonymizeFigure
{
public:
    using AnonymizeFigure::AnonymizeFigure;

    /** @param[in] clicked  Called with the id of a file clicked. */
    void set_click_handler(std::function<void(const std::string& id)> clicked);

    void draw(viz::Canvas& canvas, const viz::TextMetrics& metrics, const viz::Font& font) const override;
    bool press(viz::Point point, viz::Modifier modifiers) override;

private:
    std::function<void(const std::string&)> m_clicked;
    mutable std::vector<std::pair<viz::Rect, std::string>> m_rows;
};

//=============================================================================================================
/**
 * @brief The log, newest first, each message with its severity and file.
 *
 * @since 3.0.0
 */
class AnonymizeLogFigure : public AnonymizeFigure
{
public:
    using AnonymizeFigure::AnonymizeFigure;

    void draw(viz::Canvas& canvas, const viz::TextMetrics& metrics, const viz::Font& font) const override;
};

} // namespace mne

#endif // MNE_ANONYMIZE_VIEWS_H
