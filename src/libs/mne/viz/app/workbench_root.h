//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     workbench_root.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    WorkbenchRoot: the root client of an application window: its WorkbenchShell and, for hosts without
 *           native menus, the menu bar drawn as one popup menu below the brand.
 */

#ifndef VIZ_WORKBENCH_ROOT_H
#define VIZ_WORKBENCH_ROOT_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/viz/figures/text_metrics.h>
#include <mne/viz/figures/theme.h>
#include <mne/viz/host/render_surface.h>
#include <mne/viz/viz_global.h>
#include <mne/viz/workbench/popup_menu.h>
#include <mne/viz/workbench/surface_compositor.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

//=============================================================================================================
// DEFINE NAMESPACE mne::viz
//=============================================================================================================

namespace mne::viz
{

class WorkbenchShell;

//=============================================================================================================
/**
 * @brief The root client of an application window: draws its WorkbenchShell and, where the host has no native
 * menus, opens the menu bar as one drawn menu when the brand in the top bar is clicked (every top-level menu a
 * heading with its entries below). Remembers whether the last frame had damage, for the frame statistics.
 *
 * @since 3.0.0
 */
class VIZSHARED_EXPORT WorkbenchRoot : public RenderSurfaceClient
{
public:
    /**
     * @brief What the root asks its window for.
     *
     * @since 3.0.0
     */
    struct Callbacks
    {
        std::function<std::vector<MenuItemDescription>()> menus;    /**< The menu bar. */
        std::function<void(const std::string& command)> trigger;    /**< Runs a chosen menu entry. */
        std::function<void(const RenderSurfaceSize& size)> resized; /**< The host gave the root a new size. */
    };

    //=========================================================================================================
    /**
     * @param[in] shell     The shell it draws; it outlives the root.
     * @param[in] callbacks What it asks its window for.
     *
     * @since 3.0.0
     */
    WorkbenchRoot(WorkbenchShell& shell, Callbacks callbacks);

    ~WorkbenchRoot() override;

    WorkbenchRoot(const WorkbenchRoot&) = delete;
    WorkbenchRoot& operator=(const WorkbenchRoot&) = delete;
    WorkbenchRoot(WorkbenchRoot&&) = delete;
    WorkbenchRoot& operator=(WorkbenchRoot&&) = delete;

    //=========================================================================================================
    /**
     * @param[in] drawn     Whether a click on the brand opens the drawn menu bar (hosts without native menus).
     *
     * @since 3.0.0
     */
    void set_drawn_menus(bool drawn);

    /** @return Whether the last frame had no damage. @since 3.0.0 */
    [[nodiscard]] bool unchanged() const
    {
        return m_unchanged;
    }

    /** Opens the drawn menu bar below the brand. @since 3.0.0 */
    void open_menu();

    /** @return Whether the drawn menu bar is open. @since 3.0.0 */
    [[nodiscard]] bool menu_open() const
    {
        return m_menu.is_open();
    }

    void attach(RenderSurface* surface) override;
    void resize(const RenderSurfaceSize& size) override;
    bool handle_pointer(const PointerEvent& event) override;
    bool handle_wheel(const WheelEvent& event) override;
    bool handle_key(const KeyEvent& event) override;
    bool handle_text_editing(const TextEditingEvent& event) override;
    bool tick(std::int64_t now_ms) override;
    void set_text_metrics(const TextMetrics* metrics) override;
    std::string tooltip(double x, double y) const override;
    GPUFrame frame(const GPUFrameTarget& target) override;
    const GPUResources& resources() const override;

private:
    [[nodiscard]] Rect brand_rect() const;
    void request();

    WorkbenchShell& m_shell;
    Callbacks m_callbacks;
    EmbeddedSurface m_embedded;
    SurfaceCompositor m_compositor;
    PopupMenu m_menu;
    ApproximateTextMetrics m_approximate;
    const TextMetrics* m_metrics = &m_approximate;
    double m_width = 0.0;
    double m_height = 0.0;
    std::uint64_t m_revision = 1;
    bool m_drawnMenus = true;
    bool m_unchanged = false;
};

} // namespace mne::viz

#endif // VIZ_WORKBENCH_ROOT_H
