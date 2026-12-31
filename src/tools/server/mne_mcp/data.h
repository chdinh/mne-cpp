//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     data.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Session-local raw recordings for the MCP gateway.
 */

//=============================================================================================================
// DEFINES
//=============================================================================================================

#ifndef MNE_MCP_DATA_H
#define MNE_MCP_DATA_H

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include <mne/base/base.h>

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <filesystem>
#include <memory>
#include <vector>

namespace mcpgateway
{

struct MCPCallContext;

/**
 * @brief The mne_data registry and its session-scoped handles. No user application or acquisition state is shared.
 * @since 3.0.0
 */
class MCPData
{
public:
    /** Construct a data session with the operator's explicit read and write roots. */
    MCPData(const std::vector<std::filesystem::path>& readRoots, const std::vector<std::filesystem::path>& writeRoots);
    ~MCPData();

    /** @return The tool generated from the commands of this session. */
    [[nodiscard]] mne::JSONObject tool() const;

    /** @return A CallToolResult, including a structured error for a refused action. */
    [[nodiscard]] mne::JSONObject call(const mne::JSONObject& arguments, const MCPCallContext& context);

private:
    struct State;
    std::unique_ptr<State> m_state;
};

} // namespace mcpgateway

#endif // MNE_MCP_DATA_H
