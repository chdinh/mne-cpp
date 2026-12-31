# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# One implementation of the gateway for mne_mcp and mne mcp. Its manifest mne_mcp.json (the
# applications and the command-line tools it serves) is generated next to it by src/tools/CMakeLists.txt.
cmake_minimum_required(VERSION 3.14)
project(mne_mcp LANGUAGES CXX)

add_library(mne_mcp_objects OBJECT
    applications.cpp
    applications.h
    cli_tools.cpp
    cli_tools.h
    data.cpp
    data.h
    events.cpp
    instance_hub.cpp
    instance_hub.h
    mcp_server.cpp
    mcp_server.h
    tool_catalog.cpp
    tool_catalog.h
)

# Serve only reviewed, installed skills. Embed the same normalized bytes so a client cannot redirect a
# resource URI to the filesystem or substitute instructions through a writable data directory.
set(skill_table "")
foreach(skill IN ITEMS mne-auditory-averages mne-auditory-source-report mne-inspect-raw)
    set(skill_input "${CMAKE_CURRENT_SOURCE_DIR}/../../../../resources/skills/${skill}/SKILL.md")
    set(skill_file "${CMAKE_CURRENT_BINARY_DIR}/skills/${skill}/SKILL.md")
    configure_file("${skill_input}" "${skill_file}" @ONLY NEWLINE_STYLE UNIX)
    file(READ "${skill_file}" skill_text)
    if(NOT skill_text MATCHES "^---\nname: ${skill}\ndescription: ([^\n]+)\n---\n")
        message(FATAL_ERROR "Unexpected skill frontmatter in ${skill_input}")
    endif()
    string(APPEND skill_table "    {\"${skill}\", R\"mne(${CMAKE_MATCH_1})mne\", R\"mne(${skill_text})mne\"},\n")
    install(FILES "${skill_file}" DESTINATION "resources/skills/${skill}" COMPONENT applications)
endforeach()
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/mcp_skills.inc" CONTENT "${skill_table}" @ONLY NEWLINE_STYLE UNIX)
# Keep the optional MCP Apps view self-contained. No browser build or network is required to serve it.
configure_file(browser.html "${CMAKE_CURRENT_BINARY_DIR}/mcp_browser.html" COPYONLY)
file(READ "${CMAKE_CURRENT_BINARY_DIR}/mcp_browser.html" browser_html)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/mcp_browser.inc" CONTENT "R\"mne(@browser_html@)mne\"" @ONLY NEWLINE_STYLE UNIX)
target_include_directories(mne_mcp_objects PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>" PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(mne_mcp_objects PUBLIC mne_engine mne_base mne_core mne_io mne_math)
# The general consumer precompiler skips object targets.
if(MNE_PRECOMPILED_HEADERS)
    target_precompile_headers(mne_mcp_objects PRIVATE <mne/base/base.h> <mne/engine/engine.h>)
endif()

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(mne_mcp_objects PUBLIC STATICBUILD)
endif()

if(NOT BUILD_APPLICATIONS OR NOT BUILD_TOOLS)
    return()
endif()

target_sources(mne_mcp_objects PRIVATE main.cpp)
add_executable(mne_mcp entry.cpp)
target_link_libraries(mne_mcp PRIVATE mne_mcp_objects)

set_target_properties(${PROJECT_NAME} PROPERTIES
    MACOSX_BUNDLE FALSE
    WIN32_EXECUTABLE FALSE
)

install(TARGETS ${PROJECT_NAME}
    RUNTIME DESTINATION bin COMPONENT applications
    LIBRARY DESTINATION lib COMPONENT applications
)
