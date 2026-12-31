# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# One implementation of the gateway for mne_mcp and mne mcp. Its manifest mne_mcp.json (the
# applications and the command-line tools it serves) is generated next to it by src/tools/CMakeLists.txt.
cmake_minimum_required(VERSION 3.14)
project(mne_mcp LANGUAGES CXX)

add_library(mne_mcp_objects OBJECT
    main.cpp
    applications.cpp
    applications.h
    cli_tools.cpp
    cli_tools.h
    data.cpp
    data.h
    instance_hub.cpp
    instance_hub.h
    mcp_server.cpp
    mcp_server.h
    tool_catalog.cpp
    tool_catalog.h
)

target_link_libraries(mne_mcp_objects PUBLIC mne_engine mne_base mne_core mne_io mne_math)
# The general consumer precompiler skips object targets.
if(MNE_PRECOMPILED_HEADERS)
    target_precompile_headers(mne_mcp_objects PRIVATE <mne/base/base.h> <mne/engine/engine.h>)
endif()

add_executable(mne_mcp entry.cpp)
target_link_libraries(mne_mcp PRIVATE mne_mcp_objects)

set_target_properties(${PROJECT_NAME} PROPERTIES
    MACOSX_BUNDLE FALSE
    WIN32_EXECUTABLE FALSE
)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(mne_mcp_objects PUBLIC STATICBUILD)
endif()

install(TARGETS ${PROJECT_NAME}
    RUNTIME DESTINATION bin COMPONENT applications
    LIBRARY DESTINATION lib COMPONENT applications
)
