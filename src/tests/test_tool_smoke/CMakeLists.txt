# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# Smoke test of every command-line tool, with or without Qt: --help and --version exit 0 and name the tool and the
# release, and --describe-json prints a valid description (T15.1), checked in depth by
# scripts/validate_tool_descriptions.py where Python 3 is installed. It needs neither Qt nor a test framework, so it is
# the tool test of the Qt-free build; with Qt, test_tool_exit_codes checks the full command-line contract as well.

cmake_minimum_required(VERSION 3.19)
project(test_tool_smoke LANGUAGES NONE)

get_property(tool_targets GLOBAL PROPERTY MNE_CLI_TOOL_TARGETS)

# One line per tool, "<name>|<path>", with the path of the configuration that runs
set(tool_lines "")
foreach(tool_target IN LISTS tool_targets)
    get_target_property(tool_name ${tool_target} OUTPUT_NAME)
    if(NOT tool_name)
        set(tool_name ${tool_target})
    endif()
    string(APPEND tool_lines "${tool_name}|$<TARGET_FILE:${tool_target}>\n")
endforeach()
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/tools_$<CONFIG>.txt" CONTENT "${tool_lines}")

# Where Python 3 is installed, scripts/validate_tool_descriptions.py validates the descriptions in depth
find_program(MNE_TOOL_SMOKE_PYTHON NAMES python3 python)
set(validator_args "")
if(MNE_TOOL_SMOKE_PYTHON)
    cmake_path(SET validator NORMALIZE "${CMAKE_CURRENT_SOURCE_DIR}/../../../scripts/validate_tool_descriptions.py")
    set(validator_args "-DPYTHON=${MNE_TOOL_SMOKE_PYTHON}" "-DVALIDATOR=${validator}")
endif()

mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 300
    COMMAND "${CMAKE_COMMAND}"
            "-DTOOL_LIST=${CMAKE_CURRENT_BINARY_DIR}/tools_$<CONFIG>.txt"
            "-DVERSION=${MNE_CPP_VERSION}"
            ${validator_args}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/run_tool_smoke.cmake"
)
# A configuration without tools (BUILD_TOOLS=OFF, WASM) has nothing to run
set_property(TEST ${PROJECT_NAME} PROPERTY SKIP_REGULAR_EXPRESSION "MNE_TEST_SKIPPED:")
