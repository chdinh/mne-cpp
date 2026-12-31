# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_acq_devices LANGUAGES CXX)

add_executable(${PROJECT_NAME} test_acq_devices.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE mne_acq mne_base mne_network)

# A stand-in for the eego SDK library, loaded by the eego:// driver under test
add_library(eego_sdk_stub SHARED eego_sdk_stub.cpp)
set_target_properties(eego_sdk_stub PROPERTIES PREFIX "" OUTPUT_NAME "eego-SDK-stub")
add_dependencies(${PROJECT_NAME} eego_sdk_stub)
target_compile_definitions(${PROJECT_NAME} PRIVATE EEGO_SDK_STUB="$<TARGET_FILE:eego_sdk_stub>")

# A shuffled, partially enabled Unicorn configuration with explicit dropouts and disconnects
add_library(unicorn_stub SHARED unicorn_stub.cpp)
add_dependencies(${PROJECT_NAME} unicorn_stub)
target_compile_definitions(${PROJECT_NAME} PRIVATE UNICORN_STUB="$<TARGET_FILE:unicorn_stub>")

# Stand-ins for BrainFlow's BoardController library, a supported and an unsupported version
add_library(brainflow_stub SHARED brainflow_stub.cpp)
add_library(brainflow_stub_old SHARED brainflow_stub.cpp)
target_compile_definitions(brainflow_stub_old PRIVATE STUB_VERSION="4.9.2")
add_dependencies(${PROJECT_NAME} brainflow_stub brainflow_stub_old)
target_compile_definitions(${PROJECT_NAME} PRIVATE BRAINFLOW_STUB="$<TARGET_FILE:brainflow_stub>"
                                                   BRAINFLOW_STUB_OLD="$<TARGET_FILE:brainflow_stub_old>"
                                                   BRAINFLOW_STREAM_SCRIPT="${CMAKE_CURRENT_SOURCE_DIR}/brainflow_stream.py")

set_target_properties(${PROJECT_NAME} PROPERTIES WIN32_EXECUTABLE FALSE MACOSX_BUNDLE FALSE)

mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 120)

add_executable(test_acq_board_shim test_acq_board_shim.cpp)
target_link_libraries(test_acq_board_shim PRIVATE mne_acq mne_base)
set_target_properties(test_acq_board_shim PROPERTIES WIN32_EXECUTABLE FALSE MACOSX_BUNDLE FALSE)
mne_add_test(test_acq_board_shim LABELS integration TIMEOUT 90)
