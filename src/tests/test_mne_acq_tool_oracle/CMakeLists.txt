# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_mne_acq_tool_oracle LANGUAGES CXX)

add_executable(${PROJECT_NAME} test_mne_acq_tool_oracle.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE
    mne_base)

target_compile_definitions(${PROJECT_NAME} PRIVATE
    MNE_ACQ_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/data")
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()

set_target_properties(${PROJECT_NAME} PROPERTIES WIN32_EXECUTABLE FALSE MACOSX_BUNDLE FALSE)

if(TARGET mne_acq_tool)
    add_dependencies(${PROJECT_NAME} mne_acq_tool)
endif()

mne_add_test(${PROJECT_NAME}
    LABELS integration parity
    TIMEOUT 120)
