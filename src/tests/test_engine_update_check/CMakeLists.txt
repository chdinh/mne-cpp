# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_engine_update_check LANGUAGES CXX)

# Qt-free: the update check against fixture feeds served by an injected fetcher (no network), the channel, pins, the
# daily check at startup, the acquisition lockout, the opt-out and the administrator's policy (T17.3)
add_executable(${PROJECT_NAME} test_engine_update_check.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE
  mne_engine
  mne_base
)
target_compile_definitions(${PROJECT_NAME} PRIVATE FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/fixtures")

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 120)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
