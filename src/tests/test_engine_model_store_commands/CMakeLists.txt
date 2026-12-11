# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_engine_model_store_commands LANGUAGES CXX)

# Qt-free: the model store's commands in the command registry; none accepts a licence (D53)
add_executable(${PROJECT_NAME} test_engine_model_store_commands.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE
  mne_engine
  mne_ml
  mne_base
)

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 60)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
