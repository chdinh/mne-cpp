# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_ml_model_store LANGUAGES CXX)

# Qt-free: model manifests and the per-user model store on a local fake bundle (install with resume and SHA-256
# check, licence acceptance only by a person, offline resolution, removal) and the Universal Brain Model's manifest
add_executable(${PROJECT_NAME} test_ml_model_store.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE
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
    TIMEOUT 120)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
