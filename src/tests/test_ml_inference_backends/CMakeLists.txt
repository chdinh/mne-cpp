# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_ml_inference_backends LANGUAGES CXX)

# The backend descriptions, the variant chooser and one model through every registered backend, without Qt
add_executable(${PROJECT_NAME} test_ml_inference_backends.cpp)

target_link_libraries(${PROJECT_NAME} PRIVATE
  mne_ml
  mne_base
)

# ONNX Runtime runs data/linear.onnx when it is built (defines MNE_USE_ONNXRUNTIME)
if(TARGET mne_ml_onnx)
  target_link_libraries(${PROJECT_NAME} PRIVATE mne_ml_onnx)
endif()
target_compile_definitions(${PROJECT_NAME} PRIVATE MNE_ML_BACKENDS_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")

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
