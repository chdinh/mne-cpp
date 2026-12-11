# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# Qt-free: UniversalBrainEncoder in ONNX Runtime on a closed-form stand-in of the exported encoder with the same
# inputs and output (data/make_ubm_test_encoder.py): tokens, their order, the padding of fewer channels and the
# refusals. The encoders of the Universal Brain Model themselves are compared with PyTorch in test_ml_ubm_encoder_python.
cmake_minimum_required(VERSION 3.14)
project(test_ml_ubm_encoder LANGUAGES CXX)

enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS unit
    TIMEOUT 60
    REQUIRES_TARGETS mne_ml_onnx)
if(MNE_TEST_SKIPPED)
    return()
endif()

add_executable(${PROJECT_NAME} test_ml_ubm_encoder.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE
  mne_ml_onnx
  mne_ml
  mne_base
)
target_compile_definitions(${PROJECT_NAME} PRIVATE MNE_UBM_ENCODER_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
