# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# Qt-free: the Universal Brain Model encoder of every size in ONNX Runtime (UniversalBrainEncoder) against PyTorch on
# the MNE sample data, on the reference inputs and on those of UniversalBrainPreprocessor. The ONNX files and the
# PyTorch tokens come from data/make_ubm_encoder_oracle.py in a cache (MNE_CPP_UBM_PARITY_DIR, default
# <build>/ubm_parity); without it the test reports itself skipped.
cmake_minimum_required(VERSION 3.14)
project(test_ml_ubm_encoder_python LANGUAGES CXX)

enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS integration parity
    TIMEOUT 1800
    REQUIRES_TARGETS mne_ml_onnx
    REQUIRES_DATA
        MNE-sample-data/MEG/sample/sample_audvis_raw.fif)
if(MNE_TEST_SKIPPED)
    return()
endif()
set_property(TEST ${PROJECT_NAME} PROPERTY SKIP_REGULAR_EXPRESSION "MNE_TEST_SKIPPED:")

add_executable(${PROJECT_NAME} test_ml_ubm_encoder_python.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE
  mne_ml_onnx
  mne_ml
  mne_math
  mne_dsp
  mne_io
  mne_core
  mne_base
  Eigen3::Eigen
)
target_compile_definitions(${PROJECT_NAME} PRIVATE
  DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
  UBM_PARITY_DIR="${CMAKE_BINARY_DIR}/ubm_parity")

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
