# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_engine_inference_stream LANGUAGES CXX)

set(SOURCES test_engine_inference_stream.cpp)

add_executable(${PROJECT_NAME} ${SOURCES})

target_link_libraries(${PROJECT_NAME} PRIVATE
 mne_engine mne_ml mne_acq mne_base Eigen3::Eigen)

# The ONNX models of data/ run when ONNX Runtime is built (defines MNE_USE_ONNXRUNTIME)
if(TARGET mne_ml_onnx)
  target_link_libraries(${PROJECT_NAME} PRIVATE mne_acq
 mne_base
 mne_connectivity
 mne_core
 mne_dsp
 mne_engine
 mne_fs
 mne_fwd
 mne_inv
 mne_io
 mne_ml
 mne_ml_onnx
 mne_mna
 mne_mri
 mne_network
 mne_pybridge)
endif()
target_compile_definitions(${PROJECT_NAME} PRIVATE MNE_INFERENCE_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")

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
