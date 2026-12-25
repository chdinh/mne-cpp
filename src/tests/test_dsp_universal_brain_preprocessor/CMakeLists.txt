# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# Qt-free: UniversalBrainPreprocessor, Resample::resampleFft, RobustScaler and TransformSet::headToMniTransform on
# synthetic recordings against closed forms; the comparison with the reference processor on the MNE sample data is
# test_dsp_universal_brain_python
cmake_minimum_required(VERSION 3.14)
project(test_dsp_universal_brain_preprocessor LANGUAGES CXX)

add_executable(${PROJECT_NAME} test_dsp_universal_brain_preprocessor.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE
  mne_dsp
  mne_ml
  mne_core
  mne_math
  mne_base
  Eigen3::Eigen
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
