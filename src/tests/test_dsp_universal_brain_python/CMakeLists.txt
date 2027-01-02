# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# Qt-free: UniversalBrainPreprocessor on the MNE sample data against the reference processor of the Universal Brain
# Model (universal_brain.load_processor with NeuralSet and MNE-Python, data/ubm_preprocessing_oracle.json): every
# stage, the model inputs of EEG and MEG and the channel positions in MNI305
cmake_minimum_required(VERSION 3.14)
project(test_dsp_universal_brain_python LANGUAGES CXX)

enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS integration parity
    TIMEOUT 600
    REQUIRES_DATA
        MNE-sample-data/MEG/sample/sample_audvis_raw.fif
        MNE-sample-data/MEG/sample/sample_audvis_raw-trans.fif
        MNE-sample-data/subjects/sample/mri/transforms/talairach.xfm
        mne-cpp-test-data/subjects/sample/mri/brain-neuromag/sets/COR.fif)
if(MNE_TEST_SKIPPED)
    return()
endif()

add_executable(${PROJECT_NAME} test_dsp_universal_brain_python.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE
  mne_dsp
  mne_ml
  mne_math
  mne_fwd
  mne_io
  mne_core
  mne_base
  Eigen3::Eigen
)
target_compile_definitions(${PROJECT_NAME} PRIVATE DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
