# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# Qt-free: the label time courses (LabelTimeCourse, every mode on the aparc labels) and the morph to fsaverage
# (SourceMorph::computeSurface) of the dSPM of the sample data against mne.extract_label_time_course and
# mne.compute_source_morph (data/results_oracle.json, generated with MNE-Python by data/make_results_oracle.py)
cmake_minimum_required(VERSION 3.14)
project(test_inv_sample_results LANGUAGES CXX)

enable_testing()
mne_add_test(${PROJECT_NAME}
    LABELS integration parity
    TIMEOUT 600
    REQUIRES_DATA
        MNE-sample-data/MEG/sample/sample_audvis-ave.fif
        MNE-sample-data/MEG/sample/sample_audvis-meg-oct-6-meg-inv.fif
        MNE-sample-data/subjects/sample/label/lh.aparc.annot
        MNE-sample-data/subjects/sample/surf/lh.sphere.reg
        MNE-sample-data/subjects/fsaverage/surf/lh.sphere.reg
        MNE-sample-data/subjects/fsaverage/label/lh.aparc.annot)
if(MNE_TEST_SKIPPED)
    return()
endif()

add_executable(${PROJECT_NAME} test_inv_sample_results.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE mne_inv mne_fwd mne_fs mne_io mne_core mne_base Eigen3::Eigen)
target_compile_definitions(${PROJECT_NAME} PRIVATE DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
