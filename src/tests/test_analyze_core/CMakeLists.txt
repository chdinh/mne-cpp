# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

# Qt-free: the core of MNE Analyze - file kinds, the File contents tile against MNE-Python, MNA projects, the MRI planes,
# the session and the analyze.* commands with undo and redo, the dSPM of the sample data against MNE-Python
cmake_minimum_required(VERSION 3.14)
project(test_analyze_core LANGUAGES CXX)

enable_testing()

# Exercise the decoding jobs on compact synthetic EEG without requiring sample recordings or a display.
mne_add_test(test_analyze_decoding LABELS integration parity TIMEOUT 60 REQUIRES_TARGETS mne_analyze_core)
if(NOT MNE_TEST_SKIPPED)
    add_executable(test_analyze_decoding test_analyze_decoding.cpp)
    target_link_libraries(test_analyze_decoding PRIVATE mne_analyze_core)
    target_compile_definitions(test_analyze_decoding PRIVATE DECODING_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../workflows/mne-analyze")
    if(NOT BUILD_SHARED_LIBS)
        target_compile_definitions(test_analyze_decoding PRIVATE STATICBUILD)
    endif()
endif()

mne_add_test(${PROJECT_NAME}
    LABELS integration parity
    TIMEOUT 845
    REQUIRES_TARGETS mne_analyze_core
    REQUIRES_DATA
        mne-cpp-test-data/MEG/sample/sample_audvis_trunc_raw.fif
        mne-cpp-test-data/MEG/sample/sample_audvis-ave.fif
        mne-cpp-test-data/subjects/sample/surf/lh.white
        mne-cpp-test-data/Result/parity/compute_raw_inverse/ref-lh.stc
        MNE-sample-data/MEG/sample/sample_audvis-ave.fif
        MNE-sample-data/MEG/sample/sample_audvis-meg-oct-6-meg-inv.fif
        MNE-sample-data/MEG/sample/sample_audvis_raw-trans.fif
        MNE-sample-data/MEG/sample/sample_audvis_raw.fif
        MNE-sample-data/MEG/sample/sample_audvis-meg-lh.stc
        MNE-sample-data/MEG/sample/sample_audvis-meg-eeg-oct-6-fwd.fif
        MNE-sample-data/MEG/sample/sample_audvis-meg-eeg-oct-6-meg-eeg-inv.fif
        MNE-sample-data/MEG/sample/sample_audvis-cov.fif
        MNE-sample-data/subjects/sample/label/lh.aparc.annot
        MNE-sample-data/MEG/sample/fsaverage_audvis-meg-lh.stc
        MNE-sample-data/subjects/fsaverage/surf/lh.white
        MNE-sample-data/subjects/sample/surf/lh.pial
        MNE-sample-data/subjects/sample/surf/lh.seghead
        MNE-sample-data/subjects/sample/mri/T1.mgz
        MNE-sample-data/subjects/sample/mri/orig.mgz
        MNE-sample-data/subjects/sample/mri/transforms/talairach.xfm)
if(MNE_TEST_SKIPPED)
    return()
endif()

add_executable(${PROJECT_NAME} test_analyze_core.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE mne_analyze_core mne_math)
target_compile_definitions(${PROJECT_NAME} PRIVATE DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")

set_target_properties(${PROJECT_NAME} PROPERTIES
  WIN32_EXECUTABLE FALSE
  MACOSX_BUNDLE FALSE
)

if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()
