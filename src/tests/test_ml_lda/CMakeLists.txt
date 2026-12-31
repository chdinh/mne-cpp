# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>

cmake_minimum_required(VERSION 3.14)
project(test_ml_lda LANGUAGES CXX)

add_executable(${PROJECT_NAME} test_ml_lda.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE mne_ml mne_math)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(${PROJECT_NAME} PRIVATE STATICBUILD)
endif()

mne_add_test(${PROJECT_NAME} LABELS unit TIMEOUT 60)

# Local benchmark driven by scripts/ml/benchmark_eeg_retrieval.py. No datasets in the build.
add_executable(bench_eeg_retrieval EXCLUDE_FROM_ALL bench_eeg_retrieval.cpp)
target_link_libraries(bench_eeg_retrieval PRIVATE mne_base mne_math)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(bench_eeg_retrieval PRIVATE STATICBUILD)
endif()
