#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
#
# Builds MNE-CPP's Qt-free libraries and installs the SDK profile full (scripts/packaging/install_sdk_profile.cmake).
set -euxo pipefail

osx_args=()
if [[ "${target_platform}" == osx-* ]]; then
    # The deployment target of the recipe (conda_build_config.yaml), not the default of src/CMakeLists.txt
    osx_args=(-DCMAKE_OSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET}")
    # The macOS 26 SDK's <math.h> includes <float.h> for INFINITY and NAN only; with conda-forge's clang and
    # libc++, whose <float.h> is then not read again, <cfloat> would lack DBL_EPSILON and the other macros
    export CXXFLAGS="${CXXFLAGS} -include float.h"
fi

cmake -S . -B build -G Ninja ${CMAKE_ARGS} \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=ON \
    -DMNE_BUILD_QT=OFF \
    -DCMAKE_DISABLE_FIND_PACKAGE_Qt6=ON \
    -DBUILD_APPLICATIONS=OFF \
    -DBUILD_EXAMPLES=OFF \
    -DBUILD_TESTS=OFF \
    -DBUILD_VIZ_SDL=OFF \
    -DUSE_ONNXRUNTIME=OFF \
    -DMNE_CPP_INSTALL_EIGEN=OFF \
    -DBINARY_OUTPUT_DIRECTORY="${SRC_DIR}/build/out" \
    "${osx_args[@]}"
cmake --build build --parallel "${CPU_COUNT}"
cmake -DBUILD_DIR=build -DPREFIX="${PREFIX}" -DPROFILE=full -P scripts/packaging/install_sdk_profile.cmake
