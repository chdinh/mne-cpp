:: SPDX-License-Identifier: BSD-3-Clause
:: Copyright (c) 2026 MNE-CPP Authors
::   Christoph Dinh <christoph.dinh@mne-cpp.org>
::
:: Builds MNE-CPP's Qt-free libraries and installs the SDK profile full (scripts/packaging/install_sdk_profile.cmake).
@echo on

cmake -S . -B build -G Ninja %CMAKE_ARGS% ^
    -DCMAKE_BUILD_TYPE=Release ^
    -DBUILD_SHARED_LIBS=ON ^
    -DMNE_BUILD_QT=OFF ^
    -DCMAKE_DISABLE_FIND_PACKAGE_Qt6=ON ^
    -DBUILD_APPLICATIONS=OFF ^
    -DBUILD_EXAMPLES=OFF ^
    -DBUILD_TESTS=OFF ^
    -DBUILD_VIZ_SDL=OFF ^
    -DUSE_ONNXRUNTIME=OFF ^
    -DMNE_CPP_INSTALL_EIGEN=OFF ^
    -DBINARY_OUTPUT_DIRECTORY="%SRC_DIR%\build\out"
if errorlevel 1 exit 1
cmake --build build --parallel %CPU_COUNT%
if errorlevel 1 exit 1
cmake -DBUILD_DIR=build -DPREFIX="%LIBRARY_PREFIX%" -DPROFILE=full -P scripts\packaging\install_sdk_profile.cmake
if errorlevel 1 exit 1
