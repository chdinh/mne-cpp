# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
#
# Included after every project() call under src/libs (CMAKE_PROJECT_INCLUDE): a library mne_<name> exports its
# targets in an export set of its own, installed as lib/cmake/MNE-CPP/mne_<name>Targets.cmake with the component
# mne_<name>_sdk. Its shared library is the install component mne_<name>, its headers, import or static library and
# targets file the component mne_<name>_sdk, so that an SDK profile (scripts/packaging/sdk_profiles.json) installs
# any set of libraries closed under their dependencies and MNE-CPPConfig.cmake finds exactly those.
# WebAssembly builds export nothing (Qt resource targets cannot be exported).

if(NOT WASM AND PROJECT_NAME MATCHES "^mne_")
    set(MNE_CPP_EXPORT_SET EXPORT ${PROJECT_NAME}Targets)
endif()
