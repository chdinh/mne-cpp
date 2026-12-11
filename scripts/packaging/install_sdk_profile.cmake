# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
#
# Installs an SDK profile (scripts/packaging/sdk_profiles.json) from a configured and built MNE-CPP tree:
#
#   cmake -DBUILD_DIR=<build> -DPREFIX=<prefix> -DPROFILE=<core|acquisition|neuro|signal|full>
#         [-DCONFIG=<Release|Debug|...>] [-DDEVELOPMENT_ONLY=ON] -P scripts/packaging/install_sdk_profile.cmake
#
# A profile is the install component sdk (MNE-CPPConfig.cmake, the version file and Eigen), the components
# mne_<library> (shared library) and mne_<library>_sdk (headers, import or static library, targets file) of each
# of its libraries, and the further components it lists. DEVELOPMENT_ONLY installs the *_sdk components and sdk
# only, for trees whose shared libraries are deployed by other means (scripts/deploy). A library that is not
# optional must have been built: the install fails otherwise.

cmake_minimum_required(VERSION 3.21)

foreach(_var BUILD_DIR PREFIX PROFILE)
    if(NOT DEFINED ${_var})
        message(FATAL_ERROR "install_sdk_profile.cmake: -D${_var}=... is required")
    endif()
endforeach()

file(READ "${CMAKE_CURRENT_LIST_DIR}/sdk_profiles.json" _json)
string(JSON _count LENGTH "${_json}" profiles)
math(EXPR _last "${_count} - 1")

# Libraries, optional libraries and extra components of a profile and of the profiles it extends
function(_profile_contents _name _libs_out _optional_out _components_out)
    set(_libs "")
    set(_optional "")
    set(_components "")
    set(_found FALSE)
    foreach(_i RANGE ${_last})
        string(JSON _n GET "${_json}" profiles ${_i} name)
        if(NOT _n STREQUAL _name)
            continue()
        endif()
        set(_found TRUE)
        foreach(_key extends libraries optional components)
            set(_${_key} "")
            string(JSON _len ERROR_VARIABLE _err LENGTH "${_json}" profiles ${_i} ${_key})
            if(_err OR _len EQUAL 0)
                continue()
            endif()
            math(EXPR _end "${_len} - 1")
            foreach(_j RANGE ${_end})
                string(JSON _item GET "${_json}" profiles ${_i} ${_key} ${_j})
                list(APPEND _${_key} ${_item})
            endforeach()
        endforeach()
        set(_libs ${_libraries})
        foreach(_parent IN LISTS _extends)
            _profile_contents(${_parent} _parent_libs _parent_optional _parent_components)
            list(APPEND _libs ${_parent_libs})
            list(APPEND _optional ${_parent_optional})
            list(APPEND _components ${_parent_components})
        endforeach()
    endforeach()
    if(NOT _found)
        message(FATAL_ERROR "install_sdk_profile.cmake: no profile '${_name}' in sdk_profiles.json")
    endif()
    list(REMOVE_DUPLICATES _libs)
    list(REMOVE_DUPLICATES _components)
    set(${_libs_out} ${_libs} PARENT_SCOPE)
    set(${_optional_out} ${_optional} PARENT_SCOPE)
    set(${_components_out} ${_components} PARENT_SCOPE)
endfunction()

_profile_contents(${PROFILE} _libraries _optional _extra)

set(_config_args "")
if(DEFINED CONFIG AND NOT CONFIG STREQUAL "")
    set(_config_args --config ${CONFIG})
endif()

function(_install_component _component _out)
    execute_process(
        COMMAND ${CMAKE_COMMAND} --install "${BUILD_DIR}" --prefix "${PREFIX}" --component ${_component} ${_config_args}
        RESULT_VARIABLE _result)
    if(NOT _result EQUAL 0)
        message(FATAL_ERROR "install_sdk_profile.cmake: installing component ${_component} failed")
    endif()
    # cmake --install records what a component installed
    set(_manifest "${BUILD_DIR}/install_manifest_${_component}.txt")
    set(_installed FALSE)
    if(EXISTS "${_manifest}")
        file(STRINGS "${_manifest}" _files)
        if(_files)
            set(_installed TRUE)
        endif()
    endif()
    set(${_out} ${_installed} PARENT_SCOPE)
endfunction()

_install_component(sdk _installed)
foreach(_lib IN LISTS _libraries)
    _install_component(${_lib}_sdk _installed)
    if(NOT _installed AND NOT _lib IN_LIST _optional)
        message(FATAL_ERROR "install_sdk_profile.cmake: ${_lib} of profile ${PROFILE} was not built in ${BUILD_DIR}")
    endif()
    if(NOT DEVELOPMENT_ONLY)
        _install_component(${_lib} _installed)
    endif()
endforeach()
if(NOT DEVELOPMENT_ONLY)
    foreach(_component IN LISTS _extra)
        _install_component(${_component} _installed)
    endforeach()
endif()

list(LENGTH _libraries _n)
message(STATUS "SDK profile ${PROFILE}: ${_n} libraries installed to ${PREFIX}")
