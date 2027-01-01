//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2027 MNE-CPP Authors
 *
 * @file     annotation_extras.h
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     January 2027
 * @brief    AnnotationExtras: the metadata of one annotation, without the annotation types that carry it.
 */

#ifndef CORE_ANNOTATION_EXTRAS_H
#define CORE_ANNOTATION_EXTRAS_H

//=============================================================================================================
// STL INCLUDES
//=============================================================================================================

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <variant>

//=============================================================================================================
// DEFINE NAMESPACE mne
//=============================================================================================================

namespace mne
{

/** A value of mne.Annotations.extras: None, bool, int, float or str. @since 3.0.0 */
using AnnotationExtra = std::variant<std::monostate, bool, std::int64_t, double, std::string>;

/** The extras of one annotation, by key. @since 3.0.0 */
using AnnotationExtras = std::map<std::string, AnnotationExtra, std::less<>>;

} // namespace mne

#endif // CORE_ANNOTATION_EXTRAS_H
