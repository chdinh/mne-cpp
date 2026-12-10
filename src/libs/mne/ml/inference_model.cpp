//=============================================================================================================
/**
 * SPDX-License-Identifier: BSD-3-Clause
 * Copyright (c) 2026 MNE-CPP Authors
 *
 * @file     inference_model.cpp
 * @author   Christoph Dinh <christoph.dinh@mne-cpp.org>
 * @since    3.0.0
 * @date     December 2026
 * @brief    Definition of the default device handling of InferenceModel: the CPU only.
 */

//=============================================================================================================
// INCLUDES
//=============================================================================================================

#include "inference_model.h"
#include "backend_description.h"
#include "model_variant.h"

//=============================================================================================================
// USED NAMESPACES
//=============================================================================================================

using namespace mne;

//=============================================================================================================
// DEFINE MEMBER METHODS
//=============================================================================================================

Expected<void> InferenceModel::load_variant(const ModelVariant& variant, InferenceDevice device)
{
    if (device != InferenceDevice::Cpu) {
        return fail(ErrorCode::Unsupported, "the {} backend runs models only on the CPU", modelType());
    }
    if (!load(variant.file)) {
        return fail(ErrorCode::Format, "{}: the {} backend cannot load the model", variant.file, modelType());
    }
    return {};
}

//=============================================================================================================

InferenceDevice InferenceModel::device() const
{
    return InferenceDevice::Cpu;
}
