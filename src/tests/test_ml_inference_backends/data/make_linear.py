#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 MNE-CPP Authors
#   Christoph Dinh <christoph.dinh@mne-cpp.org>
"""Write the linear layer that test_ml_inference_backends runs on every backend.

Needs ``pip install onnx``. The model is ``y = x @ W + b`` (one Gemm node) for a
batch of 3-feature rows and 2 outputs, opset 18, IR 10 (readable by ONNX Runtime
1.21 and later). The weights equal kWeights and kBias of the test, whose closed
form is the oracle; the test writes the same layer in the text format of its
fake backend.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

W = np.array([[0.5, -1.25], [2.0, 0.75], [-0.25, 1.5]], dtype=np.float32)
b = np.array([0.125, -0.5], dtype=np.float32)

graph = helper.make_graph(
    [helper.make_node("Gemm", ["x", "W", "b"], ["y"])],
    "linear",
    [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3])],
    [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 2])],
    initializer=[numpy_helper.from_array(W, "W"), numpy_helper.from_array(b, "b")],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
model.ir_version = 10
onnx.checker.check_model(model)
onnx.save(model, Path(__file__).parent / "linear.onnx")

x = np.array([[1.0, 2.0, 0.5], [0.0, -1.0, 1.5]], dtype=np.float32)
print(x @ W + b)
