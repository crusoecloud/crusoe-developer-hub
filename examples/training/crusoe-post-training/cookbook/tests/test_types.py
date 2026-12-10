"""The data model is the SDK's own — the cookbook only re-exports it from one place."""

import numpy as np
from crusoe.post_training import types as sdk_types

from crusoe.post_training_cookbook import types


def test_the_core_shapes_are_the_sdk_classes():
    for name in ("Datum", "ModelInput", "EncodedTextChunk", "SamplingParams",
                 "AdamParams"):
        assert getattr(types, name) is getattr(sdk_types, name), name


def test_model_input_from_ints_roundtrips():
    mi = types.ModelInput.from_ints([1, 2, 3])
    assert mi.to_ints() == [1, 2, 3]
    assert mi.length == 3


def test_model_input_append_extends():
    mi = types.ModelInput.from_ints([1, 2]).append(types.EncodedTextChunk(tokens=[3], type="encoded_text"))
    assert mi.to_ints() == [1, 2, 3]


def test_tensor_data_roundtrips_numpy_without_torch():
    """The driver env has no torch; every tensor the cookbook touches goes through numpy."""
    a = np.array([0.0, 0.5, -1.0], dtype=np.float32)
    td = types.TensorData.from_numpy(a)
    assert np.array_equal(td.to_numpy(), a)
    assert int(np.count_nonzero(td.to_numpy())) == 2
