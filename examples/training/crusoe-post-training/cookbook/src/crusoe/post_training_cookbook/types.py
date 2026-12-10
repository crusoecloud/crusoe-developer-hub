"""The data model: one import site for the SDK's own types.

crusoe.post_training_cookbook's datum layout IS the SDK's — ``Datum(model_input=...,
loss_fn_inputs={"target_tokens": TensorData, "logprobs": TensorData, "advantages":
TensorData})``. Using the SDK's classes is deliberate: a driver written against them speaks
the wire unchanged, and ``isinstance`` checks against ``crusoe.post_training.types`` pass.

Import from here rather than ``crusoe.post_training.types`` so the cookbook has a single place to pin
what it uses.

    from crusoe.post_training_cookbook.types import Datum, TensorData
"""
from __future__ import annotations

from crusoe.post_training import types as _sdk

TensorData = _sdk.TensorData

Datum = _sdk.Datum
ModelInput = _sdk.ModelInput
EncodedTextChunk = _sdk.EncodedTextChunk
SamplingParams = _sdk.SamplingParams
AdamParams = _sdk.AdamParams

__all__ = ["Datum", "ModelInput", "EncodedTextChunk", "SamplingParams", "AdamParams",
           "TensorData"]
