"""The one error type every conversion failure derives from."""

from __future__ import annotations


class AdapterConversionError(ValueError):
    """The adapter cannot be converted exactly for its base model."""
