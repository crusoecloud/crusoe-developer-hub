"""A Crusoe checkpoint as a standard PEFT adapter that LoRA servers load: download, then convert.

    python -m crusoe.post_training_cookbook.weights convert <base> <adapter> <output> [--format peft]"""
from __future__ import annotations

import argparse
import enum
import os
import pathlib
import sys
import tempfile
import time
import zipfile
from typing import TYPE_CHECKING

from crusoe.post_training_cookbook import adapter_conversion

if TYPE_CHECKING:
    import httpx

VERIFIED_MODEL_TYPES = adapter_conversion.VERIFIED_MODEL_TYPES
UnsupportedModelError = adapter_conversion.UnsupportedModelError
_MILL_SCHEME = "mill://"
_CHECKPOINTS_ROUTE = "/v1/mill/training_runs/{session}/checkpoints"
_DOWNLOAD_ROUTE = "/v1/models/{model_id}/download"
# A download is a single archive of up to tens of GB; only connecting is bounded.
_CONNECT_TIMEOUT_S = 30.0
_CHUNK_BYTES = 1 << 20


class AdapterFormat(enum.StrEnum):
    """The layout `convert_lora_adapter` writes."""

    PEFT = "peft"


_FORMAT_NAMES = frozenset(member.value for member in AdapterFormat)


class CheckpointNotFoundError(LookupError):
    """No downloadable checkpoint of its session has the requested path."""


def gateway_client() -> httpx.Client:
    """An HTTP client for the service CRUSOE_BASE_URL names, authorized with CRUSOE_API_KEY."""
    # Imported here so converting an adapter needs neither the SDK nor an HTTP client.
    import httpx
    from crusoe.post_training.service_client import resolve_base_url

    api_key = os.environ.get("CRUSOE_API_KEY")
    if not api_key:
        raise ValueError("CRUSOE_API_KEY is not set")
    return httpx.Client(base_url=resolve_base_url(), headers={"Authorization": f"Bearer {api_key}"},
                        timeout=httpx.Timeout(None, connect=_CONNECT_TIMEOUT_S), follow_redirects=True)


def download(checkpoint_path: str, output_dir: str, client: httpx.Client | None = None) -> None:
    """Write the checkpoint at `checkpoint_path` (mill://<session>/sampler_weights/<name>) into `output_dir`.

    `client` defaults to `gateway_client()`.
    """
    http = client or gateway_client()
    model_id = _downloadable_model_id(http, checkpoint_path)
    with tempfile.TemporaryFile() as archive:
        with http.stream("GET", _DOWNLOAD_ROUTE.format(model_id=model_id)) as response:
            response.raise_for_status()
            for chunk in response.iter_bytes(_CHUNK_BYTES):
                archive.write(chunk)
        archive.seek(0)
        with zipfile.ZipFile(archive) as files:
            files.extractall(output_dir)


def convert_lora_adapter(base_model: str, adapter_path: str, output_path: str,
                         format: str = AdapterFormat.PEFT) -> None:
    """Write the adapter at `adapter_path` in `format` (only PEFT so far) into a new `output_path`, named
    against `base_model` (a Hugging Face id or local copy); refuses a family outside VERIFIED_MODEL_TYPES."""
    if format not in _FORMAT_NAMES:
        raise ValueError(f"unknown adapter format {format!r}; one of {sorted(_FORMAT_NAMES)}")
    base = adapter_conversion.verified_base(base_model)
    adapter_conversion.write_peft_adapter(pathlib.Path(adapter_path), pathlib.Path(output_path), base)


def build_lora_adapter(base_model: str, adapter_path: str, output_path: str) -> None:
    """Upstream's name for `convert_lora_adapter(..., format=AdapterFormat.PEFT)`."""
    convert_lora_adapter(base_model, adapter_path, output_path, AdapterFormat.PEFT)


def _downloadable_model_id(http: httpx.Client, checkpoint_path: str) -> str:
    if not checkpoint_path.startswith(_MILL_SCHEME):
        raise ValueError(f"{checkpoint_path!r} is not a {_MILL_SCHEME} path")
    session = checkpoint_path[len(_MILL_SCHEME):].split("/", 1)[0]
    response = http.get(_CHECKPOINTS_ROUTE.format(session=session))
    response.raise_for_status()
    for checkpoint in response.json()["checkpoints"]:
        if checkpoint.get("mill_path") == checkpoint_path and checkpoint.get("fine_tuned_model_id"):
            return checkpoint["fine_tuned_model_id"]
    raise CheckpointNotFoundError(f"{checkpoint_path}: no downloadable checkpoint in session {session}")


PROG = "python -m crusoe.post_training_cookbook.weights"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=PROG, description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("convert", help="convert a downloaded adapter to serve it elsewhere")
    convert.add_argument("base_model", help="the base model: a Hugging Face id or a local copy")
    convert.add_argument("adapter_path", help="the downloaded adapter's directory")
    convert.add_argument("output_path", help="a new directory for the converted adapter")
    convert.add_argument("--format", default=AdapterFormat.PEFT.value, choices=sorted(_FORMAT_NAMES))
    args = parser.parse_args(argv)
    start = time.monotonic()
    try:
        convert_lora_adapter(args.base_model, args.adapter_path, args.output_path, args.format)
    except (adapter_conversion.AdapterConversionError, FileExistsError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    size = sum(path.stat().st_size for path in pathlib.Path(args.output_path).iterdir())
    print(f"wrote {args.output_path} ({size / 1e9:.2f} GB) in {time.monotonic() - start:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
