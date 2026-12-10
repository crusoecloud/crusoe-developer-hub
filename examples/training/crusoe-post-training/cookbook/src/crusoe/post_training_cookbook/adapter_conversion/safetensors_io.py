"""Safetensors read by header and byte range and written tensor by tensor, so no adapter is held in RAM."""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from crusoe.post_training_cookbook.adapter_conversion.errors import AdapterConversionError

ADAPTER_WEIGHTS = "adapter_model.safetensors"
#: A large adapter's weight files instead: adapter_model-00001-of-00008.safetensors and so on.
_ADAPTER_SHARD = re.compile(r"adapter_model-(\d{5})-of-(\d{5})\.safetensors")
#: The format: an 8-byte little-endian header length, the JSON header padded to 8 bytes, then the data.
_LENGTH_BYTES = 8
_ALIGNMENT = 8
#: Bytes per element of every dtype an adapter carries.
ITEMSIZE = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}
#: Output tensors produced at once; each holds one tensor's bytes in memory.
WRITE_THREADS = 8
#: Same-size unsigned integers, so byte-layout moves work for any dtype.
_LANES = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


class SafetensorsFormatError(AdapterConversionError):
    """A weight file is not well-formed safetensors, or its set of shards is incomplete."""


@dataclass(frozen=True)
class StoredTensor:
    """One tensor of a weight file: its dtype and shape, and where its bytes lie."""

    path: Path
    dtype: str
    shape: tuple[int, ...]
    start: int
    size: int

    @property
    def itemsize(self) -> int:
        return ITEMSIZE[self.dtype]

    def read(self) -> bytes:
        return read_range(self, 0, self.size)

    def array(self) -> np.ndarray:
        """The tensor as same-size unsigned integers, its shape kept."""
        return np.frombuffer(self.read(), dtype=_LANES[self.itemsize]).reshape(self.shape)

    def load(self) -> np.ndarray:
        """The tensor read into a new writable array of same-size unsigned integers, its shape kept."""
        array = np.empty(self.shape, dtype=_LANES[self.itemsize])
        view, position = memoryview(array).cast("B"), 0
        descriptor = os.open(self.path, os.O_RDONLY)
        try:
            while position < self.size:
                got = os.preadv(descriptor, [view[position:]], self.start + position)
                if got == 0:
                    raise SafetensorsFormatError(
                        f"{self.path.name} ended early: read {position} of {self.size} bytes"
                    )
                position += got
        finally:
            os.close(descriptor)
        return array


@dataclass(frozen=True)
class OutputTensor:
    """A tensor of the written file and what produces its bytes, in row-major order."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    produce: Callable[[], bytes]

    @property
    def size(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64)) * ITEMSIZE[self.dtype]


def lanes(itemsize: int) -> type:
    """The unsigned integer type that carries one element of `itemsize` bytes."""
    return _LANES[itemsize]


def adapter_weight_files(adapter_dir: Path) -> list[Path]:
    """The adapter's one weight file, else every one of its shards in order."""
    single = adapter_dir / ADAPTER_WEIGHTS
    shards = sorted(entry.name for entry in adapter_dir.iterdir() if _ADAPTER_SHARD.fullmatch(entry.name))
    if single.is_file() and not shards:
        return [single]
    expected = [
        f"adapter_model-{index:05d}-of-{len(shards):05d}.safetensors" for index in range(1, len(shards) + 1)
    ]
    if single.is_file() or not shards or shards != expected:
        raise SafetensorsFormatError(
            f"{adapter_dir.name} needs one {ADAPTER_WEIGHTS} or a complete set of "
            "adapter_model-NNNNN-of-NNNNN shards, not both"
        )
    return [adapter_dir / name for name in shards]


def read_range(tensor: StoredTensor, offset: int, size: int) -> bytes:
    """`size` bytes from `offset` into the tensor's data."""
    if offset < 0 or offset + size > tensor.size:
        raise SafetensorsFormatError(f"byte range {offset}+{size} is outside a {tensor.size}-byte tensor")
    descriptor = os.open(tensor.path, os.O_RDONLY)
    try:
        data = os.pread(descriptor, size, tensor.start + offset)
    finally:
        os.close(descriptor)
    if len(data) != size:
        raise SafetensorsFormatError(f"{tensor.path.name} ended early: read {len(data)} of {size} bytes")
    return data


def read_tensors(paths: Sequence[Path]) -> dict[str, StoredTensor]:
    """Every tensor of `paths` by name, read from the headers alone; a name in two files is refused."""
    tensors: dict[str, StoredTensor] = {}
    for path in paths:
        for name, tensor in _header_tensors(path).items():
            if name in tensors:
                raise SafetensorsFormatError(f"{name} is in both {tensors[name].path.name} and {path.name}")
            tensors[name] = tensor
    return tensors


def header_names(path: Path) -> list[str]:
    """The tensor names of one safetensors file, read from its header alone."""
    return list(_header_tensors(path))


def _header_tensors(path: Path) -> dict[str, StoredTensor]:
    header, data_start = _read_header(path)
    tensors = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        try:
            dtype, shape, (begin, stop) = entry["dtype"], tuple(entry["shape"]), entry["data_offsets"]
        except (KeyError, TypeError, ValueError) as error:
            raise SafetensorsFormatError(f"{path.name}: {name} lacks a dtype, shape or offsets") from error
        if dtype not in ITEMSIZE:
            raise SafetensorsFormatError(f"{name} has dtype {dtype}, which no adapter carries")
        tensors[name] = StoredTensor(path, dtype, shape, data_start + begin, stop - begin)
    return tensors


def _read_header(path: Path) -> tuple[dict, int]:
    """The JSON header and where the data starts; refused unless the file is long enough to hold it."""
    size = path.stat().st_size
    with open(path, "rb") as handle:
        prefix = handle.read(_LENGTH_BYTES)
        length = struct.unpack("<Q", prefix)[0] if len(prefix) == _LENGTH_BYTES else size
        if _LENGTH_BYTES + length > size:
            raise SafetensorsFormatError(f"{path.name} is not a safetensors file")
        try:
            header = json.loads(handle.read(length))
        except ValueError as error:
            raise SafetensorsFormatError(f"{path.name} is not a safetensors file") from error
    if not isinstance(header, dict):
        raise SafetensorsFormatError(f"{path.name} is not a safetensors file")
    return header, _LENGTH_BYTES + length


def write_tensors(tensors: Sequence[OutputTensor], output: Path) -> int:
    """Write `tensors` as one safetensors file, several at once; returns the file's size."""
    header, offset = {}, 0
    for tensor in tensors:
        header[tensor.name] = {
            "dtype": tensor.dtype,
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + tensor.size],
        }
        offset += tensor.size
    header["__metadata__"] = {"format": "pt"}
    blob = json.dumps(header, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % _ALIGNMENT)
    prefix = struct.pack("<Q", len(blob)) + blob
    with open(output, "wb") as handle:
        handle.write(prefix)
        handle.truncate(len(prefix) + offset)
    starts = [len(prefix) + header[tensor.name]["data_offsets"][0] for tensor in tensors]
    descriptor = os.open(output, os.O_WRONLY)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=WRITE_THREADS) as pool:
            for _ in pool.map(lambda job: _write_one(descriptor, *job), zip(tensors, starts, strict=True)):
                pass
    finally:
        os.close(descriptor)
    return len(prefix) + offset


def _write_one(descriptor: int, tensor: OutputTensor, start: int) -> None:
    data = memoryview(tensor.produce())
    if len(data) != tensor.size:
        raise SafetensorsFormatError(
            f"{tensor.name}: produced {len(data)} bytes for a {tensor.size}-byte tensor"
        )
    position = start
    while data:
        written = os.pwrite(descriptor, data, position)
        data, position = data[written:], position + written
