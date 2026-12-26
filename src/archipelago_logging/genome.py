from __future__ import annotations

import base64
import struct
from dataclasses import dataclass
from enum import Enum
from hashlib import blake2b
from typing import Any, Mapping, Sequence

DEFAULT_PRECISION_DECIMALS = 4


class GenomeEncoding(str, Enum):
    BITSTRING = "bitstring"
    PERMUTATION = "permutation"
    REAL_VECTOR = "real_vector"
    REAL_VECTOR_VELOCITY = "real_vector_velocity"
    REAL_VECTOR_SIGMA = "real_vector_sigma"
    EXPRESSION_TREE = "expression_tree"


class GenomeLogMode(str, Enum):
    COMPACT = "compact"
    FULL = "full"


@dataclass(frozen=True)
class EncodedGenome:
    encoding: GenomeEncoding
    genome_hash: str
    genome_repr: Any | None
    genome_repr_mode: GenomeLogMode
    precision_decimals: int | None
    dim: int | None


# Velocity and step sizes are left out because only the position identifies a location.
def _position_of(encoding: GenomeEncoding, genome: Any) -> Sequence[Any]:
    if encoding in (GenomeEncoding.REAL_VECTOR_VELOCITY, GenomeEncoding.REAL_VECTOR_SIGMA):
        if not isinstance(genome, Mapping) or "x" not in genome:
            raise TypeError(f"encoding {encoding.value!r} expects a mapping with an 'x' key, got {type(genome).__name__}")
        return genome["x"]
    return genome


def _format_real(value: float, decimals: int) -> str:
    text = f"{float(value):.{decimals}f}"
    if text.startswith("-") and float(text) == 0.0:
        text = text[1:]
    return text


def genome_signature(
    encoding: GenomeEncoding,
    genome: Any,
    precision_decimals: int | None = DEFAULT_PRECISION_DECIMALS,
) -> str:
    position = _position_of(encoding, genome)

    if encoding is GenomeEncoding.BITSTRING:
        body = "".join("1" if int(bit) else "0" for bit in position)
    elif encoding is GenomeEncoding.PERMUTATION:
        body = ",".join(str(int(index)) for index in position)
    elif encoding in (
        GenomeEncoding.REAL_VECTOR,
        GenomeEncoding.REAL_VECTOR_VELOCITY,
        GenomeEncoding.REAL_VECTOR_SIGMA,
    ):
        decimals = DEFAULT_PRECISION_DECIMALS if precision_decimals is None else precision_decimals
        body = ",".join(_format_real(coord, decimals) for coord in position)
    elif encoding is GenomeEncoding.EXPRESSION_TREE:
        body = position if isinstance(position, str) else str(position)
    else:
        raise ValueError(f"unhandled genome encoding: {encoding!r}")

    return f"{encoding.value}|{body}"


def genome_hash(
    encoding: GenomeEncoding,
    genome: Any,
    precision_decimals: int | None = DEFAULT_PRECISION_DECIMALS,
) -> str:
    signature = genome_signature(encoding, genome, precision_decimals)
    return blake2b(signature.encode("utf-8"), digest_size=16).hexdigest()


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _pack_floats(values: Sequence[float]) -> str:
    values = [float(v) for v in values]
    return _b64(struct.pack(f"<{len(values)}d", *values))


# The length prefix tells padding bits from real ones.
def _pack_bits(bits: Sequence[int]) -> str:
    length = len(bits)
    packed = bytearray((length + 7) // 8)
    for index, bit in enumerate(bits):
        if int(bit):
            packed[index // 8] |= 1 << (index % 8)
    return f"{length}:{_b64(bytes(packed))}"


def _as_float_list(value: Any) -> list[float]:
    if hasattr(value, "__len__"):
        return [float(item) for item in value]
    return [float(value)]


def _pack_ints(values: Sequence[int]) -> str:
    values = [int(v) for v in values]
    return _b64(struct.pack(f"<{len(values)}I", *values))


def encode_compact(encoding: GenomeEncoding, genome: Any) -> Any:
    if encoding is GenomeEncoding.BITSTRING:
        return _pack_bits(genome)
    if encoding is GenomeEncoding.PERMUTATION:
        return _pack_ints(genome)
    if encoding is GenomeEncoding.REAL_VECTOR:
        return _pack_floats(genome)
    if encoding is GenomeEncoding.REAL_VECTOR_VELOCITY:
        return {"x": _pack_floats(genome["x"]), "v": _pack_floats(genome["v"])}
    if encoding is GenomeEncoding.REAL_VECTOR_SIGMA:
        return {"x": _pack_floats(genome["x"]), "sigma": _pack_floats(_as_float_list(genome["sigma"]))}
    if encoding is GenomeEncoding.EXPRESSION_TREE:
        return genome if isinstance(genome, str) else str(genome)
    raise ValueError(f"unhandled genome encoding: {encoding!r}")


def _dim_of(encoding: GenomeEncoding, genome: Any) -> int | None:
    if encoding is GenomeEncoding.EXPRESSION_TREE:
        return None
    try:
        return len(_position_of(encoding, genome))
    except TypeError:
        return None


def to_jsonable(encoding: GenomeEncoding, genome: Any) -> Any:
    if encoding is GenomeEncoding.BITSTRING:
        return [int(bit) for bit in genome]
    if encoding is GenomeEncoding.PERMUTATION:
        return [int(index) for index in genome]
    if encoding is GenomeEncoding.REAL_VECTOR:
        return [float(value) for value in genome]
    if encoding is GenomeEncoding.REAL_VECTOR_VELOCITY:
        return {"x": [float(v) for v in genome["x"]], "v": [float(v) for v in genome["v"]]}
    if encoding is GenomeEncoding.REAL_VECTOR_SIGMA:
        return {
            "x": [float(v) for v in genome["x"]],
            "sigma": _as_float_list(genome["sigma"]),
        }
    return genome if isinstance(genome, str) else str(genome)


@dataclass
class GenomePolicy:
    mode: GenomeLogMode = GenomeLogMode.COMPACT
    precision_decimals: int | None = DEFAULT_PRECISION_DECIMALS

    def encode(
        self,
        encoding: GenomeEncoding,
        genome: Any,
        *,
        is_best: bool = False,
    ) -> EncodedGenome:
        effective = GenomeLogMode.FULL if is_best else self.mode

        precision = (
            self.precision_decimals
            if encoding
            in (
                GenomeEncoding.REAL_VECTOR,
                GenomeEncoding.REAL_VECTOR_VELOCITY,
                GenomeEncoding.REAL_VECTOR_SIGMA,
            )
            else None
        )

        if effective is GenomeLogMode.COMPACT:
            representation: Any = encode_compact(encoding, genome)
        else:
            representation = to_jsonable(encoding, genome)

        return EncodedGenome(
            encoding=encoding,
            genome_hash=genome_hash(encoding, genome, self.precision_decimals),
            genome_repr=representation,
            genome_repr_mode=effective,
            precision_decimals=precision,
            dim=_dim_of(encoding, genome),
        )
