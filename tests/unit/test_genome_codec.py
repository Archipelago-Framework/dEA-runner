from __future__ import annotations

import base64
import math
import struct
from typing import Any

import pytest

from archipelago_logging.genome import (
    DEFAULT_PRECISION_DECIMALS,
    GenomeEncoding,
    GenomeLogMode,
    GenomePolicy,
    encode_compact,
    genome_hash,
    genome_signature,
)


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"))


def _unpack_floats(text: str) -> list[float]:
    raw = _unb64(text)
    return list(struct.unpack(f"<{len(raw) // 8}d", raw))


def _unpack_bits(text: str) -> list[int]:
    length_text, _, payload = text.partition(":")
    length = int(length_text)
    packed = _unb64(payload)
    return [(packed[index // 8] >> (index % 8)) & 1 for index in range(length)]


def _unpack_ints(text: str) -> list[int]:
    raw = _unb64(text)
    return list(struct.unpack(f"<{len(raw) // 4}I", raw))


def decode_compact(encoding: GenomeEncoding, payload: Any) -> Any:
    if encoding is GenomeEncoding.BITSTRING:
        return _unpack_bits(payload)
    if encoding is GenomeEncoding.PERMUTATION:
        return _unpack_ints(payload)
    if encoding is GenomeEncoding.REAL_VECTOR:
        return _unpack_floats(payload)
    if encoding is GenomeEncoding.REAL_VECTOR_VELOCITY:
        return {"x": _unpack_floats(payload["x"]), "v": _unpack_floats(payload["v"])}
    if encoding is GenomeEncoding.REAL_VECTOR_SIGMA:
        return {"x": _unpack_floats(payload["x"]), "sigma": _unpack_floats(payload["sigma"])}
    if encoding is GenomeEncoding.EXPRESSION_TREE:
        return payload
    raise ValueError(f"unhandled genome encoding: {encoding!r}")


def test_encodings_do_not_collide_on_identical_numbers():
    assert genome_hash(GenomeEncoding.BITSTRING, [1, 0, 1]) != genome_hash(GenomeEncoding.PERMUTATION, [1, 0, 1])


def test_precision_collapses_nearby_points():
    near = genome_hash(GenomeEncoding.REAL_VECTOR, [1.000001, 2.0], precision_decimals=4)
    exact = genome_hash(GenomeEncoding.REAL_VECTOR, [1.0, 2.0], precision_decimals=4)
    assert near == exact

    finer = genome_hash(GenomeEncoding.REAL_VECTOR, [1.000001, 2.0], precision_decimals=8)
    assert finer != exact


def test_negative_zero_is_normalised():
    assert genome_signature(GenomeEncoding.REAL_VECTOR, [-1e-9]) == genome_signature(GenomeEncoding.REAL_VECTOR, [1e-9])
    assert "-0.0000" not in genome_signature(GenomeEncoding.REAL_VECTOR, [-1e-9])


def test_velocity_is_excluded_from_the_signature():
    slow = {"x": [1.0, 2.0], "v": [0.0, 0.0]}
    fast = {"x": [1.0, 2.0], "v": [9.9, -9.9]}
    assert genome_hash(GenomeEncoding.REAL_VECTOR_VELOCITY, slow) == genome_hash(GenomeEncoding.REAL_VECTOR_VELOCITY, fast)


def test_strategy_parameters_are_excluded_from_the_signature():
    small = {"x": [1.0, 2.0], "sigma": [0.001, 0.001]}
    large = {"x": [1.0, 2.0], "sigma": [5.0, 5.0]}
    assert genome_hash(GenomeEncoding.REAL_VECTOR_SIGMA, small) == genome_hash(GenomeEncoding.REAL_VECTOR_SIGMA, large)


@pytest.mark.parametrize(
    ("encoding", "genome"),
    [
        (GenomeEncoding.BITSTRING, [1, 0, 1, 1, 0, 0, 0, 1, 1]),
        (GenomeEncoding.PERMUTATION, [3, 1, 4, 0, 2]),
        (GenomeEncoding.REAL_VECTOR, [1.5, -2.25, math.pi]),
    ],
)
def test_compact_encoding_is_lossless(encoding, genome):
    packed = encode_compact(encoding, genome)
    assert decode_compact(encoding, packed) == pytest.approx(genome)


def test_compact_bitstring_preserves_length_through_padding():
    for length in range(1, 20):
        bits = [i % 2 for i in range(length)]
        assert decode_compact(GenomeEncoding.BITSTRING, encode_compact(GenomeEncoding.BITSTRING, bits)) == bits


def test_policy_modes():
    genome = [1.0, 2.0, 3.0]

    compact = GenomePolicy(mode=GenomeLogMode.COMPACT).encode(GenomeEncoding.REAL_VECTOR, genome)
    assert isinstance(compact.genome_repr, str)

    full = GenomePolicy(mode=GenomeLogMode.FULL).encode(GenomeEncoding.REAL_VECTOR, genome)
    assert full.genome_repr == genome
    assert compact.genome_hash == full.genome_hash == genome_hash(GenomeEncoding.REAL_VECTOR, genome)


def test_best_individuals_are_always_logged_in_full():
    policy = GenomePolicy(mode=GenomeLogMode.COMPACT)
    ordinary = policy.encode(GenomeEncoding.REAL_VECTOR, [1.0])
    best = policy.encode(GenomeEncoding.REAL_VECTOR, [1.0], is_best=True)
    assert ordinary.genome_repr_mode is GenomeLogMode.COMPACT
    assert isinstance(ordinary.genome_repr, str)
    assert best.genome_repr_mode is GenomeLogMode.FULL
    assert best.genome_repr == [1.0]


def test_precision_is_recorded_only_for_real_encodings():
    real = GenomePolicy().encode(GenomeEncoding.REAL_VECTOR, [1.0])
    bits = GenomePolicy().encode(GenomeEncoding.BITSTRING, [1, 0])
    assert real.precision_decimals == DEFAULT_PRECISION_DECIMALS
    assert bits.precision_decimals is None


def test_expression_tree_signature_is_the_canonical_string():
    signature = genome_signature(GenomeEncoding.EXPRESSION_TREE, "add(x,1.5)")
    assert signature.endswith("add(x,1.5)")
    assert genome_hash(GenomeEncoding.EXPRESSION_TREE, "add(x,1.5)") != genome_hash(GenomeEncoding.EXPRESSION_TREE, "add(1.5,x)")
