"""Tests of the snapshot store and of the comparison of two arrays.

``copulax/tests/_snapshots/store.py`` keeps the recorded outputs of the
library on disk with their hashes, and compares two arrays in an exact and a
tolerant mode.  Its rules decide what "nothing changed" means for every
recorded output, so each rule is pinned here: the canonical form that the
hash, the exact mode and the files share; the order of the checks and the
numbers of a reported difference; files that are deterministic, replaced in
one step and read without pickle, under names that storage cannot alter; the
listing and removal of stored objects and the case of a key; and the
manifest, with its fingerprint, its layout, its digest, its check against the
stored arrays and its comparison with another manifest.

No test here builds a model or uses JAX, and each takes milliseconds, so none
carries a mark: they all run in the light tier of the default float64 run.
"""

import ast
import dataclasses
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import pickle
import platform
import re
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from copulax.tests._precision import PRECISIONS as RUN_PRECISIONS
from copulax.tests._snapshots.store import (
    PRECISIONS,
    Difference,
    Fingerprint,
    case_of,
    compare,
    current_fingerprint,
    diff_manifests,
    entry_hash,
    manifest_digest,
    read_inputs,
    read_manifest,
    read_manifest_file,
    read_outputs,
    remove_outputs,
    stored_objects,
    verify_store,
    write_inputs,
    write_manifest,
    write_outputs,
)

#: Finite, non-zero float64 values, so that ``np.nextafter(A, np.inf)``
#: differs from ``A`` in every element.
A = np.array([[0.1, -2.5, 3.0e-300], [7.0e10, -1.0e-5, 12345.678]])

#: The fingerprint of the manifests the tests write.  Fixed, so that no test
#: depends on the machine it runs on.
FINGERPRINT = Fingerprint(
    system="Linux",
    machine="x86_64",
    release="6.8.0",
    cpus="4",
    python="3.13.1",
    jax="0.10.2",
    jaxlib="0.10.2",
    numpy="2.4.4",
)

#: The object most tests store outputs for.
OBJ = "univariate.gamma"

INF = math.inf


def _nan(bits: int) -> np.ndarray:
    """Return a one-element float64 array holding the NaN with these bits.

    The array is built from the bit pattern without any floating-point
    operation, so a signalling NaN stays signalling.  Every pattern used here
    has an exponent of all ones and a non-zero fraction, which is what makes
    it a NaN.
    """
    return np.array([bits], dtype="<u8").view("<f8")


class _Interrupted(Exception):
    """Raised in place of moving a written file into place."""


# Comparison, hashing, the round trip of the files, verification and diff.


def test_exact_identical_is_none():
    """An array and its copy are identical in exact mode."""
    assert compare(A, A.copy(), mode="exact") is None


def test_exact_one_ulp_is_a_value_difference():
    """One ulp in every element is a value difference in every element."""
    d = compare(A, np.nextafter(A, np.inf), mode="exact")
    assert d.kind == "value" and d.n_differing == A.size


def test_nan_equals_nan_in_both_modes():
    """NaN matches NaN in exact and in close mode."""
    x = np.array([np.nan, 1.0])
    assert compare(x, x.copy(), mode="exact") is None
    assert compare(x, x.copy(), mode="close", rtol=1e-9, atol=1e-12) is None


def test_nan_against_number_differs():
    """NaN against a number is a value difference."""
    assert (
        compare(
            np.array([np.nan]), np.array([0.0]), mode="close", rtol=1e-9, atol=1e-12
        ).kind
        == "value"
    )


def test_signed_zero_differs_in_exact_mode():
    """``0.0`` and ``-0.0`` differ in exact mode."""
    assert compare(np.array([0.0]), np.array([-0.0]), mode="exact").kind == "value"


def test_infinities():
    """An infinity matches only the same infinity."""
    assert (
        compare(
            np.array([np.inf]), np.array([np.inf]), mode="close", rtol=1e-9, atol=1e-12
        )
        is None
    )
    assert (
        compare(
            np.array([np.inf]),
            np.array([-np.inf]),
            mode="close",
            rtol=1e-9,
            atol=1e-12,
        ).kind
        == "value"
    )


def test_close_mode_rules_for_zeros_and_infinities():
    """In close mode the two zeros are equal, and no tolerance bridges an infinity.

    An infinity against a finite number differs, by an infinite deviation, however
    large the tolerances: both ways round, with either sign, and against the largest
    finite float64.
    """
    assert compare(np.array([0.0]), np.array([-0.0]), mode="close") is None
    assert (
        compare(np.array([-0.0, 0.0]), np.array([0.0, -0.0]), mode="close", rtol=1e-9)
        is None
    )
    huge = np.finfo(np.float64).max
    for infinity in (np.inf, -np.inf):
        for finite in (0.0, 1.0, -huge, huge):
            for stored, produced in ((infinity, finite), (finite, infinity)):
                difference = compare(
                    np.array([stored]),
                    np.array([produced]),
                    mode="close",
                    rtol=0.5,
                    atol=huge,
                )
                pair = (stored, produced)
                assert difference == Difference("", "value", 1, INF, INF), pair


def test_dtype_and_shape_are_reported_before_values():
    """A dtype or shape difference is reported as such, before any value."""
    assert (
        compare(
            np.zeros(3, np.float32),
            np.zeros(3, np.float64),
            mode="close",
            rtol=1,
            atol=1,
        ).kind
        == "dtype"
    )
    assert (
        compare(np.zeros(3), np.zeros((3, 1)), mode="close", rtol=1, atol=1).kind
        == "shape"
    )


def test_close_mode_tolerance():
    """Close mode accepts a deviation within the tolerance, not one beyond it."""
    assert (
        compare(
            np.array([1.0]),
            np.array([1.0 + 5e-10]),
            mode="close",
            rtol=1e-9,
            atol=1e-12,
        )
        is None
    )
    assert (
        compare(
            np.array([1.0]), np.array([1.0 + 5e-9]), mode="close", rtol=1e-9, atol=1e-12
        ).kind
        == "value"
    )


def test_error_outputs_compare_as_strings():
    """Two recorded exception names of different widths are a value difference."""
    assert (
        compare(np.array("ValueError"), np.array("TypeError"), mode="exact").kind
        == "value"
    )


def test_hash_depends_on_dtype_and_shape():
    """The same bytes under another dtype or shape hash differently."""
    assert entry_hash(np.zeros(6, np.float32)) != entry_hash(np.zeros(6, np.float64))
    assert entry_hash(np.zeros((2, 3))) != entry_hash(np.zeros((3, 2)))


def _little_endian(array: np.ndarray) -> np.ndarray:
    """Return ``array`` in little-endian byte order, the order the store keeps.

    On a little-endian host this is a copy of ``array``; on a big-endian host, or for
    an array built big-endian, it is the same values with their bytes swapped.
    """
    return array.astype(array.dtype.newbyteorder("<"))


def test_round_trip(tmp_path):
    """Reading back what was written gives the same keys, values and shapes.

    The store keeps every array little-endian, whatever the byte order of the host
    or of the array, so each array read back is compared with its little-endian
    form: dtype, shape and bytes.  One array is built big-endian, so that the swap
    is taken on every host.
    """
    outputs = {
        "logpdf/p1/value": A,
        "fit/params.mu": np.array(0.25),
        "stats/value": np.array([1.5, -0.0, np.inf, -np.inf, 1e-45], np.float32),
        "rvs/0": np.array([[1, -2], [3, 4]], np.int64),
        "rvs/1": np.array([7, 8], np.uint16),
        "support/value": np.array([True, False]),
        "fit_bad/__error__": np.array("ValueError"),
        "empty/value": np.zeros((0, 3)),
        "half/value": np.array([0.5, 65504.0], np.float16),
        "swapped/value": np.array([1.5, -2.0e-300, np.inf], ">f8"),
    }
    write_outputs(tmp_path, "float64", OBJ, outputs)
    loaded = read_outputs(tmp_path, "float64", OBJ)
    assert list(loaded) == sorted(outputs)
    for key, array in outputs.items():
        expected = _little_endian(array)
        assert loaded[key].dtype == expected.dtype, key
        assert loaded[key].shape == expected.shape, key
        assert loaded[key].tobytes() == expected.tobytes(), key
    assert loaded["swapped/value"].tolist() == [1.5, -2.0e-300, np.inf]

    inputs = {
        f"{OBJ}/x": np.linspace(0.5, 4.0, 8),
        f"{OBJ}/seed": np.array(7, np.uint32),
    }
    write_inputs(tmp_path, inputs)
    loaded_inputs = read_inputs(tmp_path)
    assert list(loaded_inputs) == sorted(inputs)
    for name, array in inputs.items():
        expected = _little_endian(array)
        assert loaded_inputs[name].dtype == expected.dtype, name
        assert loaded_inputs[name].shape == expected.shape, name
        assert loaded_inputs[name].tobytes() == expected.tobytes(), name


def test_verify_store_finds_one_changed_value(tmp_path):
    """One value moved by one ulp is one difference, with that array's key."""
    outputs = {"logpdf/p1/value": A, "cdf/value": A + 1.0}
    write_outputs(tmp_path, "float64", OBJ, outputs)
    write_inputs(tmp_path, {f"{OBJ}/x": A})
    write_manifest(
        tmp_path, FINGERPRINT, {f"{OBJ}/logpdf/p1": True, f"{OBJ}/cdf": True}
    )
    assert verify_store(tmp_path) == []

    moved = A.copy()
    moved[1, 2] = np.nextafter(moved[1, 2], np.inf)
    write_outputs(tmp_path, "float64", OBJ, {**outputs, "logpdf/p1/value": moved})
    assert verify_store(tmp_path) == [
        Difference(f"float64/{OBJ}/logpdf/p1/value", "value", -1, INF, INF)
    ]


def test_diff_manifests_lists_changed_keys(tmp_path):
    """One changed hash, one added and one removed key give three lines."""
    flags = {f"{OBJ}/{case}": True for case in ("a", "b", "c", "d")}
    write_outputs(
        tmp_path, "float64", OBJ, {"a/value": A, "b/value": A + 1.0, "c/value": A + 2.0}
    )
    write_manifest(tmp_path, FINGERPRINT, flags)
    old = read_manifest(tmp_path)
    write_outputs(
        tmp_path,
        "float64",
        OBJ,
        {"a/value": np.nextafter(A, np.inf), "b/value": A + 1.0, "d/value": A + 3.0},
    )
    write_manifest(tmp_path, FINGERPRINT, flags)
    new = read_manifest(tmp_path)

    assert diff_manifests(old, new) == [
        f"changed float64/{OBJ}/a/value",
        f"removed float64/{OBJ}/c/value",
        f"added float64/{OBJ}/d/value",
    ]


# The canonical form, the fields of a difference, deterministic files, keys,
# flags, the digest and the import rule.


def test_hash_ignores_nan_sign_and_payload():
    """NaNs hash alike whatever their bits; the two zeros hash differently."""
    nans = [
        _nan(0x7FF8000000000000),  # quiet, positive
        _nan(0xFFF8000000000000),  # quiet, negative: x86's default NaN
        _nan(0x7FF0000000000001),  # signalling, payload 1
    ]
    assert len({nan.tobytes() for nan in nans}) == 3
    assert len({entry_hash(nan) for nan in nans}) == 1
    for first in nans:
        for second in nans:
            assert compare(first, second, mode="exact") is None
    assert entry_hash(np.array([0.0])) != entry_hash(np.array([-0.0]))

    # The same holds in single and half precision.
    for unsigned, floating, patterns in (
        (np.uint32, np.float32, (0x7FC00000, 0xFFC00000, 0x7F800001)),
        (np.uint16, np.float16, (0x7E00, 0xFE00, 0x7C01)),
    ):
        variants = [np.array([bits], unsigned).view(floating) for bits in patterns]
        assert len({entry_hash(variant) for variant in variants}) == 1
        assert compare(variants[0], variants[2], mode="exact") is None


def test_hash_and_exact_mode_agree():
    """Two arrays hash alike exactly when exact mode finds them identical."""
    positive_nan, negative_nan = _nan(0x7FF8000000000000), _nan(0xFFF8000000000000)
    true_as_two = np.array([2, 0, 1], np.uint8).view(bool)
    pairs = [
        (A, A.copy(), True),
        (A, np.nextafter(A, np.inf), False),
        (A, A.astype(">f8"), True),  # the byte order is not part of the value
        (A, np.asfortranarray(A), True),  # nor is the memory layout
        (np.array([0.0]), np.array([-0.0]), False),
        (positive_nan, negative_nan, True),
        (positive_nan, np.array([0.0]), False),
        (np.array([np.inf]), np.array([np.inf]), True),
        (np.array([np.inf]), np.array([-np.inf]), False),
        (np.array(1.5, np.float32), np.array(1.5, np.float32), True),
        (
            np.array(1.5, np.float32),
            np.nextafter(np.float32(1.5), np.float32(2.0)),
            False,
        ),
        (np.array([1, 2, 3]), np.array([1, 2, 3]), True),
        (np.array([1, 2, 3]), np.array([1, 2, 4]), False),
        (np.array([1, 2], ">i4"), np.array([1, 2], "<i4"), True),
        (true_as_two, np.array([True, False, True]), True),
        (np.array([True, False]), np.array([True, True]), False),
        (np.array(["ab", "c"], "<U2"), np.array(["ab", "c"], "<U9"), True),
        (np.array(["ab", "c"]), np.array(["ab", "d"]), False),
        (np.array(["a"]), np.array(["a\x00b"]), False),  # an inner NUL counts
    ]
    for expected, actual, identical in pairs:
        same_hash = entry_hash(expected) == entry_hash(actual)
        exact_none = compare(expected, actual, mode="exact") is None
        assert same_hash is identical, (expected, actual)
        assert exact_none is identical, (expected, actual)


def test_string_width_is_not_part_of_the_dtype():
    """The same strings in arrays of different widths hash and compare alike."""
    narrow = np.array(["ab", "c"], "<U2")
    wide = np.array(["ab", "c"], "<U9")
    assert entry_hash(narrow) == entry_hash(wide)
    assert compare(narrow, wide, mode="exact") is None
    assert compare(narrow, wide, mode="close", rtol=1e-9, atol=1e-12) is None
    assert (
        compare(np.array("ValueError"), np.array("ValueError", "<U32"), mode="exact")
        is None
    )


def test_unsupported_dtypes_are_refused(tmp_path):
    """Hashing, comparing and writing refuse every unsupported dtype."""
    refused = {
        "object": np.array([1.0, None], dtype=object),
        "complex": np.array([1.0 + 2.0j]),
        "bytes": np.array([b"ValueError"]),
        "structured": np.zeros(2, dtype=[("a", "<f8"), ("b", "<i4")]),
        "datetime": np.array(["2026-12-04"], dtype="datetime64[D]"),
        "timedelta": np.array([1], dtype="timedelta64[s]"),
        "longdouble": np.array([1.0], dtype=np.longdouble),
    }
    string_dtype = getattr(getattr(np, "dtypes", None), "StringDType", None)
    if string_dtype is not None:
        refused["variable-width string"] = np.array(["a"], dtype=string_dtype())

    for label, array in refused.items():
        with pytest.raises(TypeError, match="not supported"):
            entry_hash(array)
        with pytest.raises(TypeError, match="not supported"):
            compare(array, array, mode="exact")
        with pytest.raises(TypeError, match="not supported"):
            compare(np.zeros(1), array, mode="close")
        with pytest.raises(TypeError, match="not supported"):
            write_outputs(tmp_path, "float64", OBJ, {"case/value": array})
        with pytest.raises(TypeError, match="not supported"):
            write_inputs(tmp_path, {"x": array})
        assert not any(tmp_path.iterdir()), label


def test_compare_rejects_an_unknown_mode():
    """``mode`` is ``"exact"`` or ``"close"``; anything else is a ValueError."""
    for mode in ("approx", "Exact", ""):
        with pytest.raises(ValueError, match="mode"):
            compare(A, A, mode=mode)


def test_close_mode_compares_integers_booleans_and_strings_exactly():
    """No tolerance loosens the comparison of integers, booleans or strings."""
    loose = {"mode": "close", "rtol": 1.0, "atol": 10.0}
    assert compare(np.array([1, 2, 4]), np.array([1, 2, 5]), **loose) == Difference(
        "", "value", 1, 1.0, 0.25
    )
    assert compare(np.array([1, 2, 4]), np.array([1, 2, 4]), **loose) is None
    flags = compare(np.array([True, False]), np.array([True, True]), **loose)
    assert flags == Difference("", "value", 1, 1.0, INF)
    names = compare(np.array(["ValueError"]), np.array(["TypeError"]), **loose)
    assert names == Difference("", "value", 1, INF, INF)
    assert compare(np.array(["ValueError"]), np.array(["ValueError"]), **loose) is None


def test_difference_fields():
    """The counts and deviations of a difference follow the store's rules."""
    one = compare(
        np.array([1.0, 2.0, 4.0]), np.array([1.0, 2.0, 5.0]), mode="exact", key="k"
    )
    assert one == Difference("k", "value", 1, 1.0, 0.25)

    # The largest deviation is over the whole array, within tolerance or not.
    widest = compare(
        np.array([1.0, 4.0]),
        np.array([1.0 + 5e-10, 5.0]),
        mode="close",
        rtol=1e-9,
        atol=1e-12,
        key="k",
    )
    assert widest == Difference("k", "value", 1, 1.0, 0.25)

    # A deviation from zero is infinitely large relative to it.
    from_zero = compare(np.array([0.0]), np.array([0.5]), mode="exact", key="k")
    assert from_zero == Difference("k", "value", 1, 0.5, INF)

    # The two zeros differ in exact mode but are numerically equal.
    zeros = compare(np.array([0.0, 1.0]), np.array([-0.0, 1.0]), mode="exact", key="k")
    assert zeros == Difference("k", "value", 1, 0.0, 0.0)

    nan_against_number = compare(
        np.array([np.nan, 1.0]),
        np.array([0.0, 1.0]),
        mode="close",
        rtol=1e-9,
        atol=1e-12,
        key="k",
    )
    assert nan_against_number == Difference("k", "value", 1, INF, INF)

    infinity_against_number = compare(
        np.array([np.inf]), np.array([1.0]), mode="exact", key="k"
    )
    assert infinity_against_number == Difference("k", "value", 1, INF, INF)

    shape = compare(np.zeros(3), np.zeros(4), mode="exact", key="k")
    assert shape == Difference("k", "shape", 0, INF, INF)
    dtype = compare(np.zeros(3), np.zeros(3, np.int64), mode="exact", key="k")
    assert dtype == Difference("k", "dtype", 0, INF, INF)


def test_files_are_byte_identical_for_the_same_arrays(tmp_path):
    """Arrays identical in exact mode give the same file, in any order."""
    outputs = {
        "logpdf/p1/value": A,
        "logpdf/p2/value": np.concatenate([_nan(0x7FF8000000000000), A.ravel()]),
        "fit/__error__": np.array("ValueError"),
        "support/value": np.array([True, False]),
    }
    # The same values built otherwise, given in the opposite order.
    same_values = {
        "support/value": np.array([2, 0], np.uint8).view(bool),
        "fit/__error__": np.array("ValueError", "<U32"),
        "logpdf/p2/value": np.concatenate([_nan(0xFFF8000000000001), A.ravel()]).astype(
            ">f8"
        ),
        "logpdf/p1/value": np.asfortranarray(A),
    }
    first, second = tmp_path / "first", tmp_path / "second"
    write_outputs(first, "float64", OBJ, outputs)
    write_outputs(second, "float64", OBJ, same_values)
    path = first / "float64" / f"{OBJ}.npz"
    written = path.read_bytes()
    assert (second / "float64" / f"{OBJ}.npz").read_bytes() == written

    # Writing the same arrays again leaves the file as it was.
    write_outputs(first, "float64", OBJ, outputs)
    assert path.read_bytes() == written

    with zipfile.ZipFile(path) as archive:
        entries = archive.infolist()
    assert [entry.filename for entry in entries] == [
        f"{key}.npy" for key in sorted(outputs)
    ]
    for entry in entries:
        assert entry.date_time == (1980, 1, 1, 0, 0, 0), entry.filename
        assert entry.compress_type == zipfile.ZIP_STORED, entry.filename
        assert entry.create_system == 3, entry.filename
        assert entry.external_attr == 0o100644 << 16, entry.filename

    write_inputs(first, {"b": A, "a": A + 1.0})
    write_inputs(second, {"a": A + 1.0, "b": A})
    assert (first / "inputs.npz").read_bytes() == (second / "inputs.npz").read_bytes()


def test_output_names_cannot_contain_a_slash(tmp_path):
    """The output name is what follows the last ``/``; ``obj`` has no ``/``."""
    value = np.array([1.0])
    with pytest.raises(ValueError, match="never contains '/'"):
        write_outputs(tmp_path, "float64", "univariate/gamma", {"pdf/value": value})
    with pytest.raises(ValueError, match="never contains '/'"):
        read_outputs(tmp_path, "float64", "univariate/gamma")
    with pytest.raises(ValueError, match="no '/'"):
        write_outputs(tmp_path, "float64", OBJ, {"value": value})
    with pytest.raises(ValueError, match="empty"):
        write_outputs(tmp_path, "float64", OBJ, {"logpdf/": value})
    assert not any(tmp_path.iterdir())

    # A case id may hold '/': the key below is the output "value" of the case
    # "logpdf/p1", so the flag of a case "logpdf" does not cover it.
    write_outputs(tmp_path, "float64", OBJ, {"logpdf/p1/value": value})
    assert list(read_outputs(tmp_path, "float64", OBJ)) == ["logpdf/p1/value"]
    with pytest.raises(KeyError, match=re.escape(f"{OBJ}/logpdf/p1")):
        write_manifest(tmp_path, FINGERPRINT, {f"{OBJ}/logpdf": True})
    write_manifest(tmp_path, FINGERPRINT, {f"{OBJ}/logpdf/p1": True})
    assert list(read_manifest(tmp_path)["entries"]) == [
        f"float64/{OBJ}/logpdf/p1/value"
    ]


def test_write_manifest_requires_a_flag_for_every_stored_case(tmp_path):
    """A stored case without a flag is a KeyError naming every such case."""
    write_outputs(
        tmp_path,
        "float64",
        OBJ,
        {
            "logpdf/p1/value": A,
            "logpdf/p1/grad.alpha": A,
            "cdf/value": A,
            "ppf/value": A,
        },
    )
    write_outputs(tmp_path, "float32", OBJ, {"ppf/value": A.astype(np.float32)})
    with pytest.raises(KeyError) as raised:
        write_manifest(tmp_path, FINGERPRINT, {f"{OBJ}/cdf": True})
    message = str(raised.value)
    assert message.count(f"{OBJ}/logpdf/p1") == 1, message
    assert message.count(f"{OBJ}/ppf") == 1, message
    assert f"{OBJ}/cdf" not in message
    assert not (tmp_path / "manifest.json").exists()

    # A flag is a bool; the message names the type it has, NumPy's boolean by its
    # qualified name, so that it does not read "must be a bool, not bool".
    for flag, name in ((1, "int"), (np.True_, f"numpy.{type(np.True_).__qualname__}")):
        with pytest.raises(TypeError, match=re.escape(f"must be a bool, not {name}")):
            write_manifest(
                tmp_path,
                FINGERPRINT,
                {f"{OBJ}/logpdf/p1": True, f"{OBJ}/cdf": flag, f"{OBJ}/ppf": True},
            )
    assert not (tmp_path / "manifest.json").exists()


def test_write_manifest_ignores_flags_of_cases_not_stored(tmp_path):
    """Flags of cases that are not stored are ignored."""
    write_outputs(tmp_path, "float64", OBJ, {"cdf/value": A})
    flags = {
        f"{OBJ}/cdf": False,
        f"{OBJ}/fit/mle": True,
        "univariate.normal/cdf": True,
    }
    write_manifest(tmp_path, FINGERPRINT, flags)
    assert read_manifest(tmp_path)["entries"] == {
        f"float64/{OBJ}/cdf/value": {
            "hash": entry_hash(A),
            "dtype": "float64",
            "shape": [2, 3],
            "portable": False,
        }
    }


def test_manifest_digest_ignores_line_endings(tmp_path):
    """CRLF line endings keep the digest of a manifest.

    The repository's data folder pins its manifest to line feeds; a manifest outside
    it may have been given CRLF endings by a checkout or a tool.
    """
    write_inputs(tmp_path, {f"{OBJ}/x": A})
    write_outputs(
        tmp_path,
        "float64",
        OBJ,
        {"cdf/value": A, "fit/__error__": np.array("ValueError")},
    )
    flags = {f"{OBJ}/cdf": True, f"{OBJ}/fit": False}
    write_manifest(tmp_path, FINGERPRINT, flags)
    path = tmp_path / "manifest.json"
    raw = path.read_bytes()
    digest = manifest_digest(tmp_path)
    assert re.fullmatch("[0-9a-f]{64}", digest)
    assert digest != hashlib.sha256(raw).hexdigest()

    path.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert path.read_bytes() != raw
    assert manifest_digest(tmp_path) == digest

    # A change of content does change it.
    write_manifest(tmp_path, FINGERPRINT, {**flags, f"{OBJ}/cdf": False})
    assert manifest_digest(tmp_path) != digest


def test_verify_store_reports_missing_and_unexpected(tmp_path):
    """Entries without an array are missing, arrays without an entry unexpected."""
    write_inputs(tmp_path, {"x": A})
    write_outputs(tmp_path, "float64", OBJ, {"cdf/value": A, "pdf/value": A})
    write_outputs(tmp_path, "float32", OBJ, {"cdf/value": A.astype(np.float32)})
    write_manifest(
        tmp_path,
        FINGERPRINT,
        {f"{OBJ}/cdf": True, f"{OBJ}/pdf": True, f"{OBJ}/ppf": True},
    )
    assert verify_store(tmp_path) == []

    write_outputs(tmp_path, "float64", OBJ, {"cdf/value": A, "ppf/value": A})
    (tmp_path / "float32" / f"{OBJ}.npz").unlink()
    write_inputs(tmp_path, {"x": A, "y": A})
    assert verify_store(tmp_path) == [
        Difference(f"float32/{OBJ}/cdf/value", "missing", 0, INF, INF),
        Difference(f"float64/{OBJ}/pdf/value", "missing", 0, INF, INF),
        Difference(f"float64/{OBJ}/ppf/value", "unexpected", 0, INF, INF),
        Difference("inputs/y", "unexpected", 0, INF, INF),
    ]


def test_diff_manifests_lists_flag_and_fingerprint_changes(tmp_path):
    """A changed flag and each changed fingerprint field give a line."""
    write_outputs(
        tmp_path, "float64", OBJ, {"cdf/value": A, "pdf/value": A, "rvs/value": A}
    )
    write_manifest(
        tmp_path,
        FINGERPRINT,
        {f"{OBJ}/cdf": True, f"{OBJ}/pdf": True, f"{OBJ}/rvs": True},
    )
    old = read_manifest(tmp_path)
    write_outputs(
        tmp_path,
        "float64",
        OBJ,
        {"cdf/value": A, "pdf/value": A, "rvs/value": np.nextafter(A, np.inf)},
    )
    newer = dataclasses.replace(FINGERPRINT, machine="arm64", jax="0.10.3")
    write_manifest(
        tmp_path,
        newer,
        {f"{OBJ}/cdf": True, f"{OBJ}/pdf": False, f"{OBJ}/rvs": False},
    )
    new = read_manifest(tmp_path)

    # A flag that changes with the hash is listed too, so that a weakened
    # comparison never hides behind a changed value.
    assert diff_manifests(old, new) == [
        "fingerprint machine: x86_64 -> arm64",
        "fingerprint jax: 0.10.2 -> 0.10.3",
        f"portable float64/{OBJ}/pdf/value",
        f"changed float64/{OBJ}/rvs/value",
        f"portable float64/{OBJ}/rvs/value",
    ]
    assert diff_manifests(old, old) == []


def test_store_imports_only_the_standard_library_and_numpy():
    """``store.py`` imports the standard library and NumPy and nothing else."""
    source_file = inspect.getsourcefile(compare)
    assert source_file is not None
    tree = ast.parse(Path(source_file).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module is not None, ast.dump(node)
            imported.add(node.module.partition(".")[0])
    assert "numpy" in imported
    assert imported - {"numpy"} <= sys.stdlib_module_names, imported
    called = {
        node.func.id if isinstance(node.func, ast.Name) else node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name | ast.Attribute)
    }
    assert not called & {"__import__", "import_module"}


# The manifest's layout, the fingerprint, refusals, atomic replacement and the
# floating-point safety of the comparison.


def test_manifest_layout_and_line_endings(tmp_path):
    """The manifest's fields, key order, indent, encoding and line endings."""
    x = np.linspace(0.5, 4.0, 8)
    error = np.array("ValueError")
    write_inputs(tmp_path, {f"{OBJ}/x": x})
    write_outputs(
        tmp_path, "float64", OBJ, {"logpdf/p1/value": A, "fit/__error__": error}
    )
    write_outputs(tmp_path, "float32", OBJ, {"logpdf/p1/value": A.astype(np.float32)})
    write_manifest(
        tmp_path, FINGERPRINT, {f"{OBJ}/logpdf/p1": True, f"{OBJ}/fit": False}
    )

    text = (tmp_path / "manifest.json").read_bytes().decode("ascii")
    assert "\r" not in text
    assert text.endswith("}\n") and not text.endswith("\n\n")
    manifest = json.loads(text)
    assert text == json.dumps(manifest, sort_keys=True, indent=2) + "\n"
    assert manifest == {
        "version": 1,
        "fingerprint": dataclasses.asdict(FINGERPRINT),
        "entries": {
            f"inputs/{OBJ}/x": {
                "hash": entry_hash(x),
                "dtype": "float64",
                "shape": [8],
            },
            f"float64/{OBJ}/logpdf/p1/value": {
                "hash": entry_hash(A),
                "dtype": "float64",
                "shape": [2, 3],
                "portable": True,
            },
            f"float64/{OBJ}/fit/__error__": {
                "hash": entry_hash(error),
                "dtype": "str",
                "shape": [],
                "portable": False,
            },
            f"float32/{OBJ}/logpdf/p1/value": {
                "hash": entry_hash(A.astype(np.float32)),
                "dtype": "float32",
                "shape": [2, 3],
                "portable": True,
            },
        },
    }
    assert read_manifest(tmp_path) == manifest


def test_current_fingerprint_reads_platform_and_package_versions():
    """The fingerprint names the platform and the installed versions."""
    fingerprint = current_fingerprint()
    assert fingerprint == Fingerprint(
        system=platform.system(),
        machine=platform.machine(),
        release=platform.release(),
        cpus=str(os.cpu_count() or 0),
        python=platform.python_version(),
        jax=importlib.metadata.version("jax"),
        jaxlib=importlib.metadata.version("jaxlib"),
        numpy=importlib.metadata.version("numpy"),
    )
    assert fingerprint.numpy == np.__version__
    assert fingerprint.python.startswith(".".join(map(str, sys.version_info[:3])))
    for value in dataclasses.asdict(fingerprint).values():
        assert isinstance(value, str) and value


def test_fingerprint_tells_two_machines_of_one_platform_apart(tmp_path, monkeypatch):
    """The fingerprint names the system's release and the number of logical CPUs.

    Two machines of one system and architecture may still compute differently:
    another release of the system brings another math library, and another number
    of cores another partition of the work between threads.
    """
    assert [field.name for field in dataclasses.fields(Fingerprint)] == [
        "system",
        "machine",
        "release",
        "cpus",
        "python",
        "jax",
        "jaxlib",
        "numpy",
    ]
    fingerprint = current_fingerprint()
    assert fingerprint.release == platform.release()
    assert fingerprint.cpus == str(os.cpu_count() or 0)
    # A platform that does not report its CPUs gives "0".
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert current_fingerprint().cpus == "0"
    monkeypatch.undo()

    write_outputs(tmp_path, "float64", OBJ, {"cdf/value": A})
    flags = {f"{OBJ}/cdf": True}
    write_manifest(tmp_path, dataclasses.replace(FINGERPRINT, cpus="18"), flags)
    old = read_manifest(tmp_path)
    path = tmp_path / "manifest.json"
    refused = "the fingerprint must have exactly the string fields"
    for field in ("release", "cpus"):
        lacking = {k: v for k, v in old["fingerprint"].items() if k != field}
        path.write_text(json.dumps({**old, "fingerprint": lacking}), encoding="utf-8")
        with pytest.raises(ValueError, match=refused):
            read_manifest(tmp_path)
    as_number = {**old["fingerprint"], "cpus": 18}
    path.write_text(json.dumps({**old, "fingerprint": as_number}), encoding="utf-8")
    with pytest.raises(ValueError, match=refused):
        read_manifest(tmp_path)

    write_manifest(tmp_path, dataclasses.replace(FINGERPRINT, cpus="3"), flags)
    assert diff_manifests(old, read_manifest(tmp_path)) == ["fingerprint cpus: 18 -> 3"]


def test_writers_refuse_empty_mappings_and_unknown_precisions(tmp_path):
    """Empty mappings, an empty store and unknown precisions are ValueErrors."""
    with pytest.raises(ValueError, match="empty"):
        write_outputs(tmp_path, "float64", OBJ, {})
    with pytest.raises(ValueError, match="empty"):
        write_inputs(tmp_path, {})
    for precision in ("float16", "Float64", ""):
        with pytest.raises(ValueError, match="precision"):
            write_outputs(tmp_path, precision, OBJ, {"cdf/value": A})
        with pytest.raises(ValueError, match="precision"):
            read_outputs(tmp_path, precision, OBJ)
    with pytest.raises(ValueError, match="nothing is stored"):
        write_manifest(tmp_path, FINGERPRINT, {})
    assert not any(tmp_path.iterdir())


def test_verify_store_requires_a_manifest(tmp_path):
    """A store without a manifest cannot be verified."""
    write_outputs(tmp_path, "float64", OBJ, {"cdf/value": A})
    with pytest.raises(FileNotFoundError):
        verify_store(tmp_path)
    with pytest.raises(FileNotFoundError):
        read_manifest(tmp_path)
    with pytest.raises(FileNotFoundError):
        manifest_digest(tmp_path)


def test_interrupted_write_keeps_the_previous_file(tmp_path, monkeypatch):
    """A write stopped before its file is moved into place changes nothing."""
    write_outputs(tmp_path, "float64", OBJ, {"cdf/value": A})
    write_manifest(tmp_path, FINGERPRINT, {f"{OBJ}/cdf": True})
    outputs_file = tmp_path / "float64" / f"{OBJ}.npz"
    manifest_file = tmp_path / "manifest.json"
    outputs_before = outputs_file.read_bytes()
    manifest_before = manifest_file.read_bytes()

    def interrupted(source: object, destination: object) -> None:
        raise _Interrupted

    monkeypatch.setattr(os, "replace", interrupted)
    with pytest.raises(_Interrupted):
        write_outputs(tmp_path, "float64", OBJ, {"cdf/value": A + 1.0})
    with pytest.raises(_Interrupted):
        write_manifest(
            tmp_path, dataclasses.replace(FINGERPRINT, jax="9"), {f"{OBJ}/cdf": False}
        )
    monkeypatch.undo()

    assert outputs_file.read_bytes() == outputs_before
    assert manifest_file.read_bytes() == manifest_before
    assert sorted(path.name for path in outputs_file.parent.iterdir()) == [
        outputs_file.name
    ]
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "float64",
        "manifest.json",
    ]


def test_files_are_read_without_pickle(tmp_path):
    """A stored object array or a pickle is refused, never unpickled."""
    folder = tmp_path / "float64"
    folder.mkdir()
    np.savez(folder / f"{OBJ}.npz", **{"cdf/value": np.array([{"a": 1}], dtype=object)})
    with pytest.raises(ValueError, match="allow_pickle"):
        read_outputs(tmp_path, "float64", OBJ)
    (tmp_path / "inputs.npz").write_bytes(pickle.dumps({"x": 1}))
    with pytest.raises(ValueError, match="pickle"):
        read_inputs(tmp_path)


def test_readers_return_the_canonical_form_of_an_archive_written_elsewhere(tmp_path):
    """An archive the store did not write is read back in canonical form.

    Its arrays are big-endian, one holds a negative NaN with a payload, and a string
    array is wider than its longest element: each is returned as the store would
    have written it, so its hash is the hash of what was written.
    """
    payload_nan = _nan(0xFFF8_0000_0000_0001)[0]
    written = {
        "cdf/value": np.array([1.5, payload_nan, -0.0], ">f8"),
        "rvs/value": np.array([1, -2], ">i4"),
        "fit/__error__": np.array(["ValueError"], "<U20"),
    }
    folder = tmp_path / "float64"
    folder.mkdir()
    np.savez(folder / f"{OBJ}.npz", **written)
    np.savez(tmp_path / "inputs.npz", x=written["cdf/value"])
    loaded = read_outputs(tmp_path, "float64", OBJ)
    canonical_nan = np.array([0x7FF8_0000_0000_0000], "<u8")
    assert loaded["cdf/value"].dtype == np.dtype("<f8")
    assert loaded["cdf/value"][1:2].view("<u8").tolist() == canonical_nan.tolist()
    assert np.signbit(loaded["cdf/value"][2])
    assert loaded["rvs/value"].dtype == np.dtype("<i4")
    assert loaded["rvs/value"].tolist() == [1, -2]
    assert loaded["fit/__error__"].dtype == np.dtype("<U10")
    assert read_inputs(tmp_path)["x"].tobytes() == loaded["cdf/value"].tobytes()
    for key, array in written.items():
        assert entry_hash(loaded[key]) == entry_hash(array), key


def test_verify_store_reports_dtype_and_shape_changes(tmp_path):
    """A stored array whose dtype or shape changed is reported as such."""
    write_outputs(
        tmp_path, "float64", OBJ, {"cdf/value": A, "pdf/value": A, "ppf/value": A}
    )
    write_manifest(
        tmp_path,
        FINGERPRINT,
        {f"{OBJ}/cdf": True, f"{OBJ}/pdf": True, f"{OBJ}/ppf": True},
    )
    write_outputs(
        tmp_path,
        "float64",
        OBJ,
        {
            "cdf/value": A.astype(np.float32),
            "pdf/value": A.reshape(3, 2),
            "ppf/value": A,
        },
    )
    assert verify_store(tmp_path) == [
        Difference(f"float64/{OBJ}/cdf/value", "dtype", 0, INF, INF),
        Difference(f"float64/{OBJ}/pdf/value", "shape", 0, INF, INF),
    ]


def test_store_precisions_match_the_test_run_precisions():
    """The store's precisions are the precisions a test run can have."""
    assert PRECISIONS == RUN_PRECISIONS == ("float64", "float32")


def test_read_manifest_refuses_malformed_manifests(tmp_path):
    """Duplicate keys, an unknown version and malformed entries are refused."""
    write_outputs(tmp_path, "float64", OBJ, {"cdf/value": A})
    write_manifest(tmp_path, FINGERPRINT, {f"{OBJ}/cdf": True})
    path = tmp_path / "manifest.json"
    manifest = read_manifest(tmp_path)
    key = f"float64/{OBJ}/cdf/value"
    entry = manifest["entries"][key]
    fingerprint = json.dumps(manifest["fingerprint"])
    without_flag = {"hash": entry["hash"], "dtype": "float64", "shape": [2, 3]}
    # Each malformed manifest, with the reason it must be refused for.
    malformed = [
        # A key given twice, as a careless merge of two recordings leaves it.
        (
            f'{{"version": 1, "fingerprint": {fingerprint}, '
            f'"entries": {{"{key}": {json.dumps(entry)}, '
            f'"{key}": {json.dumps(entry)}}}}}',
            "twice",
        ),
        (json.dumps({**manifest, "version": 2}), "version 2"),
        (
            json.dumps({**manifest, "entries": {key: without_flag}}),
            "must have exactly the fields dtype, hash, portable, shape",
        ),
        (
            json.dumps({**manifest, "entries": {key: {**entry, "comment": "x"}}}),
            "must have exactly the fields dtype, hash, portable, shape",
        ),
        (
            json.dumps({**manifest, "entries": {key: {**entry, "hash": "abc"}}}),
            "malformed hash",
        ),
        (
            json.dumps(
                {**manifest, "entries": {key: {**entry, "dtype": "complex128"}}}
            ),
            "unknown dtype",
        ),
        (
            json.dumps({**manifest, "entries": {f"float16/{OBJ}/cdf/value": entry}}),
            "not the key of a stored array",
        ),
        # No entry: a manifest of nothing would verify an empty root.
        (json.dumps({**manifest, "entries": {}}), "has no entries"),
    ]
    for text, reason in malformed:
        path.write_bytes(text.encode("utf-8"))
        with pytest.raises(ValueError, match=reason):
            read_manifest(tmp_path)

    with pytest.raises(ValueError, match="version 2"):
        diff_manifests(manifest, {**manifest, "version": 2})
    with pytest.raises(ValueError, match="has no entries"):
        diff_manifests(manifest, {**manifest, "entries": {}})

    # An empty manifest over an empty root is refused, not an intact store.
    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / "manifest.json").write_text(
        json.dumps({**manifest, "entries": {}}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="has no entries"):
        verify_store(empty)


def test_read_manifest_file_reads_a_manifest_under_any_name(tmp_path):
    """A manifest file under any name is read, and refused, as the store's own is."""
    root = tmp_path / "store"
    write_outputs(root, "float64", OBJ, {"cdf/value": A})
    write_manifest(root, FINGERPRINT, {f"{OBJ}/cdf": True})
    own = root / "manifest.json"
    copy = tmp_path / "recorded elsewhere.json"
    copy.write_bytes(own.read_bytes())
    assert read_manifest_file(copy) == read_manifest(root)

    manifest = read_manifest(root)
    key = f"float64/{OBJ}/cdf/value"
    entry = json.dumps(manifest["entries"][key])
    fingerprint = json.dumps(manifest["fingerprint"])
    duplicated = (
        f'{{"version": 1, "fingerprint": {fingerprint}, '
        f'"entries": {{"{key}": {entry}, "{key}": {entry}}}}}'
    )
    for text in (duplicated, json.dumps({**manifest, "version": 2})):
        own.write_text(text, encoding="utf-8")
        copy.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError) as through_root:
            read_manifest(root)
        with pytest.raises(ValueError) as through_file:
            read_manifest_file(copy)
        # The same reason, each message naming the file it read.
        reason = str(through_root.value).removeprefix(f"{own}: ")
        assert reason != str(through_root.value)
        assert str(through_file.value) == f"{copy}: {reason}"

    with pytest.raises(FileNotFoundError):
        read_manifest_file(tmp_path / "missing.json")


def test_stored_objects_lists_one_precision(tmp_path):
    """The objects stored in one precision, sorted, and only those."""
    for obj in ("univariate.normal", f"{OBJ}-ratio", OBJ, "special.kv"):
        write_outputs(tmp_path, "float64", obj, {"case/value": A})
    write_outputs(tmp_path, "float32", "timeseries.GARCH", {"case/value": A})
    # Files that are not archives, such as one a file browser leaves, are not listed.
    (tmp_path / "float64" / ".DS_Store").write_bytes(b"")
    # Sorted by object name, although the file of "univariate.gamma-ratio" sorts
    # before that of "univariate.gamma": '-' comes before '.'.
    assert stored_objects(tmp_path, "float64") == [
        "special.kv",
        "univariate.gamma",
        "univariate.gamma-ratio",
        "univariate.normal",
    ]
    assert stored_objects(tmp_path, "float32") == ["timeseries.GARCH"]
    assert stored_objects(tmp_path / "nothing here", "float64") == []
    with pytest.raises(ValueError, match="precision"):
        stored_objects(tmp_path, "float16")
    # An entry named like an object's file that is not a file is refused, not
    # listed: the store never makes a folder there.
    folder = tmp_path / "float64" / "univariate.folder.npz"
    folder.mkdir()
    with pytest.raises(ValueError, match="it is a folder or another entry"):
        stored_objects(tmp_path, "float64")
    folder.rmdir()
    # An archive that is not an object's file is refused, as everywhere else.
    for name in ("not an object.npz", "nul.gamma.npz"):
        stray = tmp_path / "float64" / name
        stray.write_bytes(b"")
        with pytest.raises(ValueError, match="not an object name"):
            stored_objects(tmp_path, "float64")
        stray.unlink()


def test_remove_outputs_deletes_one_object(tmp_path):
    """Removing one object's outputs leaves everything else, the manifest included."""
    write_outputs(tmp_path, "float64", OBJ, {"cdf/value": A, "pdf/value": A})
    write_outputs(tmp_path, "float32", OBJ, {"cdf/value": A.astype(np.float32)})
    write_outputs(tmp_path, "float64", "univariate.normal", {"cdf/value": A})
    flags = {f"{OBJ}/cdf": True, f"{OBJ}/pdf": True, "univariate.normal/cdf": True}
    write_manifest(tmp_path, FINGERPRINT, flags)
    manifest = (tmp_path / "manifest.json").read_bytes()

    remove_outputs(tmp_path, "float64", OBJ)
    assert not (tmp_path / "float64" / f"{OBJ}.npz").exists()
    assert (tmp_path / "float32" / f"{OBJ}.npz").exists()
    assert stored_objects(tmp_path, "float64") == ["univariate.normal"]
    # The manifest is the caller's to write again; until then the check reports
    # the removed arrays as missing.
    assert (tmp_path / "manifest.json").read_bytes() == manifest
    assert verify_store(tmp_path) == [
        Difference(f"float64/{OBJ}/cdf/value", "missing", 0, INF, INF),
        Difference(f"float64/{OBJ}/pdf/value", "missing", 0, INF, INF),
    ]
    with pytest.raises(FileNotFoundError):
        remove_outputs(tmp_path, "float64", OBJ)

    # The name checks of write_outputs apply: a name that differs only in letter
    # case never removes the other object's file.
    with pytest.raises(ValueError, match="letter case"):
        remove_outputs(tmp_path, "float64", "univariate.Normal")
    with pytest.raises(ValueError, match="never contains '/'"):
        remove_outputs(tmp_path, "float64", "univariate/normal")
    with pytest.raises(ValueError, match="precision"):
        remove_outputs(tmp_path, "float16", "univariate.normal")
    assert stored_objects(tmp_path, "float64") == ["univariate.normal"]


def test_case_of_splits_at_the_last_slash():
    """The case of an outputs key is everything before its last ``/``."""
    assert case_of("logpdf/p1/value") == "logpdf/p1"
    assert case_of("support/value") == "support"
    assert case_of("fit/params.mu") == "fit"
    with pytest.raises(ValueError, match="no '/'"):
        case_of("value")
    with pytest.raises(ValueError, match="empty"):
        case_of("logpdf/")


def test_writers_refuse_names_that_would_not_survive_storage(tmp_path):
    """Names that storage would alter, or that would break a line, are refused.

    The zip format alters some names, and NumPy's reader others.  An object name
    that only resembles a name Windows reserves for a device is accepted.
    """
    value = np.array([1.0])
    # Each name with the reason it is refused for.  The reasons are matched: the
    # zip module raises a ValueError of its own (UnicodeEncodeError) for a name
    # without a UTF-8 form, so a bare ValueError would not show that the store
    # refuses it first.
    control = "a backslash or a control character"
    empty = "empty or has an empty part between slashes"
    for key, reason in (
        ("case/out\x00put", control),  # the zip format cuts a name at a NUL
        ("case\\name/value", control),  # and turns a backslash into '/' on Windows
        ("case/new\nline", control),
        ("case//value", empty),
        ("/case/value", empty),
        ("case/\ud800", "has no UTF-8 form"),
    ):
        with pytest.raises(ValueError, match=re.escape(reason)):
            write_outputs(tmp_path, "float64", OBJ, {key: value})
    for name, reason in (
        ("x\x00", control),
        ("a\\b", control),
        ("", empty),
        ("a//b", empty),
        ("a/", empty),
        ("x/\ud800", "has no UTF-8 form"),
    ):
        with pytest.raises(ValueError, match=re.escape(reason)):
            write_inputs(tmp_path, {name: value})
    for obj in ("", ".", "..", ".hidden", "a b", "univariate\\gamma", "gamma:pdf"):
        with pytest.raises(ValueError, match="must be made of ASCII letters"):
            write_outputs(tmp_path, "float64", obj, {"case/value": value})
    # Windows cannot create a file named after a device, whatever its extension
    # and letter case; a name that only begins with one is an ordinary name.
    for obj in ("con", "PRN.x", "Aux.normal", "nul.gamma", "COM0.a", "lpt9.b"):
        with pytest.raises(ValueError, match="Windows reserves for a device"):
            write_outputs(tmp_path, "float64", obj, {"case/value": value})
    for obj in ("con", "LPT1.normal"):
        with pytest.raises(ValueError, match="Windows reserves for a device"):
            remove_outputs(tmp_path, "float64", obj)

    # NumPy's reader drops '.npy' from the end of a member name, so beside the
    # key "c/x" the key "c/x.npy" would be read back with the array of "c/x".
    with pytest.raises(ValueError, match=r"'c/x\.npy' ends in '\.npy'"):
        write_outputs(tmp_path, "float64", OBJ, {"c/x": value, "c/x.npy": 2 * value})
    with pytest.raises(ValueError, match=r"'x\.npy' ends in '\.npy'"):
        write_inputs(tmp_path, {"x": value, "x.npy": 2 * value})
    assert not any(tmp_path.iterdir())

    # The part before the first '.' is the whole device name, so a name that only
    # begins with one, ends with one after a '.', or has another digit, is accepted.
    names = ("console.x", "conx", "com10.a", "lpt10.b", "nul_x.gamma", "univariate.con")
    for obj in names:
        write_outputs(tmp_path, "float64", obj, {"case/value": value})
    assert stored_objects(tmp_path, "float64") == sorted(names)


def test_readers_refuse_an_archive_with_a_name_ending_in_npy(tmp_path):
    """An archive holding a name that ends in ``.npy`` is refused, not misread.

    NumPy's reader drops ``.npy`` from the end of every member name and also
    answers to the raw member names, so in an archive with the keys ``c/x`` and
    ``c/x.npy``, as :func:`numpy.savez` writes them, the key ``c/x.npy`` reads
    back the array of ``c/x``.
    """
    first, second = np.array([1.0, 2.0, 3.0]), np.array([10.0, 20.0, 30.0])
    write_outputs(tmp_path, "float64", OBJ, {"c/x": first})
    write_inputs(tmp_path, {"x": first})
    write_manifest(tmp_path, FINGERPRINT, {f"{OBJ}/c": True})
    np.savez(tmp_path / "float64" / f"{OBJ}.npz", **{"c/x": first, "c/x.npy": second})
    np.savez(tmp_path / "inputs.npz", **{"x": first, "x.npy": second})

    with pytest.raises(ValueError, match=r"'c/x\.npy' ends in '\.npy'"):
        read_outputs(tmp_path, "float64", OBJ)
    with pytest.raises(ValueError, match=r"'x\.npy' ends in '\.npy'"):
        read_inputs(tmp_path)
    # The manifest and the check read the files the same way.  The inputs file is
    # read first, so it is made whole again before the second pair of checks: they
    # then reach the outputs file alone.
    for damaged in (r"'x\.npy' ends in '\.npy'", r"'c/x\.npy' ends in '\.npy'"):
        with pytest.raises(ValueError, match=damaged):
            write_manifest(tmp_path, FINGERPRINT, {f"{OBJ}/c": True})
        with pytest.raises(ValueError, match=damaged):
            verify_store(tmp_path)
        write_inputs(tmp_path, {"x": first})


def test_object_names_that_differ_only_in_case_are_refused(tmp_path, monkeypatch):
    """Objects whose names differ only in letter case cannot share a folder.

    A file system that ignores case, the default on macOS and Windows, would hold
    their two files as one, and the library exports such pairs of names.
    """
    twin = "univariate.Gamma"
    write_outputs(tmp_path, "float64", OBJ, {"cdf/value": A})
    folder = tmp_path / "float64"
    stored = (folder / f"{OBJ}.npz").read_bytes()
    with pytest.raises(ValueError, match="letter case"):
        write_outputs(tmp_path, "float64", twin, {"cdf/value": A + 1.0})
    with pytest.raises(ValueError, match="letter case"):
        read_outputs(tmp_path, "float64", twin)
    assert sorted(path.name for path in folder.iterdir()) == [f"{OBJ}.npz"]
    assert (folder / f"{OBJ}.npz").read_bytes() == stored
    write_manifest(tmp_path, FINGERPRINT, {f"{OBJ}/cdf": True})

    # A file system that respects case, as on Linux, can hold both files; the
    # listing below is the one such a folder gives.
    listing = type(folder).iterdir

    def listing_with_twin(path: Path) -> Iterator[Path]:
        yield from listing(path)
        if path == folder:
            yield folder / f"{twin}.npz"

    monkeypatch.setattr(type(folder), "iterdir", listing_with_twin)
    flags = {f"{OBJ}/cdf": True, f"{twin}/cdf": True}
    with pytest.raises(ValueError, match="letter case"):
        write_manifest(tmp_path, FINGERPRINT, flags)
    with pytest.raises(ValueError, match="letter case"):
        verify_store(tmp_path)


def test_compare_raises_no_floating_point_error_at_the_extremes():
    """No pair of float64 values makes ``compare`` warn, even if warnings raise."""
    values = [0.0, -0.0, 5e-324, 2.2e-308, 1.0, 1.7e308, -1.7e308, np.inf, -np.inf]
    values.append(np.nan)
    settings = (("exact", 0.0, 0.0), ("close", 1e-9, 1e-12), ("close", 0.5, 0.0))
    with np.errstate(all="raise"):
        for stored in values:
            for produced in values:
                for mode, rtol, atol in settings:
                    difference = compare(
                        np.array([stored]),
                        np.array([produced]),
                        mode=mode,
                        rtol=rtol,
                        atol=atol,
                    )
                    if difference is not None:
                        assert not math.isnan(difference.max_abs)
                        assert not math.isnan(difference.max_rel)


def test_close_mode_requires_finite_non_negative_tolerances():
    """Close mode refuses a negative or non-finite tolerance; exact mode ignores it."""
    for rtol, atol in ((-1e-9, 0.0), (0.0, -1e-12), (math.nan, 0.0), (0.0, math.inf)):
        with pytest.raises(ValueError, match="tol"):
            compare(A, A, mode="close", rtol=rtol, atol=atol)
    assert compare(A, A, mode="exact", rtol=-1.0, atol=math.nan) is None
