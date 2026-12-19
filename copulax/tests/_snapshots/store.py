"""A hashed store for recorded outputs of the library, and the comparison of two arrays.

The store holds the outputs of the library's public methods as they were recorded, so
that a later restructuring can be shown to change nothing and a later fix can be shown
to change exactly what it meant to.  Two statements are therefore the same statement
everywhere in this module: "the hashes are equal" and "the arrays are identical in
exact mode".

Layout
------
Everything lives under one root folder::

    inputs.npz             the inputs, shared by both precisions
    float64/<obj>.npz      the outputs of one object, e.g. float64/univariate.gamma.npz
    float32/<obj>.npz
    manifest.json          the fingerprint, and one entry per stored array

The keys inside an outputs file are ``"<case_id>/<output>"``.  A case id may contain
``/`` (``logpdf/p1``); an output name never does, so the case of a key is everything
before its last ``/``, which :func:`case_of` returns.  Nested results use ``.`` inside
the output name.  No key or input name ends in ``.npy``: NumPy's reader drops that
suffix from the names in an archive, so such a key would be read back with another
key's array.  An object name never contains ``/`` either: it is a file name made of
ASCII letters, digits, ``_``, ``.`` and ``-``, and its part before the first ``.`` is
not a name that Windows reserves for a device (``CON``, ``PRN``, ``AUX``, ``NUL``,
``COM0`` to ``COM9`` and ``LPT0`` to ``LPT9``, in any letter case), since Windows
cannot create such a file whatever its extension.  Two object names that differ only in
letter case, such as ``univariate.Gamma`` and ``univariate.gamma`` (the library exports
both), cannot share a precision folder, because a file system that ignores case, the
default on macOS and Windows, would hold their files as one.  A case that raises is
stored as one output named ``__error__`` that holds the exception's type name as a
string array, so that "raises today" is itself recorded.

Full keys, as :class:`Difference` and the manifest use them, are
``"<precision>/<obj>/<case_id>/<output>"`` for outputs and ``"inputs/<name>"`` for
inputs.  They are built from their parts and never split back into them.

Supported arrays
----------------
Floating point (``float16``, ``float32`` and ``float64``), signed and unsigned integers,
booleans and unicode strings, of any shape including 0-d.  Everything else is refused
with :class:`TypeError`: object, complex, bytes, structured, datetime and timedelta
arrays, NumPy's variable-width ``StringDType``, and ``numpy.longdouble``, whose size and
format depend on the platform.  Every array passes through :func:`numpy.asarray` first,
so lists, scalars and JAX arrays are accepted.

Canonical form
--------------
The hash, the exact mode and the files share one canonical form of an array:

- its dtype is named as NumPy names it without byte order (``float64``, ``int32``,
  ``bool``), and ``str`` for every string array whatever its width;
- numeric and boolean data are little-endian and in C order, every NaN, whatever its
  sign or payload, is one canonical NaN (positive, quiet, payload zero), and every
  boolean is the byte 0 or 1; ``+0.0`` and ``-0.0`` stay different;
- string data are the elements themselves: a string array is held at the width of its
  longest element, so its width carries nothing of its own.

NaNs are found and replaced by integer operations on the bit patterns, so that no
floating-point operation ever meets a signalling NaN.

Comparison
----------
:func:`compare` checks the dtype name, then the shape, then the values.  Exact mode asks
for equal canonical forms.  Close mode accepts ``|actual - expected| <= atol + rtol *
|expected|`` elementwise for floating arrays, computed in float64: NaN matches NaN, an
infinity matches only the same infinity, and the two zeros are equal.  Integer, boolean
and string arrays are compared exactly in both modes.  ``expected`` is what is stored,
``actual`` what was produced now.

Files
-----
A file holds exactly the mapping it was last written with, in canonical form.  Nothing
in it depends on the time of day, the platform's defaults or the order of the
mapping: the members are sorted by key and stored uncompressed, each in version 1.0
of NumPy's format, and every zip field that would carry the time or a default of the
platform is fixed.  Its bytes are still those that NumPy's and :mod:`zipfile`'s
writers give, which other versions of them may lay out otherwise, so no check reads
the bytes of an archive: :func:`verify_store` hashes the arrays it holds, and
:func:`compare` compares them.  A file is written under a temporary name in its own
folder and then moved into place, so an interrupted recording never leaves half a
file.  Nothing is pickled, on writing or on reading.  The files are ordinary ``.npz``
archives that :func:`numpy.load` reads.  :func:`stored_objects` lists the objects
stored in a precision and :func:`remove_outputs` deletes the file of one, so that a
recording can remove the files of objects that no longer have a case without
building a file name itself.

Manifest
--------
``manifest.json`` holds ``{"version": 1, "fingerprint": {...}, "entries": {<full key>:
{"hash", "dtype", "shape", "portable"}}}``, where an ``inputs/...`` entry has no
``portable`` field.  It is written with sorted keys, an indent of two spaces, in ASCII
(which is UTF-8), with a line feed ending every line on every platform, the last one
included.  :func:`manifest_digest` is computed from its content, not from its bytes,
because a manifest outside the repository's ``data`` folder (whose ``.gitattributes``
pins its manifest to line feeds) may have been given other line endings by a checkout
or a tool.

The fingerprint (:class:`Fingerprint`) names the system, the machine, the release of
the operating system, the number of logical CPUs and the versions of Python, ``jax``,
``jaxlib`` and ``numpy``, each as a string.  The automatic mode of ``check`` compares
outputs bit for bit when six of these fields (all but the versions of Python and
``numpy``) equal the recording's, and within tolerance otherwise; exact mode, when it
is asked for, compares bit for bit in any environment.  Two machines of one system
and architecture may still compute differently, which is why the release and the
number of CPUs are among the six.  :func:`read_manifest` reads a store's own
manifest and :func:`read_manifest_file` a manifest under any file name, with the same
checks, so that two manifests given as files can be compared with
:func:`diff_manifests`.
"""

import dataclasses
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import re
import stat
import uuid
import zipfile
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "CLOSE_TOLERANCE",
    "PRECISIONS",
    "Difference",
    "Fingerprint",
    "case_of",
    "compare",
    "current_fingerprint",
    "diff_manifests",
    "entry_hash",
    "manifest_digest",
    "read_inputs",
    "read_manifest",
    "read_manifest_file",
    "read_outputs",
    "remove_outputs",
    "stored_objects",
    "verify_store",
    "write_inputs",
    "write_manifest",
    "write_outputs",
]

#: The precisions outputs are recorded in, each in a folder of its own.  They are
#: the precisions a test run can have (``copulax/tests/_precision.py``).
PRECISIONS: tuple[str, ...] = ("float64", "float32")

#: ``(rtol, atol)`` of close mode for the outputs of each precision.
CLOSE_TOLERANCE: dict[str, tuple[float, float]] = {
    "float64": (1e-9, 1e-12),
    "float32": (1e-4, 1e-6),
}

_MODES = ("exact", "close")
_INPUTS_FILE = "inputs.npz"
_MANIFEST_FILE = "manifest.json"
_MANIFEST_VERSION = 1
_ARCHIVE_SUFFIX = ".npz"
_MEMBER_SUFFIX = ".npy"

#: Every dtype name the canonical form gives.
_DTYPE_NAMES = frozenset(
    {
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
        "str",
    }
)


def _float_bits(
    width: int, exponent: int, fraction: int, nan: int
) -> tuple[np.dtype, np.unsignedinteger, np.unsignedinteger, np.unsignedinteger]:
    """Describe the bit layout of an IEEE 754 binary floating-point type.

    Parameters
    ----------
    width : int
        Size of the type in bytes.
    exponent, fraction : int
        Masks of the exponent and of the fraction bits.
    nan : int
        Bit pattern of the canonical NaN: positive, quiet, payload zero.

    Returns
    -------
    tuple
        The little-endian unsigned dtype of the same width, then the two masks and
        the canonical NaN as scalars of that dtype.
    """
    unsigned = np.dtype(f"<u{width}")
    return (
        unsigned,
        unsigned.type(exponent),
        unsigned.type(fraction),
        unsigned.type(nan),
    )


#: Bit layouts of the floating types, by size in bytes.
_FLOAT_BITS = {
    2: _float_bits(2, 0x7C00, 0x03FF, 0x7E00),
    4: _float_bits(4, 0x7F800000, 0x007FFFFF, 0x7FC00000),
    8: _float_bits(8, 0x7FF0000000000000, 0x000FFFFFFFFFFFFF, 0x7FF8000000000000),
}

#: The zip fields that would otherwise carry the time of writing or a default of
#: the platform: the timestamp (the earliest the format can hold), the system the
#: archive claims to come from (3, Unix; the default is 0 on Windows), the format
#: versions, and the attributes of a regular file readable by everyone.
_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)
_ZIP_CREATE_SYSTEM = 3
_ZIP_VERSION = 20
_ZIP_EXTERNAL_ATTR = (stat.S_IFREG | 0o644) << 16

#: Prefix of every hashed message, so that the hashes of this format can never be
#: mistaken for those of another.
_HASH_DOMAIN = b"copulax snapshot entry, format 1\n"

_OBJECT_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*")
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")

#: The names Windows reserves for devices, in lower case.  Windows cannot create a
#: file whose name before its first ``.`` is one of them, in any letter case.
_WINDOWS_DEVICE_NAMES = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{digit}" for digit in range(10)),
        *(f"lpt{digit}" for digit in range(10)),
    }
)


@dataclass(frozen=True)
class Fingerprint:
    """The machine and the package versions a recording was made with.

    The automatic mode of ``check`` compares outputs bit for bit only when six of
    the fields (all but ``python`` and ``numpy``) equal the recording's, so the
    fingerprint also tells apart two machines of the same system and architecture:
    another release of the operating system brings another system math library, and
    another number of cores another partition of the work between threads.  Exact
    mode, when it is asked for, compares bit for bit whatever the fields say.  Every
    field is a string.

    Attributes
    ----------
    system : str
        ``platform.system()``, such as ``"Linux"``, ``"Darwin"`` or ``"Windows"``.
    machine : str
        ``platform.machine()``, such as ``"x86_64"``, ``"arm64"`` or ``"AMD64"``.
    release : str
        ``platform.release()``, the release of the operating system, such as
        ``"25.5.0"`` on macOS or the kernel release on Linux.
    cpus : str
        The number of logical CPUs, ``str(os.cpu_count())``, or ``"0"`` when the
        platform does not report it.
    python : str
        ``platform.python_version()``.
    jax : str
        The installed version of ``jax``.
    jaxlib : str
        The installed version of ``jaxlib``.
    numpy : str
        The installed version of ``numpy``.
    """

    system: str
    machine: str
    release: str
    cpus: str
    python: str
    jax: str
    jaxlib: str
    numpy: str


#: The fields of a fingerprint, in their order.
_FINGERPRINT_FIELDS = tuple(field.name for field in dataclasses.fields(Fingerprint))


@dataclass(frozen=True)
class Difference:
    """One difference between what is stored and what was produced now.

    No field is ever NaN, so two differences with the same content are equal.

    Attributes
    ----------
    key : str
        The full key of the array: ``"<precision>/<obj>/<case_id>/<output>"`` for an
        output, ``"inputs/<name>"`` for an input.  :func:`compare` gives the ``key`` it
        was passed.
    kind : str
        ``"missing"`` (stored but not produced now), ``"unexpected"`` (produced now but
        not stored), ``"dtype"``, ``"shape"`` or ``"value"``.
    n_differing : int
        For a ``"value"`` difference found by :func:`compare`, the number of elements
        that differ, at least 1: in canonical form in exact mode, outside the
        tolerance in close mode.  ``-1`` for a ``"value"`` difference found by
        :func:`verify_store`, which knows only the hashes.  ``0`` for every other kind.
    max_abs : float
        For a ``"value"`` difference found by :func:`compare`, the largest absolute
        deviation ``|actual - expected|`` over the whole array, in float64.  A pair that
        is numerically equal (two NaNs, the same infinity, two equal numbers, the two
        zeros) deviates by 0; a pair with no finite difference (NaN against a number,
        unequal infinities, an infinity against a number, two different strings)
        deviates by ``inf``.  ``inf`` for every other difference.
    max_rel : float
        As ``max_abs``, for the relative deviation ``|actual - expected| / |expected|``,
        which is ``inf`` where ``expected`` is zero and ``actual`` is not.
    """

    key: str
    kind: str
    n_differing: int
    max_abs: float
    max_rel: float


def current_fingerprint() -> Fingerprint:
    """Return the fingerprint of this machine and of its installed packages.

    The package versions come from :mod:`importlib.metadata`; nothing is imported.

    Returns
    -------
    Fingerprint
        The platform's system, machine and release, its number of logical CPUs
        (``"0"`` when the platform does not report it), the Python version, and the
        installed versions of ``jax``, ``jaxlib`` and ``numpy``.

    Raises
    ------
    importlib.metadata.PackageNotFoundError
        If one of the three packages is not installed.
    """
    return Fingerprint(
        system=platform.system(),
        machine=platform.machine(),
        release=platform.release(),
        cpus=str(os.cpu_count() or 0),
        python=platform.python_version(),
        jax=importlib.metadata.version("jax"),
        jaxlib=importlib.metadata.version("jaxlib"),
        numpy=importlib.metadata.version("numpy"),
    )


def _supported_array(value: object, role: str) -> np.ndarray:
    """Return ``value`` as an array, refusing an unsupported dtype.

    Parameters
    ----------
    value : array_like
        Anything :func:`numpy.asarray` accepts.
    role : str
        What ``value`` is, for the error message.

    Returns
    -------
    numpy.ndarray
        ``numpy.asarray(value)``, unchanged.

    Raises
    ------
    TypeError
        If the array is not ``float16``, ``float32``, ``float64``, integer, boolean
        or unicode string.
    """
    array = np.asarray(value)
    dtype = array.dtype
    # Floating dtypes by character code: float16, float32 and float64.  The code
    # "g" (numpy.longdouble) is left out even where it is 64 bits wide.
    if dtype.kind in ("b", "i", "u", "U") or (
        dtype.kind == "f" and dtype.char in ("e", "f", "d")
    ):
        return array
    if dtype.char == "g":
        refused = (
            "numpy.longdouble arrays are not supported, because their size and "
            "format depend on the platform"
        )
    else:
        refused = f"arrays of dtype {dtype} are not supported"
    raise TypeError(
        f"{role}: {refused}; the snapshot store holds float16, float32 and float64, "
        "integer, boolean and unicode string arrays"
    )


def _dtype_name(dtype: np.dtype) -> str:
    """Return the canonical name of a supported dtype.

    Parameters
    ----------
    dtype : numpy.dtype
        A supported dtype.

    Returns
    -------
    str
        ``"str"`` for a string dtype of any width, otherwise NumPy's name of the
        dtype, which carries no byte order (``"float64"``, ``"int32"``, ``"bool"``).
    """
    return "str" if dtype.kind == "U" else dtype.name


def _canonical(array: np.ndarray) -> np.ndarray:
    """Return the canonical form of a supported array, as a new array.

    Parameters
    ----------
    array : numpy.ndarray
        An array that :func:`_supported_array` accepted.  It is not modified.

    Returns
    -------
    numpy.ndarray
        A C-ordered array of the same shape.  Numeric data are little-endian with
        every NaN replaced by the canonical NaN of its type, booleans are the bytes 0
        and 1, and strings are held at the width of the longest element (at least 1).
    """
    kind = array.dtype.kind
    if kind == "U":
        width = max((len(element) for element in array.ravel().tolist()), default=0)
        return array.astype(f"<U{max(width, 1)}", order="C")
    if kind == "b":
        return np.not_equal(array.view(np.uint8), 0, order="C")
    canonical = array.astype(array.dtype.newbyteorder("<"), order="C")
    if kind == "f":
        unsigned, exponent, fraction, nan = _FLOAT_BITS[canonical.dtype.itemsize]
        bits = canonical.view(unsigned)
        is_nan = ((bits & exponent) == exponent) & ((bits & fraction) != 0)
        np.copyto(bits, nan, where=is_nan)
    return canonical


def _hash_canonical(canonical: np.ndarray) -> str:
    """Return the SHA-256 of a canonical form: its dtype name, shape and bytes.

    Parameters
    ----------
    canonical : numpy.ndarray
        An array returned by :func:`_canonical`.

    Returns
    -------
    str
        The hexadecimal digest.  The dtype name and the shape are hashed as one line
        of compact JSON ahead of the data, so no two canonical forms share a message.
    """
    header = json.dumps(
        [_dtype_name(canonical.dtype), list(canonical.shape)], separators=(",", ":")
    )
    digest = hashlib.sha256(_HASH_DOMAIN)
    digest.update(header.encode("ascii"))
    digest.update(b"\n")
    digest.update(canonical.tobytes())
    return digest.hexdigest()


def entry_hash(a: np.ndarray) -> str:
    """Return the SHA-256 of an array's canonical dtype name, shape and bytes.

    Two arrays have the same hash exactly when :func:`compare` finds them identical
    in exact mode: byte order, memory layout, string width and the sign and payload
    of a NaN change neither.

    Parameters
    ----------
    a : numpy.ndarray
        A supported array; anything :func:`numpy.asarray` accepts.

    Returns
    -------
    str
        The digest as 64 lowercase hexadecimal digits.

    Raises
    ------
    TypeError
        If the dtype is not supported.
    """
    return _hash_canonical(_canonical(_supported_array(a, "the array to hash")))


def _check_tolerance(name: str, value: float) -> None:
    """Refuse a tolerance that is negative, infinite or NaN.

    Parameters
    ----------
    name : str
        ``"rtol"`` or ``"atol"``, for the error message.
    value : float
        The tolerance.

    Raises
    ------
    ValueError
        If ``value`` is not a finite number of at least zero.
    """
    if not (math.isfinite(value) and value >= 0.0):
        raise ValueError(
            f"{name} must be a finite number of at least 0 in close mode, not {value!r}"
        )


def _compare_floats(
    expected: np.ndarray, actual: np.ndarray, *, mode: str, rtol: float, atol: float
) -> tuple[np.ndarray, float, float]:
    """Compare two canonical floating arrays of the same dtype and shape.

    Parameters
    ----------
    expected, actual : numpy.ndarray
        Canonical forms, from :func:`_canonical`.
    mode : str
        ``"exact"`` or ``"close"``.
    rtol, atol : float
        The tolerances of close mode, already checked.  Not used in exact mode.

    Returns
    -------
    differing : numpy.ndarray of bool
        The elements that differ: in their bits in exact mode, beyond the tolerance
        in close mode.
    max_abs, max_rel : float
        The largest absolute and relative deviations over the whole array, by the
        rules of :class:`Difference`.  Never NaN.
    """
    e = expected.astype(np.float64)
    a = actual.astype(np.float64)
    finite = np.isfinite(e) & np.isfinite(a)
    equal = (np.isnan(e) & np.isnan(a)) | (e == a)
    # Only finite pairs enter the arithmetic, so no NaN or infinity meets a
    # subtraction, a product or an ordered comparison.  A finite difference too
    # large for float64 overflows to inf, which is its correct reading here, and a
    # bound or a ratio below the smallest normal number may underflow, which
    # changes no outcome; neither may warn or raise, whatever the caller's
    # floating-point error settings.
    e_finite = np.where(finite, e, 0.0)
    a_finite = np.where(finite, a, 0.0)
    with np.errstate(over="ignore", under="ignore"):
        gap = np.abs(a_finite - e_finite)
        scale = np.abs(e_finite)
        ratio = gap / np.where(scale > 0.0, scale, 1.0)
    unmeasurable = np.where(equal, 0.0, np.inf)
    absolute = np.where(finite, gap, unmeasurable)
    relative = np.where(gap == 0.0, 0.0, np.where(scale > 0.0, ratio, np.inf))
    relative = np.where(finite, relative, unmeasurable)
    if mode == "exact":
        unsigned = _FLOAT_BITS[expected.dtype.itemsize][0]
        differing = expected.view(unsigned) != actual.view(unsigned)
    else:
        with np.errstate(over="ignore", under="ignore"):
            within = finite & (gap <= atol + rtol * scale)
        differing = ~(equal | within)
    return differing, float(absolute.max(initial=0.0)), float(relative.max(initial=0.0))


def _integer_deviations(expected: list[Any], actual: list[Any]) -> tuple[float, float]:
    """Return the largest absolute and relative deviations of integer elements.

    The deviations are computed with Python integers, so a difference between two
    large 64-bit integers is never lost to rounding before it is converted.

    Parameters
    ----------
    expected, actual : list
        The elements that differ, as Python ``int`` or ``bool``, pair by pair.

    Returns
    -------
    max_abs, max_rel : float
        The largest ``|actual - expected|`` and ``|actual - expected| / |expected|``,
        the latter ``inf`` where ``expected`` is zero.
    """
    max_abs = 0.0
    max_rel = 0.0
    for stored, produced in zip(expected, actual, strict=True):
        gap = abs(int(produced) - int(stored))
        max_abs = max(max_abs, float(gap))
        max_rel = max(max_rel, math.inf if stored == 0 else gap / abs(int(stored)))
    return max_abs, max_rel


def compare(
    expected: np.ndarray,
    actual: np.ndarray,
    *,
    mode: str,
    rtol: float = 0.0,
    atol: float = 0.0,
    key: str = "",
) -> Difference | None:
    """Compare what was produced now with what is stored.

    The dtype names are checked first, then the shapes, then the values.  In exact
    mode the canonical forms must be equal: the same bits after every NaN is made
    the canonical NaN, so ``+0.0`` and ``-0.0`` differ and NaN matches NaN.  In close
    mode a floating element matches when ``|actual - expected| <= atol + rtol *
    |expected|``, computed in float64; NaN matches NaN, an infinity matches only the
    same infinity, and the two zeros are equal.  Integer, boolean and string arrays
    are compared exactly in both modes.

    Parameters
    ----------
    expected : numpy.ndarray
        What is stored.  Anything :func:`numpy.asarray` accepts.
    actual : numpy.ndarray
        What was produced now.  Anything :func:`numpy.asarray` accepts.
    mode : {"exact", "close"}
        The comparison to make.
    rtol, atol : float, optional
        Relative and absolute tolerance of close mode; finite and at least 0.
        Ignored in exact mode.  Default is ``0.0``.
    key : str, optional
        The full key of the output, carried into the difference.  Default ``""``.

    Returns
    -------
    Difference or None
        ``None`` when the two arrays match in this mode.  Otherwise a difference of
        kind ``"dtype"`` or ``"shape"``, or of kind ``"value"`` with the number of
        differing elements and the largest deviations, as :class:`Difference`
        describes them.

    Raises
    ------
    ValueError
        If ``mode`` is neither ``"exact"`` nor ``"close"``, or, in close mode, if a
        tolerance is negative, infinite or NaN.
    TypeError
        If either array has an unsupported dtype.
    """
    if mode not in _MODES:
        raise ValueError(f"mode must be 'exact' or 'close', not {mode!r}")
    if mode == "close":
        _check_tolerance("rtol", rtol)
        _check_tolerance("atol", atol)
    stored = _canonical(_supported_array(expected, "expected"))
    produced = _canonical(_supported_array(actual, "actual"))
    if _dtype_name(stored.dtype) != _dtype_name(produced.dtype):
        return Difference(key, "dtype", 0, math.inf, math.inf)
    if stored.shape != produced.shape:
        return Difference(key, "shape", 0, math.inf, math.inf)
    if stored.tobytes() == produced.tobytes():
        return None

    kind = stored.dtype.kind
    if kind == "f":
        differing, max_abs, max_rel = _compare_floats(
            stored, produced, mode=mode, rtol=rtol, atol=atol
        )
    else:
        differing = stored != produced
        if kind == "U":
            max_abs = max_rel = math.inf
        else:
            max_abs, max_rel = _integer_deviations(
                stored[differing].tolist(), produced[differing].tolist()
            )
    n_differing = int(np.count_nonzero(differing))
    if n_differing == 0:
        if mode == "exact":
            # Unequal canonical bytes with no unequal element would break the
            # promise that equal hashes and exact identity are the same thing.
            raise RuntimeError(
                f"{key!r}: the canonical forms differ but no element does"
            )
        return None
    return Difference(key, "value", n_differing, max_abs, max_rel)


def _check_precision(precision: str) -> None:
    """Refuse a precision that is not one of :data:`PRECISIONS`.

    Raises
    ------
    ValueError
        If ``precision`` is not ``"float64"`` or ``"float32"``.
    """
    if precision not in PRECISIONS:
        raise ValueError(
            f"precision must be one of {', '.join(PRECISIONS)}, not {precision!r}"
        )


def _is_windows_device_name(obj: str) -> bool:
    """Return whether Windows reserves an object's file name for a device.

    Parameters
    ----------
    obj : str
        An object name that matches the pattern of object names.

    Returns
    -------
    bool
        Whether its part before the first ``.`` is ``CON``, ``PRN``, ``AUX``,
        ``NUL``, ``COM0`` to ``COM9`` or ``LPT0`` to ``LPT9``, in any letter case.
    """
    return obj.split(".", 1)[0].casefold() in _WINDOWS_DEVICE_NAMES


def _check_object(obj: str) -> None:
    """Refuse an object name that is not a portable file name.

    Raises
    ------
    ValueError
        If ``obj`` is not made of ASCII letters, digits, ``_``, ``.`` and ``-``,
        starts with ``.`` or ``-``, or its part before the first ``.`` is a name
        that Windows reserves for a device.
    """
    if not isinstance(obj, str) or _OBJECT_NAME.fullmatch(obj) is None:
        raise ValueError(
            f"object name {obj!r} must be made of ASCII letters, digits, '_', '.' and "
            "'-' and must not start with '.' or '-'; in particular it never contains "
            "'/'"
        )
    if _is_windows_device_name(obj):
        raise ValueError(
            f"object name {obj!r} starts with a name that Windows reserves for a "
            "device (CON, PRN, AUX, NUL, COM0 to COM9, LPT0 to LPT9, in any letter "
            "case), so Windows cannot create its file"
        )


def _check_name(name: object, *, output_key: bool, where: str) -> None:
    """Refuse a key that storage would alter or that is malformed.

    The zip format cuts a member name at a NUL and, on Windows, turns a backslash
    into ``/``, so either would store an array under another name than it was given.
    NumPy's reader, which :func:`numpy.load` and this store use, drops ``.npy`` from
    the end of every member name and also answers to the raw member names, so beside
    a key ``K`` a key ``K.npy`` would be read back with the array of ``K``.  A control
    character would break the one-line-per-key output of :func:`diff_manifests`.

    Parameters
    ----------
    name : object
        An output key, ``"<case_id>/<output>"``, or an input name.
    output_key : bool
        Whether ``name`` is an output key, which must contain ``/``.
    where : str
        Where the name comes from, such as the file it belongs to, for the error
        message.

    Raises
    ------
    TypeError
        If ``name`` is not a string.
    ValueError
        If ``name`` is empty, has an empty part between slashes, holds a backslash
        or a control character, has no UTF-8 form, ends in ``.npy``, or is an output
        key without ``/``.
    """
    what = "output key" if output_key else "input name"
    if not isinstance(name, str):
        raise TypeError(f"{where}: an {what} must be a str, not {type(name).__name__}")
    if any(part == "" for part in name.split("/")):
        raise ValueError(
            f"{where}: {what} {name!r} is empty or has an empty part between slashes"
        )
    if any(char == "\\" or ord(char) < 0x20 or ord(char) == 0x7F for char in name):
        raise ValueError(
            f"{where}: {what} {name!r} holds a backslash or a control character"
        )
    try:
        name.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError(f"{where}: {what} {name!r} has no UTF-8 form") from None
    if name.endswith(_MEMBER_SUFFIX):
        raise ValueError(
            f"{where}: {what} {name!r} ends in {_MEMBER_SUFFIX!r}, which NumPy's "
            "reader drops from the end of a member name, so it would be read back as "
            "another name"
        )
    if output_key and "/" not in name:
        raise ValueError(
            f"{where}: output key {name!r} is not '<case_id>/<output>': it has no '/'"
        )


def _refuse_case_twin(folder: Path, file_name: str, names: list[str]) -> None:
    """Refuse a file name that differs from a name in its folder only in letter case.

    A file system that ignores case, the default on macOS and Windows, holds two
    such names as one file: the second object written would replace the first, and
    reading one would give the other.  The library exports names that differ only
    in case, such as ``univariate.Gamma`` and ``univariate.gamma``.

    Parameters
    ----------
    folder : pathlib.Path
        The folder, for the error message.
    file_name : str
        The name to check.
    names : list of str
        The names of everything in ``folder``.

    Raises
    ------
    ValueError
        If a name in ``names`` other than ``file_name`` equals it but for case.
    """
    folded = file_name.casefold()
    for name in names:
        if name != file_name and name.casefold() == folded:
            raise ValueError(
                f"{folder / file_name}: the name differs only in letter case from "
                f"{name!r}, which is in the same folder; a file system that ignores "
                "case, the default on macOS and Windows, holds the two as one file"
            )


def _object_file(root: Path, precision: str, obj: str) -> Path:
    """Return the outputs file of one object, after checking its name.

    Parameters
    ----------
    root : pathlib.Path
        The root folder of the store.
    precision : str
        The precision of the outputs.
    obj : str
        The object.

    Returns
    -------
    pathlib.Path
        ``<root>/<precision>/<obj>.npz``.

    Raises
    ------
    ValueError
        If ``precision`` is unknown, ``obj`` is malformed, or the precision folder
        holds a name that differs from the file's only in letter case.
    """
    _check_precision(precision)
    _check_object(obj)
    folder = Path(root) / precision
    file_name = obj + _ARCHIVE_SUFFIX
    if folder.is_dir():
        _refuse_case_twin(folder, file_name, [path.name for path in folder.iterdir()])
    return folder / file_name


def _zip_entry(filename: str) -> zipfile.ZipInfo:
    """Return the description of one archive member, with every field fixed.

    Parameters
    ----------
    filename : str
        The member's name.

    Returns
    -------
    zipfile.ZipInfo
        A stored (uncompressed) member with the fixed timestamp, system, versions
        and attributes, so that the archive does not depend on when or where it is
        written.
    """
    entry = zipfile.ZipInfo(filename, date_time=_ZIP_TIMESTAMP)
    entry.compress_type = zipfile.ZIP_STORED
    entry.create_system = _ZIP_CREATE_SYSTEM
    entry.create_version = _ZIP_VERSION
    entry.extract_version = _ZIP_VERSION
    entry.external_attr = _ZIP_EXTERNAL_ATTR
    return entry


def _replace_file(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` in one step, creating its folder if needed.

    The bytes go to a new temporary file in the same folder, are flushed to disk and
    the file is then moved over ``path``.  If anything fails or interrupts the
    write first, the temporary file is removed and ``path`` keeps what it held.

    Parameters
    ----------
    path : pathlib.Path
        The file to write.
    data : bytes
        Its new content.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    # Opened outside the try, so that a failure to create the file never removes
    # a file of the same name that this call did not create.
    handle = open(temporary, "xb")
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _write_archive(
    path: Path, arrays: Mapping[str, np.ndarray], *, output_keys: bool
) -> None:
    """Replace ``path`` by an archive of exactly these arrays, in canonical form.

    Every name and array is checked before anything is written.

    Parameters
    ----------
    path : pathlib.Path
        The archive to write.
    arrays : Mapping of str to numpy.ndarray
        The arrays, by name.
    output_keys : bool
        Whether the names are output keys, ``"<case_id>/<output>"``.

    Raises
    ------
    ValueError
        If ``arrays`` is empty or a name is malformed.
    TypeError
        If a name is not a string or an array's dtype is not supported.
    """
    if len(arrays) == 0:
        raise ValueError(f"{path}: nothing to write, the mapping is empty")
    for name in arrays:
        _check_name(name, output_key=output_keys, where=str(path))
    canonical = {
        name: _canonical(_supported_array(arrays[name], f"{path}: {name}"))
        for name in sorted(arrays)
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(
        buffer, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True
    ) as archive:
        for name, array in canonical.items():
            member = io.BytesIO()
            np.lib.format.write_array(member, array, version=(1, 0), allow_pickle=False)
            archive.writestr(_zip_entry(name + _MEMBER_SUFFIX), member.getvalue())
    _replace_file(path, buffer.getvalue())


def _read_archive(path: Path, *, output_keys: bool) -> dict[str, np.ndarray]:
    """Read every array of an archive, without pickle, in canonical form.

    Every name is checked before any array is looked up, because NumPy's reader
    answers to some malformed names (one ending in ``.npy``) with another member's
    array.  Any ``.npz`` archive whose names are valid and whose arrays have
    supported dtypes is read, whoever wrote it: whether its arrays are those
    recorded is for :func:`verify_store` to say, against the manifest.  Each array
    is returned in canonical form, which is the form the store writes, so an array
    of an archive written elsewhere, in another byte order or with another NaN, is
    returned as the store would have written it.

    Parameters
    ----------
    path : pathlib.Path
        The archive.
    output_keys : bool
        Whether its names are output keys, ``"<case_id>/<output>"``.

    Returns
    -------
    dict of str to numpy.ndarray
        The arrays in canonical form, sorted by name.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If the file is not an ``.npz`` archive, holds pickled data, an object array,
        a name twice or a malformed name.
    TypeError
        If a stored array's dtype is not supported.
    """
    loaded = np.load(path, allow_pickle=False)
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise ValueError(f"{path} is not an .npz archive")
    with loaded as archive:
        names = sorted(archive.files)
        if len(set(names)) != len(names):
            raise ValueError(f"{path} holds a name twice")
        for name in names:
            _check_name(name, output_key=output_keys, where=str(path))
        return {
            name: _canonical(_supported_array(archive[name], f"{path}: {name}"))
            for name in names
        }


def write_outputs(
    root: Path, precision: str, obj: str, outputs: Mapping[str, np.ndarray]
) -> None:
    """Write the outputs of one object, replacing its file.

    The file ``<root>/<precision>/<obj>.npz`` afterwards holds exactly ``outputs``,
    each array in canonical form; merging with what was stored before is the
    caller's business.  The same arrays always give the same bytes.

    Parameters
    ----------
    root : pathlib.Path
        The root folder of the store; created if needed.
    precision : {"float64", "float32"}
        The precision the outputs were produced in.
    obj : str
        The object, such as ``"univariate.gamma"``: ASCII letters, digits, ``_``,
        ``.`` and ``-``, never ``/``.
    outputs : Mapping of str to numpy.ndarray
        The outputs by key, ``"<case_id>/<output>"``.  A case that raised is one
        output named ``__error__`` holding the exception's type name as a string
        array.

    Raises
    ------
    ValueError
        If ``outputs`` is empty, ``precision`` is unknown, ``obj`` or a key is
        malformed, or ``obj`` differs only in letter case from an object stored in
        this precision.
    TypeError
        If an output's dtype is not supported.
    """
    _write_archive(_object_file(root, precision, obj), outputs, output_keys=True)


def read_outputs(root: Path, precision: str, obj: str) -> dict[str, np.ndarray]:
    """Read the stored outputs of one object.

    Parameters
    ----------
    root : pathlib.Path
        The root folder of the store.
    precision : {"float64", "float32"}
        The precision of the outputs.
    obj : str
        The object, such as ``"univariate.gamma"``.

    Returns
    -------
    dict of str to numpy.ndarray
        The outputs in canonical form, by key ``"<case_id>/<output>"``, sorted.
        Any ``.npz`` archive with valid keys and supported dtypes is read, whoever
        wrote it; :func:`verify_store` says whether its arrays are those recorded.

    Raises
    ------
    ValueError
        If ``precision`` is unknown, ``obj`` is malformed or differs only in letter
        case from an object stored in this precision, or the file is not an ``.npz``
        archive or holds pickled data, an object array, a key twice or a malformed
        key.
    TypeError
        If a stored array's dtype is not supported.
    FileNotFoundError
        If nothing is stored for ``obj`` in this precision.
    """
    return _read_archive(_object_file(root, precision, obj), output_keys=True)


def remove_outputs(root: Path, precision: str, obj: str) -> None:
    """Delete the outputs file of one object.

    An object whose cases are all gone cannot be written with no outputs, so its
    file is removed instead; :func:`stored_objects` finds such objects.  The name
    checks of :func:`write_outputs` apply first, so a name that differs only in
    letter case from a stored object's never removes that object's file.  The
    manifest is not touched: the caller writes it again afterwards, and until then
    :func:`verify_store` reports the removed arrays as ``"missing"``.

    Parameters
    ----------
    root : pathlib.Path
        The root folder of the store.
    precision : {"float64", "float32"}
        The precision of the outputs.
    obj : str
        The object, such as ``"univariate.gamma"``.

    Raises
    ------
    ValueError
        If ``precision`` is unknown, ``obj`` is malformed, or ``obj`` differs only
        in letter case from an object stored in this precision.
    FileNotFoundError
        If nothing is stored for ``obj`` in this precision.
    """
    _object_file(root, precision, obj).unlink()


def write_inputs(root: Path, inputs: Mapping[str, np.ndarray]) -> None:
    """Write the inputs, replacing ``<root>/inputs.npz``.

    The file afterwards holds exactly ``inputs``, each array in canonical form.

    Parameters
    ----------
    root : pathlib.Path
        The root folder of the store; created if needed.
    inputs : Mapping of str to numpy.ndarray
        The inputs by name.  A name may contain ``/`` between non-empty parts.

    Raises
    ------
    ValueError
        If ``inputs`` is empty or a name is malformed.
    TypeError
        If an input's dtype is not supported.
    """
    _write_archive(Path(root) / _INPUTS_FILE, inputs, output_keys=False)


def read_inputs(root: Path) -> dict[str, np.ndarray]:
    """Read the stored inputs.

    Parameters
    ----------
    root : pathlib.Path
        The root folder of the store.

    Returns
    -------
    dict of str to numpy.ndarray
        The inputs in canonical form, by name, sorted.  Any ``.npz`` archive with
        valid names and supported dtypes is read, whoever wrote it;
        :func:`verify_store` says whether its arrays are those recorded.

    Raises
    ------
    FileNotFoundError
        If no inputs are stored.
    ValueError
        If ``inputs.npz`` is not an ``.npz`` archive or holds pickled data, an
        object array, a name twice or a malformed name.
    TypeError
        If a stored array's dtype is not supported.
    """
    return _read_archive(Path(root) / _INPUTS_FILE, output_keys=False)


def case_of(key: str) -> str:
    """Return the case of an outputs key: everything before its last ``/``.

    A case id may contain ``/`` and an output name never does, so the key
    ``"logpdf/p1/value"`` belongs to the case ``"logpdf/p1"``, and
    ``"support/value"`` to ``"support"``.  Every part of the store that needs the
    case of a key, :func:`write_manifest` among them, takes it from here, so that
    the rule is written once.

    Parameters
    ----------
    key : str
        An outputs key, ``"<case_id>/<output>"``.

    Returns
    -------
    str
        The case id.

    Raises
    ------
    TypeError
        If ``key`` is not a string.
    ValueError
        If ``key`` is not a valid outputs key, for example one without ``/``.
    """
    _check_name(key, output_key=True, where="case_of")
    return key.rsplit("/", 1)[0]


def stored_objects(root: Path, precision: str) -> list[str]:
    """List the objects that have an outputs file in one precision.

    With :func:`remove_outputs`, this lets a recording find and remove the files of
    objects that no longer have a case, without building a file name itself.

    Parameters
    ----------
    root : pathlib.Path
        The root folder of the store.
    precision : {"float64", "float32"}
        The precision.

    Returns
    -------
    list of str
        The object names, sorted; empty when the precision has no folder.  A file
        that is not an ``.npz`` archive, such as a temporary file or one that a file
        browser leaves, is not listed.

    Raises
    ------
    ValueError
        If ``precision`` is unknown, or the folder holds an entry ending in ``.npz``
        whose name is not an object name, differs from another name there only in
        letter case, or is not a file, such as a folder.
    """
    _check_precision(precision)
    folder = Path(root) / precision
    if not folder.is_dir():
        return []
    paths = sorted(folder.iterdir())
    names = [path.name for path in paths]
    objects = []
    for path in paths:
        if not path.name.endswith(_ARCHIVE_SUFFIX):
            continue
        obj = path.name[: -len(_ARCHIVE_SUFFIX)]
        if _OBJECT_NAME.fullmatch(obj) is None or _is_windows_device_name(obj):
            raise ValueError(
                f"{path} is not a file this store writes: {obj!r} is not an object name"
            )
        # Only a file system that respects case, as on Linux, can hold both.
        _refuse_case_twin(folder, path.name, names)
        if not path.is_file():
            raise ValueError(
                f"{path} is not a file this store writes: it is a folder or another "
                "entry that is not a file"
            )
        objects.append(obj)
    # Sorted by object name: the order of the file names can differ from it,
    # because '-' sorts before the '.' of the suffix.
    return sorted(objects)


def _stored_arrays(root: Path) -> Iterator[tuple[str, str | None, np.ndarray]]:
    """Yield every array stored under ``root``, in canonical form.

    The inputs come first, then the outputs of each precision present, each object
    in the order of its name and each array in the order of its key.

    Parameters
    ----------
    root : pathlib.Path
        The root folder of the store.

    Yields
    ------
    full_key : str
        ``"inputs/<name>"`` or ``"<precision>/<obj>/<case_id>/<output>"``.
    case : str or None
        ``"<obj>/<case_id>"`` for an output, the key its ``portable`` flag has;
        ``None`` for an input.
    canonical : numpy.ndarray
        The array's canonical form.

    Raises
    ------
    ValueError
        If a precision folder holds an entry that :func:`stored_objects` refuses,
        or a file is not an archive the readers accept.
    TypeError
        If a stored array's dtype is not supported.
    """
    if (root / _INPUTS_FILE).exists():
        for name, array in read_inputs(root).items():
            yield f"inputs/{name}", None, array
    for precision in PRECISIONS:
        for obj in stored_objects(root, precision):
            for key, array in read_outputs(root, precision, obj).items():
                full_key = f"{precision}/{obj}/{key}"
                yield full_key, f"{obj}/{case_of(key)}", array


def _manifest_error(source: str, problem: str) -> ValueError:
    """Return the error for a malformed manifest.

    Parameters
    ----------
    source : str
        Where the manifest came from.
    problem : str
        What is wrong with it.

    Returns
    -------
    ValueError
        The error to raise.
    """
    return ValueError(f"{source}: {problem}")


def _check_manifest(manifest: object, source: str) -> None:
    """Refuse a manifest that does not have the layout this store writes.

    Parameters
    ----------
    manifest : object
        A parsed manifest.
    source : str
        Where it came from, for the error message.

    Raises
    ------
    ValueError
        If the manifest is not version 1, its fingerprint does not have exactly the
        string fields of :class:`Fingerprint`, it has no entries (a store holds at
        least one array, and :func:`write_manifest` refuses an empty one), or an
        entry has a key that is not a string beginning with ``inputs/``,
        ``float64/`` or ``float32/`` (only that prefix is checked here: an entry
        whose key names no stored array is :func:`verify_store`'s ``"missing"``),
        a missing or unknown field, a hash that is not 64 lowercase hexadecimal
        digits, an unknown dtype name, a shape that is not a list of integers of at
        least 0, or a ``portable`` field that is missing (outputs), present (inputs)
        or not a bool.
    """
    if not isinstance(manifest, dict) or set(manifest) != {
        "version",
        "fingerprint",
        "entries",
    }:
        raise _manifest_error(
            source,
            "a manifest must have exactly the fields entries, fingerprint, version",
        )
    version = manifest["version"]
    if type(version) is not int or version != _MANIFEST_VERSION:
        raise _manifest_error(source, f"unsupported manifest version {version!r}")
    fingerprint = manifest["fingerprint"]
    if (
        not isinstance(fingerprint, dict)
        or set(fingerprint) != set(_FINGERPRINT_FIELDS)
        or not all(isinstance(value, str) for value in fingerprint.values())
    ):
        raise _manifest_error(
            source,
            "the fingerprint must have exactly the string fields "
            + ", ".join(_FINGERPRINT_FIELDS),
        )
    entries = manifest["entries"]
    if not isinstance(entries, dict):
        raise _manifest_error(source, "the entries are not a mapping")
    if not entries:
        raise _manifest_error(
            source, "the manifest has no entries, but a store holds at least one array"
        )
    prefixes = ("inputs/", *(f"{precision}/" for precision in PRECISIONS))
    for key, entry in entries.items():
        if not isinstance(key, str) or not key.startswith(prefixes):
            raise _manifest_error(source, f"{key!r} is not the key of a stored array")
        fields = {"hash", "dtype", "shape"}
        if not key.startswith("inputs/"):
            fields.add("portable")
        if not isinstance(entry, dict) or set(entry) != fields:
            raise _manifest_error(
                source,
                f"entry {key!r} must have exactly the fields "
                + ", ".join(sorted(fields)),
            )
        digest, dtype, shape = entry["hash"], entry["dtype"], entry["shape"]
        if not isinstance(digest, str) or _SHA256_HEX.fullmatch(digest) is None:
            raise _manifest_error(source, f"entry {key!r} has a malformed hash")
        if not isinstance(dtype, str) or dtype not in _DTYPE_NAMES:
            raise _manifest_error(source, f"entry {key!r} has an unknown dtype")
        if not isinstance(shape, list) or not all(
            type(size) is int and size >= 0 for size in shape
        ):
            raise _manifest_error(source, f"entry {key!r} has a malformed shape")
        if "portable" in entry and not isinstance(entry["portable"], bool):
            raise _manifest_error(source, f"entry {key!r} has a non-bool flag")


def _refuse_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build a JSON object, refusing a key that appears twice.

    A careless merge of two recordings can leave a key twice in a manifest, and
    :func:`json.loads` would otherwise keep the last one without a word.

    Parameters
    ----------
    pairs : list of (str, object)
        The members of one JSON object, in their order.

    Returns
    -------
    dict
        The object.

    Raises
    ------
    ValueError
        If a key appears twice.
    """
    members: dict[str, Any] = {}
    for key, value in pairs:
        if key in members:
            raise ValueError(f"the key {key!r} appears twice")
        members[key] = value
    return members


def _manifest_bytes(manifest: dict[str, Any]) -> bytes:
    """Serialise a manifest as it is written to disk.

    Parameters
    ----------
    manifest : dict
        A manifest with the layout this store writes.

    Returns
    -------
    bytes
        Sorted keys, an indent of two spaces, ASCII, a line feed ending every line.
    """
    text = json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=True)
    return (text + "\n").encode("ascii")


def write_manifest(
    root: Path, fingerprint: Fingerprint, portable: Mapping[str, bool]
) -> None:
    """Write ``<root>/manifest.json`` for everything stored under ``root``.

    The entries are built from the stored files: the inputs and the outputs of every
    precision present, one entry per array with its hash, dtype name and shape, and
    for an output the ``portable`` flag of its case, as :func:`case_of` gives it.

    Parameters
    ----------
    root : pathlib.Path
        The root folder of the store.
    fingerprint : Fingerprint
        The machine and versions the store was recorded with.
    portable : Mapping of str to bool
        The flag of each case, by ``"<obj>/<case_id>"``, the same for both
        precisions.  Flags of cases that are not stored are ignored, so a recording
        of part of the cases can use the flags of all of them.

    Raises
    ------
    KeyError
        If stored cases have no flag; the message names every such case.
    TypeError
        If ``fingerprint`` is not a :class:`Fingerprint` or the flag of a stored
        case is not a bool.
    ValueError
        If nothing is stored under ``root``, or a stored file is not one this
        store writes.
    """
    root = Path(root)
    if not isinstance(fingerprint, Fingerprint):
        raise TypeError(
            f"fingerprint must be a Fingerprint, not {type(fingerprint).__name__}"
        )
    entries: dict[str, dict[str, Any]] = {}
    unflagged: set[str] = set()
    for full_key, case, canonical in _stored_arrays(root):
        entry: dict[str, Any] = {
            "hash": _hash_canonical(canonical),
            "dtype": _dtype_name(canonical.dtype),
            "shape": list(canonical.shape),
        }
        if case is not None:
            if case not in portable:
                unflagged.add(case)
                continue
            flag = portable[case]
            if not isinstance(flag, bool):
                # The qualified name, so that NumPy's boolean does not read "bool".
                kind = type(flag)
                name = (
                    kind.__qualname__
                    if kind.__module__ == "builtins"
                    else f"{kind.__module__}.{kind.__qualname__}"
                )
                raise TypeError(
                    f"the portable flag of {case!r} must be a bool, not {name}"
                )
            entry["portable"] = flag
        entries[full_key] = entry
    if unflagged:
        raise KeyError(
            f"no portable flag for {len(unflagged)} stored case(s): "
            + ", ".join(sorted(unflagged))
        )
    if not entries:
        raise ValueError(f"nothing is stored under {root}")
    manifest = {
        "version": _MANIFEST_VERSION,
        "fingerprint": dataclasses.asdict(fingerprint),
        "entries": entries,
    }
    _check_manifest(manifest, f"the manifest for {root}")
    _replace_file(root / _MANIFEST_FILE, _manifest_bytes(manifest))


def read_manifest_file(path: Path) -> dict:
    """Read and check a manifest from a file under any name.

    Every check of :func:`read_manifest` applies, so two manifests given as files,
    such as a store's own and one recorded elsewhere, can be compared with
    :func:`diff_manifests` without any check left out.

    Parameters
    ----------
    path : pathlib.Path
        The manifest file.

    Returns
    -------
    dict
        The manifest: ``{"version": 1, "fingerprint": {...}, "entries": {...}}``.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not UTF-8 JSON, holds a key twice, or does not have the
        layout this store writes.  The message names the file.
    """
    path = Path(path)
    data = path.read_bytes()
    try:
        manifest = json.loads(
            data.decode("utf-8"), object_pairs_hook=_refuse_duplicate_keys
        )
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error
    _check_manifest(manifest, str(path))
    return manifest


def read_manifest(root: Path) -> dict:
    """Read and check ``<root>/manifest.json``.

    The same as :func:`read_manifest_file` for the store's own manifest.

    Parameters
    ----------
    root : pathlib.Path
        The root folder of the store.

    Returns
    -------
    dict
        The manifest: ``{"version": 1, "fingerprint": {...}, "entries": {...}}``.

    Raises
    ------
    FileNotFoundError
        If the store has no manifest.
    ValueError
        If the file is not UTF-8 JSON, holds a key twice, or does not have the
        layout this store writes.
    """
    return read_manifest_file(Path(root) / _MANIFEST_FILE)


def manifest_digest(root: Path) -> str:
    """Return the SHA-256 of the manifest's content.

    The digest is taken over the canonical serialisation of the parsed manifest
    (sorted keys, no whitespace outside strings, ASCII), not over the bytes of
    ``manifest.json``.  The repository's ``data`` folder pins its manifest to line
    feeds (``data/.gitattributes``), but a manifest under another root, or one that a
    checkout or a tool has given CRLF line endings, has the digest that the same
    content has with line feeds.  ``shasum manifest.json`` gives a different number in
    any case, because it hashes the bytes.

    Parameters
    ----------
    root : pathlib.Path
        The root folder of the store.

    Returns
    -------
    str
        The digest as 64 lowercase hexadecimal digits.

    Raises
    ------
    FileNotFoundError
        If the store has no manifest.
    ValueError
        If the manifest is malformed.
    """
    manifest = read_manifest(root)
    canonical = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def verify_store(root: Path) -> list[Difference]:
    """Check the stored arrays against the manifest's entries, in both directions.

    Parameters
    ----------
    root : pathlib.Path
        The root folder of the store.

    Returns
    -------
    list of Difference
        Sorted by key, empty when the store is intact.  An entry whose array is not
        stored is ``"missing"``; a stored array without an entry is
        ``"unexpected"``; a stored array whose dtype name differs from its entry is
        ``"dtype"``, else whose shape differs ``"shape"``, else whose hash differs
        ``"value"`` (with ``n_differing = -1``, since only the hashes are known).

    Raises
    ------
    FileNotFoundError
        If the store has no manifest.
    ValueError
        If the manifest or a stored file is malformed.
    TypeError
        If a stored array's dtype is not supported.
    """
    root = Path(root)
    entries = read_manifest(root)["entries"]
    stored = {
        full_key: (
            _dtype_name(canonical.dtype),
            list(canonical.shape),
            _hash_canonical(canonical),
        )
        for full_key, _, canonical in _stored_arrays(root)
    }
    differences = []
    for key in sorted(entries.keys() | stored.keys()):
        if key not in stored:
            differences.append(Difference(key, "missing", 0, math.inf, math.inf))
            continue
        if key not in entries:
            differences.append(Difference(key, "unexpected", 0, math.inf, math.inf))
            continue
        dtype, shape, digest = stored[key]
        entry = entries[key]
        if dtype != entry["dtype"]:
            differences.append(Difference(key, "dtype", 0, math.inf, math.inf))
        elif shape != entry["shape"]:
            differences.append(Difference(key, "shape", 0, math.inf, math.inf))
        elif digest != entry["hash"]:
            differences.append(Difference(key, "value", -1, math.inf, math.inf))
    return differences


def diff_manifests(old: dict, new: dict) -> list[str]:
    """List what changed from one manifest to another.

    Each line is one word, a space and what it is about.  First comes one line per
    fingerprint field that differs, in the order of :class:`Fingerprint`:
    ``fingerprint <field>: <old> -> <new>``.  Then the entries, sorted by key:
    ``added <key>``, ``removed <key>``, ``changed <key>`` when the hash differs, and
    ``portable <key>`` when the ``portable`` flag differs.  A flag that changes along
    with the hash gives both lines, so that a weakened or strengthened comparison
    always shows, even beside a changed value.

    Parameters
    ----------
    old, new : dict
        Two manifests, as :func:`read_manifest` returns them.

    Returns
    -------
    list of str
        The lines; empty when nothing changed.

    Raises
    ------
    ValueError
        If either manifest does not have the layout this store writes.
    """
    _check_manifest(old, "the old manifest")
    _check_manifest(new, "the new manifest")
    lines = []
    for field in _FINGERPRINT_FIELDS:
        before, after = old["fingerprint"][field], new["fingerprint"][field]
        if before != after:
            lines.append(f"fingerprint {field}: {before} -> {after}")
    old_entries, new_entries = old["entries"], new["entries"]
    for key in sorted(old_entries.keys() | new_entries.keys()):
        if key not in old_entries:
            lines.append(f"added {key}")
        elif key not in new_entries:
            lines.append(f"removed {key}")
        else:
            if old_entries[key]["hash"] != new_entries[key]["hash"]:
                lines.append(f"changed {key}")
            if old_entries[key].get("portable") != new_entries[key].get("portable"):
                lines.append(f"portable {key}")
    return lines
