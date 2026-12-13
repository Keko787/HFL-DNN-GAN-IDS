"""Restricted unpickling for bytes that arrive over a HERMES link.

Senders still write ``pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)``,
so the bytes on the wire are what they always were. This module is the
receiving side. A pickle names the callables it wants run, so ``pickle.loads``
on bytes from a socket lets whoever wrote them run code in the receiver.
:func:`loads` builds only:

* plain containers and scalars (the pickle opcodes for them run no code);
* the HERMES message types: every dataclass and Enum defined in a
  ``hermes.types`` module, and the transport's own wire classes
  (:data:`_TRANSPORT_TYPES`);
* numpy arrays and scalars of plain dtypes (bool, integer, float, complex,
  fixed-width bytes and text), rebuilt here from their raw bytes.

numpy is not handed its own pickle helpers. numpy trusts the flags in a
pickled dtype's state, and ``np.ndarray(shape, object, buffer)`` builds an
object array from raw bytes, so a crafted frame could make numpy read object
pointers from attacker bytes. Here a dtype is rebuilt from its type code and
byte order only, an array from a byte buffer whose length must match its
shape, and object, structured, sub-array and datetime dtypes are refused.

The unpickler is :class:`pickle._Unpickler`, the pure-Python one, because it
lets this module also check the opcodes that change existing objects: state
(``BUILD``) may be set only on instances of the message types, and items
added only to plain lists, dicts and sets, so a frame cannot set attributes
on a class or a module. Decoding a 110 KB ``DiscPush`` takes about 150 µs,
against 12 µs for ``pickle.loads`` (13 Dec 2026, Windows, Python 3.11,
numpy 1.26); almost all of it is the pure-Python opcode loop.

Anything else raises :class:`UnsafePayloadError` naming what was refused.
"""

from __future__ import annotations

import dataclasses
import enum
import importlib
import io
import math
import pickle
import pkgutil
import re
import threading
from typing import Any, Dict, FrozenSet, Optional, Tuple

import numpy as np

__all__ = ["UnsafePayloadError", "loads"]


class UnsafePayloadError(pickle.UnpicklingError):
    """The bytes ask for something a HERMES message never contains."""


# Wire classes defined outside hermes.types: the links' registration frames
# and the dock's clock markers.
_TRANSPORT_TYPES: Tuple[Tuple[str, str], ...] = (
    ("hermes.transport.tcp_rf_link", "_DeviceRegistrationMessage"),
    ("hermes.transport.tcp_rf_link", "_DeviceRegistrationAck"),
    ("hermes.transport.tcp_dock_link", "_MuleRegistrationMessage"),
    ("hermes.transport.dock_link", "DockClockMarker"),
)

# Builtin types a pickle may name. At protocol 5 only ``complex`` is written
# by name; sets, frozensets and bytearrays have opcodes of their own, and
# ``bytearray(n)`` would let a few bytes of frame allocate n.
_BUILTINS: Dict[Tuple[str, str], type] = {
    ("builtins", "complex"): complex,
}

# dtype kinds an array or scalar may have: bool, signed and unsigned integer,
# float, complex, fixed-width bytes and text. None of them holds pointers.
_PLAIN_KINDS = frozenset("biufcSU")
_FLEXIBLE_KINDS = frozenset("SU")
_DTYPE_SPEC = re.compile(r"^[A-Za-z?]{1,2}[0-9]{0,6}$")

_types_lock = threading.Lock()
_message_types: Optional[Dict[Tuple[str, str], type]] = None
_message_type_set: FrozenSet[type] = frozenset()


def _refuse(what: str) -> UnsafePayloadError:
    return UnsafePayloadError(f"refusing to load {what}: not part of a HERMES message")


def message_types() -> Dict[Tuple[str, str], type]:
    """``(module, qualname) -> class`` for every type a HERMES message may hold.

    Built on first use: importing the transport modules at import time would
    be circular (they import the wire, which imports this module).
    """
    global _message_types, _message_type_set
    if _message_types is not None:
        return _message_types
    with _types_lock:
        if _message_types is not None:
            return _message_types
        found: Dict[Tuple[str, str], type] = {}
        package = importlib.import_module("hermes.types")
        names = [package.__name__] + [
            f"{package.__name__}.{m.name}" for m in pkgutil.iter_modules(package.__path__)
        ]
        for name in names:
            module = importlib.import_module(name)
            for obj in vars(module).values():
                if (
                    isinstance(obj, type)
                    and obj.__module__ == name
                    and (dataclasses.is_dataclass(obj) or issubclass(obj, enum.Enum))
                ):
                    found[(name, obj.__qualname__)] = obj
        for module_name, qualname in _TRANSPORT_TYPES:
            cls = getattr(importlib.import_module(module_name), qualname)
            if not dataclasses.is_dataclass(cls):
                raise TypeError(f"{module_name}.{qualname} is not a dataclass")
            found[(module_name, qualname)] = cls
        _message_type_set = frozenset(found.values())
        _message_types = found
        return found


# --------------------------------------------------------------------------- #
# numpy, rebuilt from raw bytes
# --------------------------------------------------------------------------- #

class _NDArrayName:
    """Stands for ``numpy.ndarray`` in a pickle: an argument, never a callable."""

    __slots__ = ()


_NDARRAY = _NDArrayName()


class _PendingDType:
    """A ``numpy.dtype(...)`` call; its ``BUILD`` replaces it with a real dtype."""

    __slots__ = ("base",)

    def __init__(self, base: np.dtype) -> None:
        self.base = base


class _PendingArray:
    """A ``_reconstruct(ndarray, ...)`` call; its ``BUILD`` replaces it with the array."""

    __slots__ = ()


def _plain_dtype(spec: Any) -> np.dtype:
    if not isinstance(spec, str) or not _DTYPE_SPEC.match(spec):
        raise _refuse(f"numpy dtype {spec!r}")
    try:
        dt = np.dtype(spec)
    except (TypeError, ValueError) as e:
        raise _refuse(f"numpy dtype {spec!r}") from e
    _check_dtype(dt)
    return dt


def _check_dtype(dt: Any) -> np.dtype:
    if (
        not isinstance(dt, np.dtype)
        or dt.kind not in _PLAIN_KINDS
        or dt.fields is not None
        or dt.subdtype is not None
        or dt.hasobject
    ):
        raise _refuse(f"numpy dtype {dt!r}")
    return dt


def _built_dtype(pending: _PendingDType, state: Any) -> np.dtype:
    """The dtype a numpy dtype pickle describes, from its type code and byte order only.

    numpy's own ``__setstate__`` would also take the pickled element size,
    alignment and flags; flags that claim no objects for a dtype that holds
    them let numpy read pointers from raw bytes.
    """
    if not (isinstance(state, tuple) and len(state) == 8 and state[0] == 3):
        raise _refuse(f"numpy dtype state {state!r}")
    _version, byteorder, subarray, names, fields, elsize, _alignment, _flags = state
    if subarray is not None or names is not None or fields is not None:
        raise _refuse("a structured or sub-array numpy dtype")
    dt = pending.base
    if dt.kind in _FLEXIBLE_KINDS:
        if elsize != dt.itemsize:
            raise _refuse(f"numpy dtype {dt!r} with element size {elsize!r}")
    elif elsize != -1:
        raise _refuse(f"numpy dtype {dt!r} with element size {elsize!r}")
    if byteorder in ("<", ">"):
        dt = dt.newbyteorder(byteorder)
    elif byteorder not in ("|", "="):
        raise _refuse(f"numpy byte order {byteorder!r}")
    # Rebuilt from its string, as numpy's own unpickling does, so this host's
    # byte order is labelled "=" rather than "<" or ">".
    return _check_dtype(np.dtype(dt.str))


def _check_shape(shape: Any) -> Tuple[int, ...]:
    if not isinstance(shape, tuple) or not all(
        type(n) is int and n >= 0 for n in shape
    ):
        raise _refuse(f"numpy shape {shape!r}")
    return shape


def _array_bytes(buf: Any, dt: np.dtype, shape: Tuple[int, ...]) -> Any:
    if not isinstance(buf, (bytes, bytearray)):
        raise _refuse(f"numpy array data of type {type(buf).__name__}")
    if len(buf) != math.prod(shape) * dt.itemsize:
        raise _refuse(
            f"numpy array data of {len(buf)} bytes for shape {shape} of {dt}"
        )
    return buf


def _frombuffer(buf: Any, dtype: Any, shape: Any, order: Any) -> np.ndarray:
    """numpy's ``_frombuffer``: a contiguous array over the pickled bytes, checked first."""
    dt = _check_dtype(dtype)
    shape = _check_shape(shape)
    if order not in ("C", "F"):
        raise _refuse(f"numpy array order {order!r}")
    buf = _array_bytes(buf, dt, shape)
    return np.frombuffer(buf, dtype=dt).reshape(shape, order=order)


def _array_from_state(state: Any) -> np.ndarray:
    """What numpy's ``ndarray.__setstate__`` builds, for plain dtypes: an owned, writable copy."""
    if not (isinstance(state, tuple) and len(state) == 5 and state[0] == 1):
        raise _refuse(f"numpy array state of type {type(state).__name__}")
    _version, shape, dtype, is_fortran, raw = state
    dt = _check_dtype(dtype)
    shape = _check_shape(shape)
    if type(is_fortran) is not bool:
        raise _refuse(f"numpy array order flag {is_fortran!r}")
    order = "F" if is_fortran else "C"
    raw = _array_bytes(raw, dt, shape)
    return np.frombuffer(raw, dtype=dt).reshape(shape, order=order).copy(order=order)


def _scalar(dtype: Any, data: Any = None) -> np.generic:
    """numpy's ``scalar``: one element of ``dtype`` read from ``data``.

    ``data`` is required: without it numpy allocates an element of the
    dtype's size, which the pickle names, from no bytes of frame.
    """
    dt = _check_dtype(dtype)
    if not isinstance(data, bytes) or len(data) < dt.itemsize:
        raise _refuse(f"numpy scalar data {type(data).__name__} for {dt}")
    return np.frombuffer(data, dtype=dt, count=1)[0]


# --------------------------------------------------------------------------- #
# The unpickler
# --------------------------------------------------------------------------- #

class _HermesUnpickler(pickle._Unpickler):  # noqa: SLF001 — pure-Python on purpose (module docstring)
    dispatch = dict(pickle._Unpickler.dispatch)  # noqa: SLF001

    def __init__(self, data: bytes) -> None:
        super().__init__(io.BytesIO(data))
        self._types = message_types()
        self._type_set = _message_type_set
        self._open = 0  # dtypes and arrays called but not yet given their state
        self._globals: Dict[Tuple[str, str], Any] = {
            ("numpy", "dtype"): self._new_dtype,
            ("numpy", "ndarray"): _NDARRAY,
        }
        for core in ("numpy.core", "numpy._core"):  # numpy 1.x and 2.x names
            self._globals[(f"{core}.multiarray", "_reconstruct")] = self._reconstruct
            self._globals[(f"{core}.multiarray", "scalar")] = _scalar
            self._globals[(f"{core}.numeric", "_frombuffer")] = _frombuffer

    def load(self) -> Any:
        obj = super().load()
        if self._open:
            raise _refuse("a numpy dtype or array that was never given its state")
        return obj

    # -- globals ------------------------------------------------------------ #

    def find_class(self, module: str, name: str) -> Any:
        key = (module, name)
        found = self._types.get(key) or _BUILTINS.get(key) or self._globals.get(key)
        if found is None:
            raise _refuse(f"{module}.{name}")
        return found

    def _new_dtype(self, spec: Any, align: Any = False, copy: Any = True) -> _PendingDType:
        pending = _PendingDType(_plain_dtype(spec))
        self._open += 1
        return pending

    def _reconstruct(self, subtype: Any, shape: Any, typecode: Any) -> _PendingArray:
        if subtype is not _NDARRAY or shape != (0,) or typecode != b"b":
            raise _refuse("a numpy array subclass or a malformed array")
        self._open += 1
        return _PendingArray()

    # -- opcodes that call or change objects -------------------------------- #

    def _replace(self, old: Any, new: Any) -> None:
        """Put ``new`` where ``old`` is on the stack and in the memo."""
        self.stack[-1] = new
        for key, value in self.memo.items():
            if value is old:
                self.memo[key] = new

    def load_build(self) -> None:
        inst = self.stack[-2]
        cls = type(inst)
        if cls is _PendingDType:
            state = self.stack.pop()
            self._replace(inst, _built_dtype(inst, state))
            self._open -= 1
        elif cls is _PendingArray:
            state = self.stack.pop()
            self._replace(inst, _array_from_state(state))
            self._open -= 1
        elif cls in self._type_set and not isinstance(inst, enum.Enum):
            super().load_build()
        else:
            raise _refuse(f"state set on {cls.__module__}.{cls.__qualname__}")

    dispatch[pickle.BUILD[0]] = load_build

    # A dtype or array placeholder is given its state by the BUILD that follows
    # it, which swaps it for the real object on the stack and in the memo. A
    # copy taken before that BUILD (from the memo, or by DUP) would keep the
    # placeholder wherever it was put; numpy's own pickles never take one.

    def _check_not_pending(self) -> None:
        if type(self.stack[-1]) in (_PendingDType, _PendingArray):
            raise _refuse("a numpy dtype or array copied before it was given its state")

    def load_get(self) -> None:
        super().load_get()
        self._check_not_pending()

    dispatch[pickle.GET[0]] = load_get

    def load_binget(self) -> None:
        super().load_binget()
        self._check_not_pending()

    dispatch[pickle.BINGET[0]] = load_binget

    def load_long_binget(self) -> None:
        super().load_long_binget()
        self._check_not_pending()

    dispatch[pickle.LONG_BINGET[0]] = load_long_binget

    def load_dup(self) -> None:
        super().load_dup()
        self._check_not_pending()

    dispatch[pickle.DUP[0]] = load_dup

    def load_reduce(self) -> None:
        func = self.stack[-2]
        if not (func in self._type_set or func in self._globals.values() or func in _BUILTINS.values()):
            raise _refuse(f"a call to {func!r}")
        super().load_reduce()

    dispatch[pickle.REDUCE[0]] = load_reduce

    def load_newobj(self) -> None:
        self._check_new(self.stack[-2])
        super().load_newobj()

    dispatch[pickle.NEWOBJ[0]] = load_newobj

    def load_newobj_ex(self) -> None:
        self._check_new(self.stack[-3])
        super().load_newobj_ex()

    dispatch[pickle.NEWOBJ_EX[0]] = load_newobj_ex

    def _check_new(self, cls: Any) -> None:
        if not (cls in self._type_set or cls in _BUILTINS.values()):
            raise _refuse(f"a new {cls!r}")

    def _refuse_opcode(self) -> None:
        raise _refuse("a protocol 0/1 instance or a copyreg extension")

    for _op in (pickle.INST, pickle.OBJ, pickle.EXT1, pickle.EXT2, pickle.EXT4):
        dispatch[_op[0]] = _refuse_opcode
    del _op

    def load_append(self) -> None:
        self._check_target(self.stack[-2], list)
        super().load_append()

    dispatch[pickle.APPEND[0]] = load_append

    def load_appends(self) -> None:
        self._check_target(self.metastack[-1][-1] if self.metastack else None, list)
        super().load_appends()

    dispatch[pickle.APPENDS[0]] = load_appends

    def load_setitem(self) -> None:
        self._check_target(self.stack[-3], dict)
        super().load_setitem()

    dispatch[pickle.SETITEM[0]] = load_setitem

    def load_setitems(self) -> None:
        self._check_target(self.metastack[-1][-1] if self.metastack else None, dict)
        super().load_setitems()

    dispatch[pickle.SETITEMS[0]] = load_setitems

    def load_additems(self) -> None:
        self._check_target(self.metastack[-1][-1] if self.metastack else None, set)
        super().load_additems()

    dispatch[pickle.ADDITEMS[0]] = load_additems

    @staticmethod
    def _check_target(target: Any, kind: type) -> None:
        if type(target) is not kind:
            raise _refuse(f"items added to {type(target).__name__}, not a {kind.__name__}")


def loads(data: bytes) -> Any:
    """Unpickle ``data``, which came from a peer, building only what a HERMES message holds.

    Raises :class:`UnsafePayloadError` for anything else, and the usual
    ``pickle.UnpicklingError`` / ``EOFError`` / ``ValueError`` family for
    malformed bytes.
    """
    return _HermesUnpickler(data).load()
