"""The wire decoder refuses frames that would run code or forge memory.

``hermes.transport.wire.decode_message`` used to hand every TCP frame body to
``pickle.loads``. A pickle names the callables it wants run, so any peer that
could reach a mule's RF port or a cluster's dock port could run code in that
process with its first frame, before registration or any link token was
checked. The decoder now loads only the HERMES message types and numpy arrays
and scalars of plain dtypes, rebuilt through checked helpers.

The crafted payloads here call a function of this module (``_record_call``) or
``builtins.eval("1 + 1")``, never anything with an effect outside the test.

The sender is unchanged: frames are still ``pickle.dumps`` at
``HIGHEST_PROTOCOL``, byte for byte, so recorded runs' message sizes stay the
same; the guards at the end pin that and the decoded values.
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from hermes.transport.wire import WireError, decode_message, encode_message
from hermes.types import (
    ClusterAmendment,
    ContactHistory,
    ContactRecord,
    DeliveryAck,
    DeliveryOutcome,
    DeviceID,
    DiscPush,
    DownBundle,
    FLOpenSolicit,
    FLReadyAdv,
    FLState,
    GradientSubmission,
    MissionDeliveryLine,
    MissionDeliveryReport,
    MissionOutcome,
    MissionPass,
    MissionRoundCloseLine,
    MissionRoundCloseReport,
    MissionSlice,
    MuleID,
    PartialAggregate,
    SpectrumSig,
    UpBundle,
)
from hermes.types.bundles import BackhaulUpload

try:  # numpy >= 2 names its internals numpy._core
    from numpy._core.multiarray import _reconstruct
    from numpy._core.numeric import _frombuffer
except ImportError:  # numpy 1.x
    from numpy.core.multiarray import _reconstruct
    from numpy.core.numeric import _frombuffer

_HEADER = 9  # magic + version + length


# --------------------------------------------------------------------------- #
# Crafted payloads
# --------------------------------------------------------------------------- #

_CALLS: list = []


def _record_call(*args):
    """Stands in for an attacker's callable: records that it ran."""
    _CALLS.append(args)
    return "ran"


class _CallsRecorder:
    def __reduce__(self):
        return (_record_call, ("payload ran",))


class _CallsEval:
    def __reduce__(self):
        return (eval, ("1 + 1",))


class _ObjectArrayFromBuffer:
    """``np.ndarray(shape, object, buffer)``: object pointers read from bytes."""

    def __reduce__(self):
        return (np.ndarray, ((1,), np.dtype("O"), bytes(8)))


class _ForgedStructDType:
    """A structured dtype with an object field whose pickled flags say 'no objects'.

    numpy trusts the flags in a dtype's pickled state, so this dtype holds
    object pointers that numpy then treats as plain bytes.
    """

    def __reduce__(self):
        state = (3, "|", None, ("a",), {"a": (np.dtype("O"), 0)}, 8, 1, 0)
        return (np.dtype, ("V8", False, True), state)


class _ArrayOfForgedPointers:
    """An array of :class:`_ForgedStructDType` filled from raw bytes (all zero here)."""

    def __reduce__(self):
        state = (1, (1,), _ForgedStructDType(), False, bytes(8))
        return (_reconstruct, (np.ndarray, (0,), b"b"), state)


def _body(obj) -> bytes:
    return encode_message(obj)[_HEADER:]


@pytest.fixture(autouse=True)
def _clear_calls():
    _CALLS.clear()
    yield
    _CALLS.clear()


def test_a_frame_naming_a_function_is_refused_without_running_it():
    with pytest.raises(WireError):
        decode_message(_body(_CallsRecorder()))
    assert _CALLS == [], "the crafted frame ran code in the receiving process"


def test_a_frame_calling_a_builtin_is_refused():
    with pytest.raises(WireError):
        decode_message(_body(_CallsEval()))


def test_a_refused_frame_names_the_global_it_asked_for():
    with pytest.raises(WireError, match=r"builtins\.eval"):
        decode_message(_body(_CallsEval()))


def test_a_payload_nested_inside_a_real_message_is_refused():
    msg = DiscPush(
        mule_id=MuleID("m1"),
        mission_round=1,
        theta_disc=[np.zeros((2,), np.float32)],
        synth_batch=[_CallsRecorder()],
        weights_sig="sig",
    )
    with pytest.raises(WireError):
        decode_message(_body(msg))
    assert _CALLS == []


def test_an_object_array_built_from_raw_bytes_is_refused():
    with pytest.raises(WireError):
        decode_message(_body(_ObjectArrayFromBuffer()))


def test_an_array_of_a_dtype_with_forged_flags_is_refused():
    with pytest.raises(WireError):
        decode_message(_body(_ArrayOfForgedPointers()))


def test_an_object_dtype_array_is_refused():
    with pytest.raises(WireError):
        decode_message(_body(np.array([1, "a"], dtype=object)))


def test_a_frame_cannot_set_an_attribute_on_a_message_class():
    # Protocol 0 by hand: push the DiscPush class, then BUILD it with slot state
    # (None, {"weights_sig": "x"}), which plain pickle turns into
    # setattr(DiscPush, "weights_sig", "x").
    body = b"chermes.types.fl_messages\nDiscPush\n(N}S'weights_sig'\nS'x'\nstb."
    before = DiscPush.__dict__.get("weights_sig")
    try:
        with pytest.raises(WireError, match="state set on"):
            decode_message(body)
        assert DiscPush.__dict__.get("weights_sig") == before
    finally:
        if DiscPush.__dict__.get("weights_sig") != before:
            setattr(DiscPush, "weights_sig", before)


def test_a_dtype_that_never_gets_its_state_is_refused():
    class _BareDType:
        def __reduce__(self):
            return (np.dtype, ("f4", False, True))

    with pytest.raises(WireError, match="never given its state"):
        decode_message(_body([_BareDType()]))


def test_array_data_that_does_not_match_its_shape_is_refused():
    class _Short:
        def __reduce__(self):
            return (_frombuffer, (bytearray(8), np.dtype("f4"), (1000, 1000), "C"))

    with pytest.raises(WireError, match="8 bytes for shape"):
        decode_message(_body(_Short()))


def _op_str(s: str) -> bytes:
    b = s.encode()
    return pickle.SHORT_BINUNICODE + bytes([len(b)]) + b


def _op_global(module: str, name: str) -> bytes:
    return _op_str(module) + _op_str(name) + pickle.STACK_GLOBAL


_F8_STATE = (  # numpy's own state for dtype('<f8'): (3, '<', None, None, None, -1, -1, 0)
    pickle.MARK + pickle.BININT1 + bytes([3]) + _op_str("<")
    + pickle.NONE + pickle.NONE + pickle.NONE
    + pickle.BININT + (-1).to_bytes(4, "little", signed=True)
    + pickle.BININT + (-1).to_bytes(4, "little", signed=True)
    + pickle.BININT1 + bytes([0]) + pickle.TUPLE
)


def test_a_dtype_copied_out_of_the_memo_before_its_state_is_refused():
    # [] ; dtype('f8') pending, memo 1 ; append it to the list ; get it back from
    # the memo and BUILD it. The list would keep the placeholder, not a dtype.
    body = (
        pickle.PROTO + bytes([4])
        + pickle.EMPTY_LIST + pickle.BINPUT + bytes([0])
        + _op_global("numpy", "dtype") + _op_str("f8") + pickle.TUPLE1 + pickle.REDUCE
        + pickle.BINPUT + bytes([1])
        + pickle.APPEND
        + pickle.BINGET + bytes([1]) + _F8_STATE + pickle.BUILD
        + pickle.POP + pickle.STOP
    )
    with pytest.raises(WireError, match="before it was given its state"):
        decode_message(body)


def test_a_dtype_duplicated_before_its_state_is_refused():
    body = (
        pickle.PROTO + bytes([4])
        + pickle.EMPTY_LIST
        + _op_global("numpy", "dtype") + _op_str("f8") + pickle.TUPLE1 + pickle.REDUCE
        + pickle.DUP + _F8_STATE + pickle.BUILD
        + pickle.POP + pickle.APPEND + pickle.STOP
    )
    with pytest.raises(WireError, match="before it was given its state"):
        decode_message(body)


def test_a_frame_cannot_ask_for_a_large_bytearray():
    # bytearray(n) allocates n bytes from a few bytes of frame; protocol 5
    # writes a bytearray's bytes directly and never calls it.
    body = (
        pickle.PROTO + bytes([5])
        + _op_global("builtins", "bytearray")
        + pickle.BININT1 + bytes([16]) + pickle.TUPLE1 + pickle.REDUCE + pickle.STOP
    )
    with pytest.raises(WireError, match=r"builtins\.bytearray"):
        decode_message(body)


def test_a_numpy_scalar_without_its_bytes_is_refused():
    # numpy's scalar(dtype) with no data allocates an element of the dtype's
    # size, which a pickle names; a real scalar always carries its bytes.
    scalar = np.float64(0).__reduce__()[0]  # numpy's own scalar(), under its own name
    body = (
        pickle.PROTO + bytes([5])
        + _op_global(scalar.__module__, scalar.__name__)
        + _op_global("numpy", "dtype") + _op_str("f8") + pickle.TUPLE1 + pickle.REDUCE
        + _F8_STATE + pickle.BUILD
        + pickle.TUPLE1 + pickle.REDUCE + pickle.STOP
    )
    with pytest.raises(WireError, match="numpy scalar"):
        decode_message(body)


# --------------------------------------------------------------------------- #
# Guards: same bytes on the wire, same values out
# --------------------------------------------------------------------------- #

def _weights():
    return [
        np.arange(12, dtype=np.float32).reshape(3, 4),
        np.asfortranarray(np.arange(6, dtype=np.float64).reshape(2, 3)),
        np.arange(10, dtype=np.int64)[::3],  # not contiguous: the _reconstruct path
        np.zeros((0, 5), np.float32),
        np.array(2.5),
        np.array([True, False]),
        np.arange(4, dtype=">f4"),
        np.arange(6, dtype=np.uint8).reshape(2, 3).T,  # Fortran-contiguous view
    ]


def _messages():
    w = _weights()
    sig = SpectrumSig(bands=(1, 2), last_good_snr_per_band=(3.0, np.float64(4.0)),
                      contact_class_snr_db={"near": 20.0})
    up = UpBundle(
        mule_id=MuleID("m"),
        partial_aggregate=PartialAggregate(
            mule_id=MuleID("m"), mission_round=1, weights=w, num_examples=3,
            contributing_devices=(DeviceID("d"),), device_weights=(np.float32(0.5),),
        ),
        round_close_report=MissionRoundCloseReport(
            mule_id=MuleID("m"), mission_round=1, started_at=0.0, finished_at=1.0,
            lines=[MissionRoundCloseLine(device_id=DeviceID("d"),
                                         outcome=MissionOutcome.CLEAN, contact_ts=1.0,
                                         snr_db=np.float64(12.5))],
        ),
        contact_history=ContactHistory(mule_id=MuleID("m"), mission_round=1, records=[
            ContactRecord(device_id=DeviceID("d"), contact_ts=1.0, in_session=True),
        ]),
        prev_mission_delivery_report=MissionDeliveryReport(
            mule_id=MuleID("m"), mission_round=1, started_at=0.0, finished_at=1.0,
            lines=[MissionDeliveryLine(device_id=DeviceID("d"),
                                       outcome=list(DeliveryOutcome)[0], contact_ts=1.0)],
        ),
        backhaul=BackhaulUpload(carrier=1, snr_db=1.0, p_loss=0.0, t_start_s=0.0, upload_s=1.0),
    )
    down = DownBundle(
        mule_id=MuleID("m"),
        mission_slice=MissionSlice(mule_id=MuleID("m"), device_ids=(DeviceID("d"),),
                                   issued_round=1, issued_at=1.0),
        theta_disc=w,
        synth_batch=[np.ones((4, 3), np.float32)],
        cluster_amendments=ClusterAmendment(
            cluster_round=1, deadline_overrides={DeviceID("d"): 1.0},
            registry_deltas={DeviceID("d"): {"last_known_position": (0.0, 0.0, 0.0),
                                              "delivery_priority": 1, "spectrum_sig": sig}},
        ),
    )
    return [
        {"hello": "world", "n": 42, "s": {1, 2}, "f": frozenset({3}), "b": b"x", "ba": bytearray(b"y")},
        [np.float64(1.5), np.float32(2.5), np.int64(3), np.int32(-4), np.uint8(5), np.bool_(True),
         np.complex64(1 + 2j), complex(3, 4)],
        w,
        FLOpenSolicit(mule_id=MuleID("m"), mission_round=1, issued_at=1.0,
                      pass_kind=MissionPass.DELIVER, not_ready=(DeviceID("d"),)),
        FLReadyAdv(device_id=DeviceID("d"), state=FLState.FL_OPEN, performance_score=0.1,
                   diversity_adjusted=0.2, utility=np.float64(0.3),
                   last_round_outcome=MissionOutcome.CLEAN),
        DiscPush(mule_id=MuleID("m"), mission_round=1, theta_disc=w, synth_batch=w),
        GradientSubmission(device_id=DeviceID("d"), mule_id=MuleID("m"), mission_round=1,
                           delta_theta=w, num_examples=3, submitted_at=1.0),
        DeliveryAck(device_id=DeviceID("d"), mule_id=MuleID("m"), mission_round=1,
                    weights_sig="x", received_at=1.0),
        up,
        down,
    ]


def _assert_same(a, b, path="msg"):
    """``a`` (safe decode) matches ``b`` (plain pickle) in type, value and array layout."""
    assert type(a) is type(b), f"{path}: {type(a)} != {type(b)}"
    if isinstance(b, np.ndarray):
        assert a.dtype == b.dtype and a.dtype.str == b.dtype.str, f"{path}: dtype"
        assert a.dtype.byteorder == b.dtype.byteorder, f"{path}: byte order label"
        assert a.shape == b.shape, f"{path}: shape"
        assert a.flags.c_contiguous == b.flags.c_contiguous, f"{path}: C order"
        assert a.flags.f_contiguous == b.flags.f_contiguous, f"{path}: F order"
        assert a.flags.writeable == b.flags.writeable, f"{path}: writeable"
        np.testing.assert_array_equal(a, b)
    elif isinstance(b, np.generic):
        assert a.dtype == b.dtype and a == b, f"{path}: {a!r} != {b!r}"
    elif isinstance(b, (list, tuple)):
        assert len(a) == len(b), f"{path}: length"
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_same(x, y, f"{path}[{i}]")
    elif isinstance(b, dict):
        assert list(a.keys()) == list(b.keys()), f"{path}: keys"
        for k in b:
            _assert_same(a[k], b[k], f"{path}[{k!r}]")
    elif hasattr(b, "__dict__") and not isinstance(b, type):
        assert set(vars(a)) == set(vars(b)), f"{path}: fields"
        for k in vars(b):
            _assert_same(getattr(a, k), getattr(b, k), f"{path}.{k}")
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


@pytest.mark.parametrize("index", range(len(_messages())))
def test_a_message_decodes_as_plain_pickle_did(index):
    msg = _messages()[index]
    body = _body(msg)
    # Plain pickle.loads is the reference here on bytes this test made itself:
    # the safe decoder must give back what it gave before.
    _assert_same(decode_message(body), pickle.loads(body))


@pytest.mark.parametrize("index", range(len(_messages())))
def test_the_frame_body_is_still_plain_pickle_at_the_highest_protocol(index):
    msg = _messages()[index]
    assert _body(msg) == pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL)


def test_a_read_only_array_stays_read_only():
    a = np.arange(5, dtype=np.float32)
    a.setflags(write=False)
    out = decode_message(_body(a))
    np.testing.assert_array_equal(out, a)
    assert out.flags.writeable is False


def test_arrays_shared_inside_a_message_stay_shared():
    a = np.arange(3, dtype=np.float32)[::2]  # rebuilt through the _reconstruct path
    out = decode_message(_body([a, a, (a,)]))
    assert out[0] is out[1] is out[2][0]
    np.testing.assert_array_equal(out[0], a)
