"""Speak ROS 2 without ROS 2.

ROS 2 is a naming convention on top of DDS: a topic ``/foo`` is the DDS topic
``rt/foo``, and ``geometry_msgs/msg/Twist`` is the DDS type
``geometry_msgs::msg::dds_::Twist_``. Follow that convention and a plain Python
process can exchange messages with any ROS 2 node, which is what lets the
dashboard drive Gita with no Docker or ROS install on the laptop.

Why publishers go through ctypes instead of cyclonedds' Python classes
----------------------------------------------------------------------
This is a safety issue, not a style choice. Foxy's Fast-DDS predates the XTypes
TYPE_INFORMATION discovery field and misparses it into an enormous allocation:
a writer that advertises the field gets the ROS node OOM-killed during
discovery, before a single message is sent. On the real robot that would be a
crashed process on Gita.

The Python binding cannot omit the field, because it needs type info to build
its serializer. The C API only attaches it when a topic descriptor sets
DDS_TOPIC_XTYPES_METADATA, so the descriptors below deliberately do not.
scripts/test_foxy_interop.sh proves this against a real Foxy node, and
tests/test_dds.py guards it. Rerun both before changing this file or the pinned
cyclonedds version: the descriptor layout is Cyclone's private API.

Scanning still uses the Python classes. It only creates built-in readers, which
announce nothing, and was verified not to disturb Foxy.
"""

from __future__ import annotations

import ctypes as ct
import logging
import time
from dataclasses import dataclass
from typing import Any

from cyclonedds.builtin import (
    BuiltinDataReader,
    BuiltinTopicDcpsPublication,
    BuiltinTopicDcpsSubscription,
)
from cyclonedds.domain import Domain, DomainParticipant
from cyclonedds.internal import load_cyclonedds

log = logging.getLogger(__name__)

_DDS = load_cyclonedds()

# From dds_opcodes.h.
_OP_RTS = 0x00 << 24
_OP_ADR = 0x01 << 24
_TYPE_4BY = 0x03 << 16
_TYPE_8BY = 0x04 << 16
_TYPE_STR = 0x05 << 16
_TYPE_BLN = 0x0E << 16

# From dds_public_qosdefs.h. XCDR1 is classic CDR, the only encoding Foxy reads.
_RELIABILITY_RELIABLE = 1
_DURABILITY_VOLATILE = 0
_HISTORY_KEEP_LAST = 0
_REPRESENTATION_XCDR1 = 0

_BLOCKING_NS = 100_000_000


class _MetaSer(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("sz", ct.c_uint32)]


class _TopicDescriptor(ct.Structure):
    """dds_topic_descriptor_t. Layout is exact for the pinned cyclonedds."""

    _fields_ = [
        ("m_size", ct.c_uint32),
        ("m_align", ct.c_uint32),
        ("m_flagset", ct.c_uint32),
        ("m_nkeys", ct.c_uint32),
        ("m_typename", ct.c_char_p),
        ("m_keys", ct.c_void_p),
        ("m_nops", ct.c_uint32),
        ("m_ops", ct.POINTER(ct.c_uint32)),
        ("m_meta", ct.c_char_p),
        ("type_information", _MetaSer),
        ("type_mapping", _MetaSer),
        ("restrict_data_representation", ct.c_uint32),
    ]


class _Twist(ct.Structure):
    # Twist is two nested Vector3s. Final structs add nothing on the wire, so
    # this flat layout serializes identically.
    _fields_ = [
        ("linear_x", ct.c_double),
        ("linear_y", ct.c_double),
        ("linear_z", ct.c_double),
        ("angular_x", ct.c_double),
        ("angular_y", ct.c_double),
        ("angular_z", ct.c_double),
    ]


class _String(ct.Structure):
    _fields_ = [("data", ct.c_char_p)]


class _Bool(ct.Structure):
    _fields_ = [("data", ct.c_bool)]


class _Int32(ct.Structure):
    _fields_ = [("data", ct.c_int32)]


_FIELD_OPS: dict[Any, int] = {
    ct.c_double: _TYPE_8BY,
    ct.c_int32: _TYPE_4BY,
    ct.c_bool: _TYPE_BLN,
    ct.c_char_p: _TYPE_STR,
}


@dataclass(frozen=True)
class RosType:
    ros_name: str
    struct: type[ct.Structure]

    @property
    def dds_name(self) -> bytes:
        package, kind, name = self.ros_name.split("/")
        return f"{package}::{kind}::dds_::{name}_".encode()

    def descriptor(self) -> tuple[_TopicDescriptor, ct.Array]:
        """Describe the type to Cyclone. No XTypes metadata, by design."""
        ops: list[int] = []
        for name, field_type in self.struct._fields_:
            ops += [_OP_ADR | _FIELD_OPS[field_type], getattr(self.struct, name).offset]
        ops.append(_OP_RTS)
        op_array = (ct.c_uint32 * len(ops))(*ops)
        descriptor = _TopicDescriptor(
            m_size=ct.sizeof(self.struct),
            m_align=ct.alignment(self.struct),
            m_flagset=0,
            m_nkeys=0,
            m_typename=self.dds_name,
            m_keys=None,
            m_nops=len(self.struct._fields_) + 1,
            m_ops=ct.cast(op_array, ct.POINTER(ct.c_uint32)),
            m_meta=b"",
        )
        return descriptor, op_array


TWIST = "geometry_msgs/msg/Twist"
# The course's Gita bridge uses example_interfaces/Bool for its stand and pair
# commands. It is one bool on the wire, the same as std_msgs/Bool.
EXAMPLE_BOOL = "example_interfaces/msg/Bool"
MESSAGE_TYPES: dict[str, RosType] = {
    TWIST: RosType(TWIST, _Twist),
    EXAMPLE_BOOL: RosType(EXAMPLE_BOOL, _Bool),
    "std_msgs/msg/String": RosType("std_msgs/msg/String", _String),
    "std_msgs/msg/Bool": RosType("std_msgs/msg/Bool", _Bool),
    "std_msgs/msg/Int32": RosType("std_msgs/msg/Int32", _Int32),
}


def to_dds_topic(ros_topic: str) -> str:
    return "rt/" + ros_topic.lstrip("/")


def to_ros_name(dds_topic: str) -> tuple[str, str]:
    """Split a DDS topic into (kind, ROS name)."""
    prefixes = {"rt/": "topic", "rq/": "service", "rr/": "service", "rs/": "service"}
    for prefix, kind in prefixes.items():
        if dds_topic.startswith(prefix):
            name = "/" + dds_topic[len(prefix) :]
            for suffix in ("Request", "Reply"):
                name = name.removesuffix(suffix)
            return kind, name
    return "dds", dds_topic


def to_ros_type(dds_type: str) -> str:
    """``a::msg::dds_::B_`` becomes ``a/msg/B``."""
    return dds_type.replace("::dds_::", "::").rstrip("_").replace("::", "/")


def domain_config(interface: str | None = None, peers: list[str] | None = None) -> str | None:
    """Cyclone XML to pin the network card and add unicast peers.

    Peers matter when multicast is filtered, which is common on managed Wi-Fi:
    without them, discovery simply finds nothing.
    """
    if not interface and not peers:
        return None
    parts = ["<CycloneDDS><Domain>"]
    if interface:
        parts.append(
            f'<General><Interfaces><NetworkInterface name="{interface}"/></Interfaces></General>'
        )
    if peers:
        entries = "".join(f'<Peer address="{peer}"/>' for peer in peers)
        parts.append(f"<Discovery><Peers>{entries}</Peers></Discovery>")
    parts.append("</Domain></CycloneDDS>")
    return "".join(parts)


@dataclass(slots=True)
class DiscoveredTopic:
    name: str
    kind: str
    type: str
    publishers: int = 0
    subscribers: int = 0


def scan(
    domain_id: int = 0,
    seconds: float = 3.0,
    interface: str | None = None,
    peers: list[str] | None = None,
) -> list[DiscoveredTopic]:
    """List what is visible on a domain: ``ros2 topic list -t`` with no ROS."""
    config = domain_config(interface, peers)
    domain = Domain(domain_id, config=config) if config else None
    participant = DomainParticipant(domain_id)
    readers = {
        "publishers": BuiltinDataReader(participant, BuiltinTopicDcpsPublication),
        "subscribers": BuiltinDataReader(participant, BuiltinTopicDcpsSubscription),
    }
    time.sleep(seconds)

    found: dict[tuple[str, str], DiscoveredTopic] = {}
    for role, reader in readers.items():
        for sample in reader.take(N=4096):
            # Disposed endpoints come back as bare keys with no topic attached.
            if not isinstance(getattr(sample, "topic_name", None), str):
                continue
            if sample.topic_name.startswith(("__", "DCPS")):  # DDS's own bookkeeping.
                continue
            kind, name = to_ros_name(sample.topic_name)
            entry = found.setdefault(
                (name, sample.type_name),
                DiscoveredTopic(name, kind, to_ros_type(sample.type_name)),
            )
            setattr(entry, role, getattr(entry, role) + 1)
    del domain
    return sorted(found.values(), key=lambda topic: (topic.kind, topic.name))


def _check(result: int, doing: str) -> int:
    if result < 0:
        raise RuntimeError(f"DDS error {result} while {doing}")
    return result


_DDS.dds_create_qos.restype = ct.c_void_p
_DDS.dds_qset_reliability.argtypes = [ct.c_void_p, ct.c_int, ct.c_int64]
_DDS.dds_qset_durability.argtypes = [ct.c_void_p, ct.c_int]
_DDS.dds_qset_history.argtypes = [ct.c_void_p, ct.c_int, ct.c_int32]
_DDS.dds_qset_data_representation.argtypes = [ct.c_void_p, ct.c_uint32, ct.POINTER(ct.c_int16)]
_DDS.dds_delete_qos.argtypes = [ct.c_void_p]
_DDS.dds_create_topic.argtypes = [
    ct.c_int32,
    ct.POINTER(_TopicDescriptor),
    ct.c_char_p,
    ct.c_void_p,
    ct.c_void_p,
]
_DDS.dds_create_topic.restype = ct.c_int32
_DDS.dds_create_writer.argtypes = [ct.c_int32, ct.c_int32, ct.c_void_p, ct.c_void_p]
_DDS.dds_create_writer.restype = ct.c_int32
_DDS.dds_write.argtypes = [ct.c_int32, ct.c_void_p]
_DDS.dds_write.restype = ct.c_int32
_DDS.dds_get_matched_subscriptions.argtypes = [ct.c_int32, ct.c_void_p, ct.c_size_t]
_DDS.dds_get_matched_subscriptions.restype = ct.c_int32
_DDS.dds_delete.argtypes = [ct.c_int32]
_DDS.dds_delete.restype = ct.c_int32


def _ros_writer_qos() -> ct.c_void_p:
    """ROS 2's default publisher profile, pinned to the encoding Foxy reads."""
    qos = _DDS.dds_create_qos()
    _DDS.dds_qset_reliability(qos, _RELIABILITY_RELIABLE, _BLOCKING_NS)
    _DDS.dds_qset_durability(qos, _DURABILITY_VOLATILE)
    _DDS.dds_qset_history(qos, _HISTORY_KEEP_LAST, 10)
    representations = (ct.c_int16 * 1)(_REPRESENTATION_XCDR1)
    _DDS.dds_qset_data_representation(qos, 1, representations)
    return qos


class RosPublisherSet:
    """Lazily created ROS 2 publishers on one DDS domain."""

    def __init__(
        self,
        domain_id: int = 0,
        interface: str | None = None,
        peers: list[str] | None = None,
    ) -> None:
        config = domain_config(interface, peers)
        self._domain = Domain(domain_id, config=config) if config else None
        self._participant = DomainParticipant(domain_id)
        self._writers: dict[tuple[str, str], int] = {}
        # Cyclone keeps pointing at descriptors, so they must outlive the topics.
        self._keepalive: list[Any] = []

    def _writer(self, ros_topic: str, ros_type: str) -> int:
        key = (ros_topic, ros_type)
        if key not in self._writers:
            descriptor, ops = MESSAGE_TYPES[ros_type].descriptor()
            self._keepalive += [descriptor, ops]
            qos = _ros_writer_qos()
            try:
                participant = self._participant._ref
                topic = _check(
                    _DDS.dds_create_topic(
                        participant,
                        ct.byref(descriptor),
                        to_dds_topic(ros_topic).encode(),
                        qos,
                        None,
                    ),
                    f"creating topic {ros_topic}",
                )
                self._writers[key] = _check(
                    _DDS.dds_create_writer(participant, topic, qos, None),
                    f"creating writer for {ros_topic}",
                )
            finally:
                _DDS.dds_delete_qos(qos)
        return self._writers[key]

    def _write(self, ros_topic: str, ros_type: str, message: ct.Structure) -> None:
        _check(
            _DDS.dds_write(self._writer(ros_topic, ros_type), ct.byref(message)),
            f"writing {ros_topic}",
        )

    def publish_twist(self, ros_topic: str, linear: float, angular: float) -> None:
        self._write(ros_topic, TWIST, _Twist(linear_x=linear, angular_z=angular))

    def publish_value(self, ros_topic: str, ros_type: str, value: Any) -> None:
        """Publish a ``std_msgs`` message with a single ``data`` field."""
        struct = MESSAGE_TYPES[ros_type].struct
        data = value.encode() if isinstance(value, str) else value
        self._write(ros_topic, ros_type, struct(data=data))

    def subscriber_count(self, ros_topic: str, ros_type: str) -> int:
        """How many ROS nodes are listening. Zero means commands go nowhere."""
        return _check(
            _DDS.dds_get_matched_subscriptions(self._writer(ros_topic, ros_type), None, 0),
            f"counting subscribers of {ros_topic}",
        )

    def close(self) -> None:
        for writer in self._writers.values():
            _DDS.dds_delete(writer)
        self._writers.clear()
