import struct
import time

import pytest

from orchestra.mocap.natnet import (
    NAT_CONNECT,
    NatNetClient,
    StreamClock,
    encode_connect,
    parse_frame,
    parse_server_info,
    probe_server,
)

from .fake_motive import FakeMotive, encode_frame, encode_server_info

WAND = [(1, 0.1, 1.5, 0.2), (2, 0.1, 1.2, 0.05)]
VERSIONS = [(3, 0), (3, 1), (4, 0), (4, 1), (4, 2)]


@pytest.mark.parametrize("major,minor", VERSIONS)
def test_markers_decode_for_each_natnet_version(major, minor):
    payload = encode_frame(42, WAND, major, minor)
    frame = parse_frame(payload, major, minor)
    assert frame.number == 42
    assert [m.id for m in frame.markers] == [1, 2]
    assert frame.markers[0].y == pytest.approx(1.5)
    assert frame.markers[1].z == pytest.approx(0.05)


@pytest.mark.parametrize("major,minor", VERSIONS)
def test_other_tracked_assets_do_not_shift_the_markers(major, minor):
    """The room may have other assets live; skipping them must stay in sync."""
    payload = encode_frame(1, WAND, major, minor, rigid_bodies=3, skeletons=2, assets=2)
    frame = parse_frame(payload, major, minor)
    assert frame.rigid_body_count == 3
    assert frame.markers[1].y == pytest.approx(1.2)


@pytest.mark.parametrize("major,minor", VERSIONS)
def test_timestamp_is_read_past_force_plates_and_devices(major, minor):
    payload = encode_frame(1, WAND, major, minor, force_plates=2, devices=1, timestamp=12.25)
    assert parse_frame(payload, major, minor).motive_timestamp == pytest.approx(12.25)


def test_stream_clock_removes_wifi_burst_jitter():
    """Frames captured evenly but delivered in clumps must stay evenly spaced."""
    clock = StreamClock()
    period = 1 / 120
    # Every third frame is held up, then arrives together with the next two.
    arrivals = [10.0 + ((i // 3 + 1) * 3 - 1) * period for i in range(60)]
    times = [clock.to_local(i * period, arrival) for i, arrival in enumerate(arrivals)]
    gaps = [b - a for a, b in zip(times[10:], times[11:])]
    assert max(gaps) == pytest.approx(period, abs=2e-4)
    assert min(gaps) == pytest.approx(period, abs=2e-4)


def test_stream_clock_recovers_when_motive_restarts_its_clock():
    clock = StreamClock()
    clock.to_local(500.0, 1000.0)
    assert clock.to_local(0.0, 1000.1) == pytest.approx(1000.1)


def test_marker_set_members_are_labeled_by_their_model_id():
    labeled_id = (3 << 16) | 1
    frame = parse_frame(encode_frame(1, [(labeled_id, 0, 0, 0), (5, 0, 0, 0)], 4, 1), 4, 1)
    assert [m.labeled for m in frame.markers] == [True, False]


def test_legacy_markers_are_used_when_the_labeled_list_is_empty():
    payload = encode_frame(1, [], 4, 1, legacy=[(1, 2, 3), (4, 5, 6)])
    frame = parse_frame(payload, 4, 1)
    assert len(frame.markers) == 2
    assert frame.markers[1].x == pytest.approx(4)


def test_truncated_frames_raise_instead_of_yielding_junk():
    payload = encode_frame(1, WAND, 4, 1)
    with pytest.raises((ValueError, struct.error)):
        parse_frame(payload[:40], 4, 1)


def test_connect_packet_matches_natnet_framing():
    packet = encode_connect((4, 1, 0, 0))
    message, size = struct.unpack_from("<hh", packet)
    assert message == NAT_CONNECT
    assert size == 271
    assert packet[4:8] == b"Ping"
    assert packet[4 + 265 : 4 + 269] == bytes((4, 1, 0, 0))


def test_server_info_round_trip():
    info = parse_server_info(encode_server_info(4, 1)[4:])
    assert info.app_name == "Motive"
    assert info.natnet_version[:2] == (4, 1)


def test_probe_server_reports_nothing_when_no_one_answers():
    assert probe_server("127.0.0.1", timeout=0.05) is None


def test_client_learns_version_then_receives_frames_over_udp():
    received = []
    with FakeMotive(major=4, minor=1) as motive:
        client = NatNetClient(
            "127.0.0.1",
            received.append,
            multicast=False,
            local_ip="127.0.0.1",
            command_port=motive.port,
        )
        client.start()
        try:
            deadline = time.monotonic() + 2
            while client.server is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert client.server is not None
            motive.send_frame(7, WAND)
            while not received and time.monotonic() < deadline:
                time.sleep(0.01)
        finally:
            client.stop()
    assert received[0].number == 7
    assert received[0].markers[0].y == pytest.approx(1.5)


@pytest.mark.parametrize("major,minor", VERSIONS)
def test_rigid_bodies_decode_with_their_pose_and_tracking(major, minor):
    """The Spells page's wands are rigid bodies: ID, pose and whether tracked."""
    wands = [(1, 0.5, 1.2, -0.3, 0.0, 0.7071, 0.0, 0.7071, True), (2, -1.0, 0.9, 2.0, 0, 0, 0, 1, False)]
    payload = encode_frame(5, WAND, major, minor, bodies=wands, skeletons=1, assets=1)
    frame = parse_frame(payload, major, minor)
    assert frame.rigid_body_count == 2
    first, second = frame.rigid_bodies
    assert (first.id, second.id) == (1, 2)
    assert (first.x, first.y, first.z) == pytest.approx((0.5, 1.2, -0.3))
    assert (first.qy, first.qw) == pytest.approx((0.7071, 0.7071))
    assert first.tracked and not second.tracked
    # The markers after them are still read right.
    assert frame.markers[1].y == pytest.approx(1.2)
