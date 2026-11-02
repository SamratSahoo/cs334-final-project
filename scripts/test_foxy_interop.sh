#!/usr/bin/env bash
# Proves the dashboard's DDS publisher is safe and effective against ROS 2 Foxy.
#
# A real rclpy node on Foxy's default Fast-DDS stands in for the robot. The
# publisher runs from a plain Python container with no ROS installed, the same
# code path the laptop uses. Containers are needed because macOS cannot share a
# network with Docker's Linux VM. The Python side runs under x86 emulation only
# because cyclonedds ships no Linux ARM wheel; DDS is architecture independent.
#
# Passes only if the node survives, every message arrives, and our discovery
# announcements omit TYPE_INFORMATION. That field gets Foxy nodes OOM-killed, so
# rerun this before changing orchestra/robots/dds.py or the cyclonedds version.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
network="orchestra-interop-$$"
node="orchestra-fake-gita-$$"
cleanup() {
    docker rm -f "$node" >/dev/null 2>&1 || true
    docker network rm "$network" >/dev/null 2>&1 || true
    rm -rf "$work"
}
trap cleanup EXIT

cp "$root/orchestra/robots/dds.py" "$work/dds.py"

cat >"$work/robot.py" <<'PY'
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import String

class FakeRobot(Node):
    def __init__(self):
        super().__init__("fake_gita")
        self.twists = 0
        self.create_subscription(Twist, "/gita/cmd_vel", self.on_twist, 10)
        self.create_subscription(String, "/gita/command", self.on_command, 10)

    def on_twist(self, message):
        self.twists += 1
        assert abs(message.linear.x - 0.25) < 1e-9 and abs(message.angular.z + 0.5) < 1e-9
        print(f"TWIST {self.twists}", flush=True)

    def on_command(self, message):
        print(f"COMMAND {message.data}", flush=True)

rclpy.init()
rclpy.spin(FakeRobot())
PY

cat >"$work/client.py" <<'PY'
import importlib.util, sys, time
spec = importlib.util.spec_from_file_location("dds", "/work/dds.py")
dds = importlib.util.module_from_spec(spec)
sys.modules["dds"] = dds
spec.loader.exec_module(dds)

topics = {t.name: t for t in dds.scan(0, seconds=4)}
assert "/gita/cmd_vel" in topics, f"scan missed the robot: {sorted(topics)}"
assert topics["/gita/cmd_vel"].type == dds.TWIST
print("SCAN ok", flush=True)

ros = dds.RosPublisherSet(0)
for _ in range(200):
    if ros.subscriber_count("/gita/cmd_vel", dds.TWIST):
        break
    time.sleep(0.05)
time.sleep(1.0)  # Fast-DDS finishes its side of discovery after ours.
for _ in range(60):
    ros.publish_twist("/gita/cmd_vel", 0.25, -0.5)
    time.sleep(0.02)
for _ in range(100):
    if ros.subscriber_count("/gita/command", "std_msgs/msg/String"):
        break
    time.sleep(0.05)
time.sleep(1.0)
ros.publish_value("/gita/command", "std_msgs/msg/String", "stand")
time.sleep(0.5)
print("SENT", flush=True)
PY

cat >"$work/announcements.py" <<'PY'
import re, sys
TYPE_INFORMATION = 0x0075
CYCLONE_VENDOR = bytes.fromhex("0110")
packets, current = [], None
for line in open(sys.argv[1]):
    if re.match(r"^\d\d:", line):
        current = bytearray()
        packets.append(current)
    else:
        match = re.match(r"\s+0x[0-9a-f]+:\s+((?:[0-9a-f]{2,4} ?)+)", line)
        if match and current is not None:
            current += bytes.fromhex(match.group(1).replace(" ", ""))
seen = advertised = 0
for packet in packets:
    start = packet.find(b"RTPS")
    if start < 0 or packet[start + 6 : start + 8] != CYCLONE_VENDOR:
        continue
    at = start + 20
    while at + 24 <= len(packet):
        kind, flags = packet[at], packet[at + 1]
        length = int.from_bytes(packet[at + 2 : at + 4], "little")
        if kind == 0x15 and flags & 0x04 and packet[at + 12 : at + 16] == bytes.fromhex("000003c2"):
            seen += 1
            cursor = at + 8 + int.from_bytes(packet[at + 6 : at + 8], "little") + 4
            while cursor + 4 <= len(packet):
                parameter = int.from_bytes(packet[cursor : cursor + 2], "little")
                size = int.from_bytes(packet[cursor + 2 : cursor + 4], "little")
                if parameter == 1:
                    break
                advertised += parameter == TYPE_INFORMATION
                cursor += 4 + size
        if length == 0:
            break
        at += 4 + length
print(f"writer announcements captured: {seen}, advertising TYPE_INFORMATION: {advertised}")
sys.exit(0 if seen and not advertised else 1)
PY

docker network create "$network" >/dev/null
# The capped descriptor limit stops Fast-DDS over-allocating under Docker's default.
docker run -d --name "$node" --network "$network" --ulimit nofile=1024:4096 \
    -v "$work:/work" ros:foxy-ros-base \
    bash -c 'source /opt/ros/foxy/setup.bash; exec python3 -u /work/robot.py' >/dev/null
sleep 3

docker run --rm --platform linux/amd64 --network "$network" \
    --cap-add NET_RAW --cap-add NET_ADMIN -v "$work:/work" python:3.12-slim bash -c '
        pip install -q --root-user-action=ignore cyclonedds==11.0.1 2>/dev/null
        apt-get -qq update >/dev/null 2>&1
        apt-get -qq install -y tcpdump >/dev/null 2>&1
        tcpdump -i any -nn -X -s 1400 udp 2>/dev/null >/work/capture.txt &
        capture=$!
        sleep 1
        python -u /work/client.py
        kill $capture'

logs="$(docker logs "$node" 2>&1)"
status="$(docker inspect "$node" --format '{{.State.Status}} oom={{.State.OOMKilled}}')"
twists="$(grep -c '^TWIST' <<<"$logs" || true)"
commands="$(grep -c '^COMMAND stand' <<<"$logs" || true)"

echo "robot process: $status"
echo "twists received: $twists/60, commands received: $commands/1"
python3 "$work/announcements.py" "$work/capture.txt"

[[ "$status" == "running oom=false" && "$twists" == 60 && "$commands" == 1 ]]
echo "PASS: safe and delivering"
