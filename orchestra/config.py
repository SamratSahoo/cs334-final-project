"""Paths, known hardware facts, and settings remembered between runs."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
SOUNDS_DIR = ROOT / "sounds"
STATE_DIR = ROOT / ".orchestra"
SETTINGS_PATH = STATE_DIR / "settings.json"
FRONTEND_DIST = ROOT / "frontend" / "dist"
DAEMON_LOG = STATE_DIR / "reachy-daemon.log"
LOG_DIR = STATE_DIR / "logs"  # Flight recordings, one per session.
LEADERBOARD_DIR = STATE_DIR / "leaderboard"  # Spells rounds: points and Leviosa photos.

DEFAULT_PORT = 8840

# Motive PCs, from the SRC OptiTrack onboarding notes. OceanWalk publishes no
# streaming address, so it needs one entered by hand. "up" is which axis that
# room's Motive streams up, where it is known (seen 2026-11-07): those rooms
# are read that way, with no guessing from the markers in view (a guess from a
# room with little on the floor once read the Dance Studio as Z up).
MOTIVE_ROOMS = [
    {"id": "dance", "name": "Dance Studio", "ip": "172.24.68.67", "license": "Unlimited", "up": "y"},
    {"id": "field", "name": "Field & Construction", "ip": "172.24.68.77", "license": "Unlimited"},
    {"id": "domestic", "name": "Domestic Suite", "ip": "172.24.69.66", "license": "Tracker"},
    {"id": "kitchen", "name": "Kitchen", "ip": "172.24.69.102", "license": "Tracker", "up": "z"},
    {"id": "logistics", "name": "Logistics & Manufacturing", "ip": "172.24.69.108", "license": "Tracker"},
    {"id": "custom", "name": "Other", "ip": "", "license": ""},
]

# Robot 2 is not in the onboarding notes, but a bridge appeared as /gita_2 on 2026-11-28.
GITA_ROBOTS = [{"id": 1, "name": "Packard"}, {"id": 2, "name": "Gita 2"}, {"id": 3, "name": "Rosie"}]


@dataclass
class Settings:
    mocap_source: str = "sim"
    motive_room: str = "dance"
    motive_ip: str = "172.24.68.67"
    # Address of the Motive PC running scripts/mocap_relay.py, for when the
    # laptop is on a different network than mocap (the stream can't cross, but a
    # laptop-opened TCP connection to the relay can).
    relay_host: str = ""
    # Unicast by default: the laptop runs on EE-IoT to reach Gita, and multicast
    # does not route from there to the mocap subnet. Switch to multicast on the
    # Setup page if the laptop is on the same subnet as Motive (e.g. SRC).
    multicast: bool = False
    up_axis: str = "y"
    wand_length: float | None = None

    # Where the conductor stands and faces, set by Calibrate.
    origin: list[float] = field(default_factory=lambda: [0.0, 1.3, 0.5])
    forward: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])

    # Head position in the room, for aiming Reachy's gaze at the wand. The
    # conductor faces +z, so their left, where Reachy's section sits, is +x.
    reachy_position: list[float] = field(default_factory=lambda: [0.8, 0.9, 2.0])

    gita_robot: int = 1
    gita_domain: int = 0
    gita_interface: str = ""
    gita_peers: str = ""
    # Confirmed against the course's live Gita on 2026-11-01. {id} is the robot.
    gita_velocity_topic: str = "/gita_{id}/twist_cmd"
    gita_verified: bool = True
    gita_max_speed: float = 0.5
    gita_wand_style: str = "dance"
    gita_spin_rotations: int = 5  # Spins when a flourish gesture fires.

    # CoDrone EDU fleet. The count is for the simulator; real drones are counted
    # from the controllers plugged in.
    drone_count: int = 3
    drone_power: float = 0.3  # Share of full stick; hard ceiling in robots/drones.py.
    drone_wand_style: str = "formation"  # Perform: mocap-guided where it can be.
    drone_auto_fly: bool = True  # In wand mode, conducting launches the drones.
    drone_choreography: str = "height"  # "height": hold spots, height from the wand; "dances".
    # The band the wand's up-and-down range maps onto, metres.
    drone_height_min: float = 0.5
    drone_height_max: float = 1.3
    # Each drone's rigid body in Motive (Streaming ID), set by hand; None: found as it rises.
    drone_bodies: list = field(default_factory=lambda: [None, None, None])

    meter: int = 4
    # A major pentatonic melody over full major triads: in F, F - Dm - Bb - C,
    # the warm, soothing turn of the Musique Machinique score.
    scale: str = "major pentatonic"
    root: str = "F"
    sensitivity: float = 1.0
    master: float = 0.9


def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    settings = Settings()
    if not path.exists():
        return settings
    try:
        stored = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        log.warning("Ignoring unreadable settings file %s: %s", path, exc)
        return settings
    known = {f.name for f in fields(Settings)}
    for key, value in stored.items():
        if key in known:
            setattr(settings, key, value)
    return settings


def save_settings(settings: Settings, path: Path = SETTINGS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(asdict(settings), indent=2) + "\n")
    temporary.replace(path)
