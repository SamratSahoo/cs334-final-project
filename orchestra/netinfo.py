"""What network is this laptop on, and can it reach what it needs?

Most things that go wrong in the room are network problems, and they all look
like "nothing happens". This turns them into specific, checkable statements.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import subprocess

MOCAP_NETWORK = ipaddress.ip_network("172.24.0.0/16")


def _run(*command: str, timeout: float = 4.0) -> str:
    try:
        return subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def wifi_device() -> str | None:
    listing = _run("networksetup", "-listallhardwareports")
    match = re.search(r"Hardware Port: Wi-Fi\nDevice: (\S+)", listing)
    return match.group(1) if match else None


def current_ssid(device: str) -> str | None:
    match = re.search(r"^\s*SSID : (.+)$", _run("ipconfig", "getsummary", device), re.M)
    return match.group(1).strip() if match else None


def mac_addresses(device: str) -> tuple[str | None, str | None]:
    """(address in use now, address burned into the hardware)."""
    active = re.search(r"ether (\S+)", _run("ifconfig", device))
    hardware = re.search(r"Ethernet Address: (\S+)", _run("networksetup", "-getmacaddress", device))
    return (
        active.group(1).lower() if active else None,
        hardware.group(1).lower() if hardware else None,
    )


def is_private_mac(address: str) -> bool:
    """macOS's rotating addresses set the locally-administered bit."""
    return bool(int(address.split(":")[0], 16) & 0x02)


def interfaces() -> list[dict]:
    found = []
    current = None
    for line in _run("ifconfig").splitlines():
        header = re.match(r"^(\S+?): flags", line)
        if header:
            current = header.group(1)
            continue
        address = re.match(r"\s+inet (\d+\.\d+\.\d+\.\d+)", line)
        if address and current and not address.group(1).startswith("127."):
            found.append({"name": current, "ip": address.group(1)})
    return found


def can_route_to(host: str, port: int = 1510) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((host, port))
        return True
    except OSError:
        return False


def snapshot(motive_ip: str = "") -> dict:
    device = wifi_device()
    ssid = current_ssid(device) if device else None
    active, hardware = mac_addresses(device) if device else (None, None)
    addresses = interfaces()
    on_mocap = any(
        ipaddress.ip_address(entry["ip"]) in MOCAP_NETWORK for entry in addresses
    )
    return {
        "device": device,
        "ssid": ssid,
        "activeMac": active,
        "hardwareMac": hardware,
        "privateMac": bool(active and is_private_mac(active)),
        "interfaces": addresses,
        "onMocapNetwork": on_mocap,
        "onGitaNetwork": ssid == "EE-IoT",
        "motiveRoutable": can_route_to(motive_ip) if motive_ip else False,
    }
