"""What networks this laptop is on, and tools to scan and join Wi-Fi.

Most things that go wrong in the room are network problems, and they all look
like "nothing happens". This turns them into specific, checkable statements, and
lets the dashboard switch Wi-Fi without diving into System Settings.

One Wi-Fi radio joins one network at a time. Being on SRC and EE-IoT at once
needs a second interface (a USB Wi-Fi dongle or a USB-Ethernet adapter).
"""

from __future__ import annotations

import ipaddress
import re
import socket
import subprocess

MOCAP_NETWORK = ipaddress.ip_network("172.24.0.0/16")
WIFI_PORT = "Wi-Fi"


def _run(*command: str, timeout: float = 4.0) -> str:
    try:
        return subprocess.run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def hardware_ports() -> list[dict]:
    """Every network port: its device, display name, and kind."""
    ports: list[dict] = []
    name: str | None = None
    for line in _run("networksetup", "-listallhardwareports").splitlines():
        header = re.match(r"Hardware Port: (.+)", line)
        if header:
            name = header.group(1).strip()
        device = re.match(r"Device: (\S+)", line)
        if device and name:
            ports.append(
                {
                    "device": device.group(1),
                    "port": name,
                    "kind": "wifi" if name == WIFI_PORT else "ethernet",
                }
            )
            name = None
    return ports


def wifi_device() -> str | None:
    for port in hardware_ports():
        if port["kind"] == "wifi":
            return port["device"]
    return None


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


def interface_detail() -> list[dict]:
    """Each port with its current address and, for Wi-Fi, its SSID."""
    detail = []
    for port in hardware_ports():
        device = port["device"]
        ip = _run("ipconfig", "getifaddr", device).strip() or None
        ssid = current_ssid(device) if port["kind"] == "wifi" else None
        detail.append({**port, "ip": ip, "ssid": ssid})
    return detail


def scan_wifi(device: str) -> list[str]:
    """Visible Wi-Fi names. Hidden networks (such as EE-IoT) never appear here."""
    text = _run("system_profiler", "SPAirPortDataType", timeout=15)
    names: set[str] = set()
    current = re.search(r"Current Network Information:\s*\n\s+(.+):\s*$", text, re.M)
    if current:
        names.add(current.group(1).strip())
    _, _, others = text.partition("Other Local Wi-Fi Networks:")
    for line in others.splitlines():
        # Network names sit at a 12-space indent; their attributes are deeper.
        name = re.match(r" {12}(\S.*?):\s*$", line)
        if name and not re.match(
            r" {12}(PHY Mode|Channel|Network Type|Security|Signal)", line
        ):
            names.add(name.group(1).strip())
    return sorted(names, key=str.lower)


def join_wifi(device: str, ssid: str, password: str = "") -> dict:
    """Join a Wi-Fi network. Empty output from networksetup means success."""
    if not ssid:
        return {"ok": False, "message": "No network name given"}
    args = ["networksetup", "-setairportnetwork", device, ssid]
    if password:
        args.append(password)
    # networksetup can take tens of seconds; the caller runs this off the loop.
    output = _run(*args, timeout=35).strip()
    ssid_now = current_ssid(device)
    if ssid_now == ssid:
        return {"ok": True, "message": f"Joined {ssid}", "ssid": ssid_now}
    if output:
        return {"ok": False, "message": output, "ssid": ssid_now}
    # No error text but not joined: usually a wrong password or out of range.
    return {"ok": False, "message": f"Could not join {ssid}", "ssid": ssid_now}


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
    interfaces = interface_detail()
    on_mocap = any(
        entry["ip"] and ipaddress.ip_address(entry["ip"]) in MOCAP_NETWORK
        for entry in interfaces
    )
    return {
        "device": device,
        "ssid": ssid,
        "activeMac": active,
        "hardwareMac": hardware,
        "privateMac": bool(active and is_private_mac(active)),
        "interfaces": interfaces,
        "onMocapNetwork": on_mocap,
        "onGitaNetwork": any(entry["ssid"] == "EE-IoT" for entry in interfaces),
        "motiveRoutable": can_route_to(motive_ip) if motive_ip else False,
    }
