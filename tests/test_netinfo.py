"""Parsing tests for netinfo. The command output is captured from a real Mac."""

import orchestra.netinfo as netinfo

HARDWARE_PORTS = """Hardware Port: Ethernet Adapter (en3)
Device: en3
Ethernet Address: 92:f1:09:ea:d1:9e

Hardware Port: Wi-Fi
Device: en0
Ethernet Address: a4:cf:99:61:f3:bc

Hardware Port: Thunderbolt 1
Device: en1
Ethernet Address: 36:1f:f7:a8:b9:c0
"""

AIRPORT_SCAN = """      Current Network Information:
        EE-IoT:
          PHY Mode: 802.11ax
          Channel: 124
      Other Local Wi-Fi Networks:
            eduroam:
              PHY Mode: 802.11ax
              Channel: 36
              Security: WPA2 Enterprise
            SRC:
              PHY Mode: 802.11ac
              Channel: 40
            Stanford Visitor:
              PHY Mode: 802.11ac
              Channel: 6
"""


def fake_run(mapping):
    def run(*command, timeout=4.0):
        for key, value in mapping.items():
            if key in command:
                return value
        return ""

    return run


def test_hardware_ports_lists_device_and_kind(monkeypatch):
    monkeypatch.setattr(netinfo, "_run", fake_run({"-listallhardwareports": HARDWARE_PORTS}))
    ports = netinfo.hardware_ports()
    assert [p["device"] for p in ports] == ["en3", "en0", "en1"]
    assert netinfo.wifi_device() == "en0"
    assert next(p for p in ports if p["device"] == "en0")["kind"] == "wifi"
    assert next(p for p in ports if p["device"] == "en3")["kind"] == "ethernet"


def test_scan_lists_current_and_other_networks(monkeypatch):
    monkeypatch.setattr(netinfo, "_run", fake_run({"SPAirPortDataType": AIRPORT_SCAN}))
    networks = netinfo.scan_wifi("en0")
    assert networks == ["eduroam", "EE-IoT", "SRC", "Stanford Visitor"]
    # Attribute lines (Security, Channel) must never be mistaken for a network.
    assert "Security" not in networks and "Channel" not in networks


def test_join_reports_success_only_when_the_ssid_took(monkeypatch):
    monkeypatch.setattr(netinfo, "_run", lambda *a, **k: "")
    monkeypatch.setattr(netinfo, "current_ssid", lambda device: "EE-IoT")
    result = netinfo.join_wifi("en0", "EE-IoT", "secret")
    assert result["ok"] is True
    assert result["ssid"] == "EE-IoT"


def test_join_reports_failure_and_surfaces_the_error(monkeypatch):
    monkeypatch.setattr(
        netinfo, "_run", lambda *a, **k: "Could not find network NoSuchNet."
    )
    monkeypatch.setattr(netinfo, "current_ssid", lambda device: "EE-IoT")
    result = netinfo.join_wifi("en0", "NoSuchNet", "x")
    assert result["ok"] is False
    assert "Could not find" in result["message"]


def test_join_without_a_name_is_refused():
    assert netinfo.join_wifi("en0", "", "")["ok"] is False


def test_private_mac_is_detected():
    assert netinfo.is_private_mac("46:36:a0:14:a5:7b") is True  # locally administered
    assert netinfo.is_private_mac("a4:cf:99:61:f3:bc") is False  # hardware address
