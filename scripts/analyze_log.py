#!/usr/bin/env python3
"""Read a flight recording and say what happened.

    uv run python scripts/analyze_log.py                 # the newest session
    uv run python scripts/analyze_log.py <file> [--csv out.csv]

It prints the session's shape (how long, how much mocap, wand tracking, the
music), then for each drone what it was asked for and what it did: its flight
states, the height it was sent to against the height it reached, how well one
followed the other, and the throttle actually sent. A Spells round adds its
strokes (what each read as), outcomes and round events, and how closely the
drone followed each spell's motion. Then every message, notice and command in
time order. --csv writes the per-tick numbers for plotting.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / ".orchestra" / "logs"


def events(path: Path):
    """Each event in a recording, up to its last complete line. A session still
    being recorded, or cut off by a crash, has no proper ending; read what is there."""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as lines:
            for line in lines:
                try:
                    yield json.loads(line)
                except ValueError:
                    return
    except (EOFError, OSError):
        return


def runs(values: list[str]) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for v in values:
        if out and out[-1][0] == v:
            out[-1] = (v, out[-1][1] + 1)
        else:
            out.append((v, 1))
    return out


CASTERS = ("Caster I", "Caster II")


def spells_report(spells: list[dict], states: list[dict], timeline: list) -> None:
    """The Spells page's part: its events, and the drone's spell motions."""
    print("\nspells:")
    kinds = Counter(e["e"].get("what") for e in spells)
    print("  page events:", dict(kinds) if kinds else "none (an older recording, or not from a round)")
    for e in spells:
        x, when = e["e"], e["t"]
        what = x.get("what")
        if what == "round":
            extra = {k: v for k, v in x.items() if k not in ("what", "page", "event", "settings", "game", "round")}
            timeline.append((when, f"round: {x.get('event')} {extra if extra else ''}".rstrip()))
            if x.get("event") == "start" and x.get("settings"):
                st = x["settings"]
                print(f"  round started: {st.get('players')} player(s), wands from {st.get('source')}, "
                      f"drone {'on' if st.get('drone') else 'off'}, mocap wands {st.get('mocap', {}).get('wands')}")
        elif what == "stroke":
            r = x.get("result") or {}
            pts = np.array(x.get("points") or [[np.nan] * 3])
            size = np.nanmax(pts, axis=0) - np.nanmin(pts, axis=0) if len(pts) > 1 else np.zeros(3)
            seconds = (x.get("endedAt", 0) - x.get("startedAt", 0)) / 1000
            read = r.get("id") or f"nothing ({r.get('detail', 'too small')})"
            timeline.append((when, f"stroke: {CASTERS[x.get('caster', 0)]} wand {x.get('wand')} -> {read} "
                                   f"[{x.get('reason')}, {seconds:.1f}s, {len(pts)} pts, "
                                   f"size {size[0]:.2f}x{size[1]:.2f}x{size[2]:.2f} m, score {r.get('score', 0):.2f}]"))
        elif what == "outcome":
            o = x.get("outcome", {})
            g = x.get("game", {})
            timeline.append((when, f"outcome: {o.get('kind')} {o.get('title')!r} ({o.get('detail')}); "
                                   f"mana {g.get('mana')}, hoop {g.get('level')}, {g.get('phase')}"))
    # Each spell motion the drone flew: how far it was from where the motion wanted it.
    flown: dict[str, list[float]] = {}
    seen = []
    for s in states:
        d = s["s"]["drones"]
        sp = d.get("spells") or {}
        if not sp.get("drone"):
            continue
        seen.append(bool(sp.get("seen")))
        motion = (sp.get("debug") or {}).get("motion")
        unit = next((u for u in d["drones"] if u["color"] == sp["drone"]), None)
        if motion and unit and unit.get("state") == "flight" and unit.get("x") is not None:
            gap = float(np.linalg.norm(np.array((unit["x"], unit["y"], unit["z"])) - np.array(motion["target"])))
            flown.setdefault(motion["key"], []).append(gap)
    if seen:
        print(f"  the spells' drone was seen by the mocap {np.mean(seen):.0%} of the time it was assigned")
    for key, gaps in flown.items():
        print(f"  {key}: {len(gaps) / 25:.1f} s flown, off its path median {np.median(gaps) * 100:.1f} cm, "
              f"90% within {np.percentile(gaps, 90) * 100:.1f} cm (flips included)")
    notes = runs([(s["s"]["drones"].get("spells") or {}).get("note", "") for s in states])
    at = 0
    for text, n in notes:
        if text:
            timeline.append((states[at]["t"], f"spells drone: {text}"))
        at += n


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("file", nargs="?", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    path = args.file or max(LOGS.glob("session-*.jsonl.gz"), default=None, key=lambda p: p.stat().st_mtime)
    if path is None:
        sys.exit(f"No recordings in {LOGS}")

    frames, states, timeline, spells = 0, [], [], []
    t0 = None
    for e in events(path):
        t0 = e["t"] if t0 is None else t0
        k = e["k"]
        if k == "frame":
            frames += 1
        elif k == "state":
            states.append(e)
        elif k == "cmd":
            c = {key: v for key, v in e["c"].items() if key != "type"}
            timeline.append((e["t"], f"command {e['c'].get('type')} {c if c else ''}".rstrip()))
        elif k == "note":
            timeline.append((e["t"], f"notice: {e['text']}"))
        elif k == "spells":
            spells.append(e)
    if not states:
        sys.exit(f"{path.name}: no states recorded")
    t = np.array([s["t"] for s in states]) - t0
    duration = t[-1]
    print(f"{path.name}: {duration:.0f} s, {frames} mocap frames ({frames / max(duration, 1e-9):.0f}/s), {len(states)} states")

    wand = [s["s"]["wand"] for s in states]
    tracked = np.array([w["tracked"] for w in wand])
    tip = np.array([w["tip"][1] if w["tracked"] else np.nan for w in wand])
    music = [s["s"]["music"] for s in states]
    playing = np.array([m["playing"] for m in music])
    print(f"wand tracked {tracked.mean():.0%} of the time; tip height {np.nanmin(tip):.2f}-{np.nanmax(tip):.2f} m" if tracked.any()
          else "wand never tracked")
    print(f"music playing {playing.mean():.0%} of the time; tempo {np.median([m['bpm'] for m in music]):.0f} bpm median")

    drones = [s["s"]["drones"] for s in states]
    modes = Counter((d["mode"], d["style"], d.get("choreography")) for d in drones)
    print("drones (mode, style, choreography):", dict(modes))
    if "heightRange" in drones[-1]:
        ride = np.array([d.get("rideHeight", np.nan) for d in drones])
        level = np.array([d.get("wandLevel") if d.get("wandLevel") is not None else np.nan for d in drones])
        print(f"height band {drones[-1]['heightRange']}; flown-to height {np.nanmin(ride):.2f}-{np.nanmax(ride):.2f} m; "
              f"wand level {np.nanmin(level):.2f}-{np.nanmax(level):.2f}" if np.isfinite(level).any() else "")
    else:
        ride = np.full(len(states), np.nan)

    count = max(len(d["drones"]) for d in drones)
    rows = []
    for i in range(count):
        units = [d["drones"][i] if i < len(d["drones"]) else None for d in drones]
        name = next((u["color"] for u in units if u), f"drone{i}")
        flight = [u["state"] if u else "-" for u in units]
        height = np.array([u.get("y", np.nan) if u else np.nan for u in units], dtype=float)
        throttle = np.array([u.get("sent", [0, 0, 0, 0])[3] if u else 0 for u in units], dtype=float)
        sideways = np.array([max(abs(v) for v in u.get("sent", [0, 0, 0, 0])[:3]) if u else 0 for u in units], dtype=float)
        print(f"\n{name}:")
        print("  states:", " -> ".join(f"{s} ({n / 25:.1f}s)" for s, n in runs(flight)))
        up = np.array([f in ("takeoff", "flight") for f in flight])
        if up.any():
            h, r = height[up], ride[up]
            good = np.isfinite(h)
            print(f"  airborne {up.sum() / 25:.0f} s; height {np.nanmin(h):.2f}-{np.nanmax(h):.2f} m" if good.any() else "  airborne, height unknown (not tracked)")
            both = good & np.isfinite(r)
            if both.sum() > 25 and np.std(r[both]) > 0.01 and np.std(h[both]) > 0.001:
                corr = max(np.corrcoef(r[both][: len(r[both]) - lag], h[both][lag:])[0, 1] for lag in range(0, 50, 5))
                gap = np.mean(np.abs(r[both] - h[both]))
                print(f"  followed the flown-to height: correlation {corr:.2f}, mean gap {gap:.2f} m")
            print(f"  throttle sent {throttle[up].min():+.0f}..{throttle[up].max():+.0f} "
                  f"(mean |{np.mean(np.abs(throttle[up])):.0f}|); roll/pitch/yaw up to {sideways[up].max():.0f}")
            # How well it held its spot, by what the controller was doing.
            off: dict[str, list[float]] = {}
            for d, u in zip(drones, units):
                # (Flying a spell's motion is meant to be away from its spot: that is measured in Spells.)
                if ((d.get("spells") or {}).get("debug") or {}).get("motion"):
                    continue
                f = (u or {}).get("formation") or {}
                if u and u.get("state") == "flight" and f.get("target") and u.get("x") is not None:
                    gap = float(np.hypot(u["x"] - f["target"][0], u["z"] - f["target"][2]))
                    off.setdefault(f.get("phase") or "?", []).append(gap)
            for phase, gaps in off.items():
                print(f"  {phase}: {len(gaps) / 25:.0f} s, off its spot median {np.median(gaps) * 100:.1f} cm, "
                      f"90% within {np.percentile(gaps, 90) * 100:.1f} cm, at worst {max(gaps) * 100:.1f} cm")
            learnt = [u["control"] for u in units if u and u.get("control")]
            if learnt:
                last = learnt[-1]
                f = next((u["formation"] for u in reversed(units) if u and u.get("formation")), {}) or {}
                heading = f.get("heading")
                print(f"  controller learnt: heading {'?' if heading is None else f'{heading:.0f}'} deg "
                      f"(+/- {last['headingSd']:.0f}), {last['gain']:.2f} m/s per stick, roll stick "
                      f"{'normal' if last['rollSign'] > 0 else 'reversed'}, drift "
                      f"({last['drift'][0]:+.2f}, {last['drift'][1]:+.2f}) m/s2")
        else:
            print("  never airborne")
        rows.append((name, flight, height, throttle))

    if spells or any(d.get("mode") == "spells" for d in drones):
        spells_report(spells, states, timeline)

    print("\nwhat happened:")
    messages = runs([d["message"] for d in drones])
    at = 0
    for text, n in messages:
        if text:
            timeline.append((states[at]["t"], f"drones: {text}"))
        at += n
    for when, text in sorted(timeline, key=lambda item: item[0])[:600]:
        print(f"  {when - t0:7.1f}s  {text}")

    if args.csv:
        with args.csv.open("w", newline="") as out:
            w = csv.writer(out)
            w.writerow(["t", "tip", "playing", "ride"] + [f"{r[0]}_{k}" for r in rows for k in ("state", "y", "throttle")])
            for j in range(len(states)):
                w.writerow([round(t[j], 3), tip[j], int(playing[j]), ride[j]] +
                           [v for r in rows for v in (r[1][j], r[2][j], r[3][j])])
        print(f"\nper-tick numbers written to {args.csv}")


if __name__ == "__main__":
    main()
