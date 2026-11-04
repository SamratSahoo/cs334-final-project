#!/usr/bin/env python3
"""Cut the useful stretch out of a long recording, as a session of its own.

    uv run python scripts/crop_log.py <file> <from> <to> [--name performance]

<from> and <to> are seconds (or m:ss) from the start of the recording. The new
file sits next to the original, named for when the cut begins, so it shows in
the dashboard's Replay list. The original is left as it is. The calibration in
force at the cut (the last config before it) is carried over, so a replay reads
the wand as it was read then.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / ".orchestra" / "logs"


def seconds(text: str) -> float:
    parts = [float(p) for p in text.split(":")]
    total = 0.0
    for p in parts:
        total = total * 60 + p
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("file", type=Path)
    parser.add_argument("start", type=seconds)
    parser.add_argument("end", type=seconds)
    parser.add_argument("--name", default="crop")
    args = parser.parse_args()
    source = args.file if args.file.exists() else LOGS / args.file

    stamp = datetime.strptime("-".join(source.name.split("-")[1:3])[:15], "%Y%m%d-%H%M%S")
    cut = (stamp + timedelta(seconds=args.start)).strftime("%Y%m%d-%H%M%S")
    out = source.with_name(f"session-{cut}-{args.name}.jsonl.gz")

    t0 = None
    config = None
    kept = frames = 0
    with gzip.open(out, "wt", encoding="utf-8", compresslevel=5) as dest:
        try:
            with gzip.open(source, "rt", encoding="utf-8") as lines:
                for line in lines:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        break
                    t0 = e["t"] if t0 is None else t0
                    at = e["t"] - t0
                    if at < args.start:
                        if e["k"] == "config":
                            config = line
                        continue
                    if at > args.end:
                        break
                    if config is not None:
                        # Stamped at the cut, so the new session starts there.
                        carried = json.loads(config)
                        carried["t"] = e["t"]
                        dest.write(json.dumps(carried, separators=(",", ":")) + "\n")
                        config = None
                    dest.write(line)
                    kept += 1
                    frames += e["k"] == "frame"
        except EOFError:
            pass  # A recording still being written ends mid-block.
    if not frames:
        out.unlink()
        raise SystemExit("No mocap frames in that stretch.")
    mtime = (stamp + timedelta(seconds=args.end)).timestamp()
    os.utime(out, (time.time(), mtime))
    print(f"{out.name}: {args.end - args.start:.0f} s, {frames} frames, {kept} events, "
          f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
