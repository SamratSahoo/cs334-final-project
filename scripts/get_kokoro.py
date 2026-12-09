#!/usr/bin/env python3
"""Fetch the Kokoro text-to-speech model that Reachy's tutorial is spoken with.

    .venv/bin/python scripts/get_kokoro.py

Downloads kokoro-v1.0.onnx (325 MB) and voices-v1.0.bin (28 MB) from the
kokoro-onnx project's releases into .orchestra/models/kokoro, and checks them.
Without them the tutorial is spoken with macOS's `say` instead.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from orchestra.robots.speech import KOKORO_DIR, KOKORO_MODEL, KOKORO_VOICES  # noqa: E402

RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
SHA256 = {
    KOKORO_MODEL: "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    KOKORO_VOICES: "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    KOKORO_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in SHA256.items():
        path = KOKORO_DIR / name
        if path.exists() and sha256(path) == expected:
            print(f"{name}: already here")
            continue
        partial = path.with_suffix(path.suffix + ".part")
        print(f"{name}: downloading...")
        urllib.request.urlretrieve(f"{RELEASE}/{name}", partial)
        if sha256(partial) != expected:
            partial.unlink()
            sys.exit(f"{name}: the download does not match its checksum; try again")
        partial.replace(path)
        print(f"{name}: done")
    print(f"Kokoro is ready in {KOKORO_DIR}")


if __name__ == "__main__":
    main()
