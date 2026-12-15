"""Package and deploy Hakimi-AutoCombat (RL build) ONLY to XboxGames Brotato mod paths."""

from __future__ import annotations

import hashlib
import os
import shutil
import zipfile
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "Hakimi-AutoCombat"
TARGETS = [
    Path(r"C:\XboxGames\Brotato\steam_settings\mods\2944608034\Hakimi-AutoCombat.zip"),
    Path(r"C:\workshop\content\1942280\2944608034\Hakimi-AutoCombat.zip"),
]
PREFIX = "mods-unpacked/Hakimi-AutoCombat"


def main() -> None:
    if not SRC_DIR.is_dir():
        raise SystemExit(f"Mod source directory not found: {SRC_DIR}")

    first = TARGETS[0]
    first.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with zipfile.ZipFile(first, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(SRC_DIR):
            dirs[:] = sorted(d for d in dirs if d not in {".git", "__pycache__", ".vscode"})
            for fname in sorted(files):
                if fname.endswith((".pyc", ".tmp", ".bak")) or fname.startswith("_"):
                    continue
                full = Path(root) / fname
                rel = full.relative_to(SRC_DIR).as_posix()
                zf.write(full, f"{PREFIX}/{rel}")
                count += 1

    for target in TARGETS[1:]:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(first, target)

    for target in TARGETS:
        digest = hashlib.sha256(target.read_bytes()).hexdigest()[:16]
        print(f"DEPLOYED ({count} files, {target.stat().st_size} bytes, sha256={digest}): {target}")


if __name__ == "__main__":
    main()
