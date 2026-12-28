"""Ultra-fast stdlib-only completed-episode counter (no torch import).

Reads only the head (8 KB) and tail (64 KB) of each .jsonl replay file to verify
run_start(danger) and run_end, falling back to full-line scan only when needed.
Can be imported by rl_loop.py or executed directly by launch_rl.ps1.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Mapping


def is_complete_matching_fast(path: pathlib.Path, danger: int) -> bool:
    """Return True iff path contains a run_end record and matching danger."""
    target_danger = int(danger)
    try:
        size = path.stat().st_size
        if size <= 0:
            return False
        with path.open("rb") as f:
            head = f.read(8192)
            if size > 65536:
                f.seek(size - 65536)
                tail = f.read(65536)
            elif size > 8192:
                f.seek(0)
                tail = f.read(size)
            else:
                tail = head
        has_run_end = False
        if b'"run_end"' in tail:
            for raw in reversed(tail.splitlines()):
                if b'"run_end"' not in raw:
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    continue
                if isinstance(rec, Mapping) and (
                    rec.get("event") == "run_end" or rec.get("type") == "run_end"
                ):
                    has_run_end = True
                    break
        if not has_run_end:
            return False

        # Parse danger from run_start in head; fall back to tail/full scan if missing.
        for raw in head.splitlines():
            if b'"run_start"' not in raw:
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            if isinstance(rec, Mapping) and (
                rec.get("event") == "run_start" or rec.get("type") == "run_start"
            ):
                if rec.get("danger") is not None:
                    return int(rec["danger"]) == target_danger
            break

        # Fallback: scan full file for danger (rare).
        if size > 8192:
            with path.open("rb") as f:
                for raw in f:
                    if b'"run_start"' in raw or b'"danger"' in raw:
                        try:
                            rec = json.loads(raw)
                        except Exception:
                            continue
                        if isinstance(rec, Mapping):
                            if rec.get("danger") is not None:
                                return int(rec["danger"]) == target_danger
                            bs = rec.get("build_state")
                            if isinstance(bs, Mapping) and bs.get("danger") is not None:
                                return int(bs["danger"]) == target_danger
        return False
    except OSError:
        return False


def count_completed_fast(
    replay_dir: pathlib.Path | str,
    danger: int,
    *,
    limit: int | None = None,
) -> int:
    d = pathlib.Path(replay_dir)
    if not d.exists():
        return 0
    count = 0
    for path in sorted(d.rglob("*.jsonl")):
        if is_complete_matching_fast(path, danger):
            count += 1
            if limit is not None and count >= int(limit):
                return count
    return count


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    out: list[str] = []
    for item in args:
        d_str, tgt_str = item.rsplit("|", 1)
        out.append(str(count_completed_fast(d_str, int(tgt_str))))
    print(",".join(out))


if __name__ == "__main__":
    main()
