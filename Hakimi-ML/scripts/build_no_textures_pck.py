"""Build a tiny 1x1 transparent ``no_textures.pck`` override pack for headless training.

Scans ``Brotato.pck`` (read-only) for every ``.stex`` (``GDST``) texture entry,
preserves its original ``size_override`` width/height so ``texture.get_size()``
and UI layouts stay intact, strips mipmaps, and replaces the pixel payload with
a 1x1 transparent RGBA PNG (4 bytes of VRAM per texture).
"""

from __future__ import annotations

import argparse
import hashlib
import struct
import zlib
from pathlib import Path

DEFAULT_SOURCE_PCK = Path(r"C:\XboxGames\Brotato\Brotato.pck")
DEFAULT_OUT_PCK = Path(__file__).resolve().parent.parent / "no_textures.pck"

FLAG_MIPMAPS = 1 << 0
FORMAT_BIT_PNG = 1 << 20


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    body = tag + payload
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + body + struct.pack(">I", crc)


def _make_1x1_transparent_png() -> bytes:
    """Return a valid 1x1 RGBA transparent PNG image."""
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    # 1 scanline: filter byte 0x00 + 4 zero bytes (RGBA = 0,0,0,0)
    idat = zlib.compress(b"\x00\x00\x00\x00\x00", level=9)
    return sig + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def _make_gdst_stub(orig_w: int, orig_h: int, orig_flags: int, png_bytes: bytes) -> bytes:
    """Build a valid Godot 3.x ``GDST`` stub preserving logical dimensions."""
    new_flags = int(orig_flags) & ~FLAG_MIPMAPS
    header = struct.pack(
        "<4sHHHHII",
        b"GDST",
        1,
        max(0, min(65535, int(orig_w))),
        1,
        max(0, min(65535, int(orig_h))),
        new_flags,
        FORMAT_BIT_PNG,
    )
    payload_hdr = struct.pack("<II", 1, 4 + len(png_bytes))
    return header + payload_hdr + b"PNG " + png_bytes


def build_no_textures_pck(
    source_pck: Path = DEFAULT_SOURCE_PCK,
    out_pck: Path = DEFAULT_OUT_PCK,
) -> dict[str, int]:
    """Generate ``out_pck`` from ``source_pck`` and return summary counts."""
    png_bytes = _make_1x1_transparent_png()
    entries_meta: list[tuple[str, bytes]] = []
    blob_cache: dict[tuple[int, int, int], bytes] = {}
    scanned_stex = 0
    non_gdst = 0

    with Path(source_pck).open("rb") as f:
        magic = f.read(4)
        if magic != b"GDPC":
            raise ValueError(f"Unsupported PCK magic {magic!r} in {source_pck}")
        pck_ver, maj, minor, patch = struct.unpack("<4I", f.read(16))
        reserved = f.read(64)
        count = struct.unpack("<I", f.read(4))[0]

        stex_locations: list[tuple[str, int, int]] = []
        for _ in range(count):
            plen = struct.unpack("<I", f.read(4))[0]
            raw_path = f.read(plen)
            path = raw_path.rstrip(b"\x00").decode("utf-8", "replace")
            ofs, sz = struct.unpack("<QQ", f.read(16))
            _md5 = f.read(16)
            if path.lower().endswith(".stex"):
                stex_locations.append((path, ofs, sz))

        for path, ofs, sz in stex_locations:
            scanned_stex += 1
            f.seek(ofs)
            hdr = f.read(min(sz, 20))
            if len(hdr) < 20 or hdr[:4] != b"GDST":
                non_gdst += 1
                continue
            w, sw, h, sh, flags, _dfmt = struct.unpack("<HHHHII", hdr[4:20])
            orig_w = sw if sw > 0 else w
            orig_h = sh if sh > 0 else h
            new_flags = int(flags) & ~FLAG_MIPMAPS
            key = (orig_w, orig_h, new_flags)
            blob = blob_cache.get(key)
            if blob is None:
                blob = _make_gdst_stub(orig_w, orig_h, new_flags, png_bytes)
                blob_cache[key] = blob
            entries_meta.append((path, blob))

    # Build aligned GDPC v1 output with deduplicated payloads.
    out_path = Path(out_pck)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    encoded_paths: list[bytes] = []
    dir_table_size = 4  # uint32 file count
    for path, _ in entries_meta:
        raw = path.encode("utf-8") + b"\x00"
        pad = (-len(raw)) % 4
        padded = raw + (b"\x00" * pad)
        encoded_paths.append(padded)
        dir_table_size += 4 + len(padded) + 8 + 8 + 16

    header_size = 4 + 16 + 64
    data_start = header_size + dir_table_size
    data_pad = (-data_start) % 16
    cursor = data_start + data_pad

    unique_blobs: list[bytes] = []
    blob_offsets: dict[bytes, tuple[int, int, bytes]] = {}
    for _, blob in entries_meta:
        if blob not in blob_offsets:
            align = (-cursor) % 16
            cursor += align
            md5_digest = hashlib.md5(blob).digest()
            blob_offsets[blob] = (cursor, len(blob), md5_digest)
            unique_blobs.append(blob)
            cursor += len(blob)

    with out_path.open("wb") as out:
        out.write(b"GDPC")
        out.write(struct.pack("<4I", pck_ver, maj, minor, patch))
        out.write(reserved)
        out.write(struct.pack("<I", len(entries_meta)))

        for padded_path, (_, blob) in zip(encoded_paths, entries_meta):
            ofs, sz, md5_digest = blob_offsets[blob]
            out.write(struct.pack("<I", len(padded_path)))
            out.write(padded_path)
            out.write(struct.pack("<QQ", ofs, sz))
            out.write(md5_digest)

        cur_pos = out.tell()
        if cur_pos < data_start + data_pad:
            out.write(b"\x00" * ((data_start + data_pad) - cur_pos))

        for blob in unique_blobs:
            ofs, _, _ = blob_offsets[blob]
            cur_pos = out.tell()
            if cur_pos < ofs:
                out.write(b"\x00" * (ofs - cur_pos))
            out.write(blob)

    return {
        "scanned_stex": scanned_stex,
        "packed_stex": len(entries_meta),
        "non_gdst": non_gdst,
        "unique_blobs": len(unique_blobs),
        "out_bytes": out_path.stat().st_size,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build 1x1 stub-texture override PCK")
    parser.add_argument("--source-pck", type=Path, default=DEFAULT_SOURCE_PCK)
    parser.add_argument("--out-pck", type=Path, default=DEFAULT_OUT_PCK)
    args = parser.parse_args(argv)
    stats = build_no_textures_pck(args.source_pck, args.out_pck)
    print(
        f"[build_no_textures_pck] packed {stats['packed_stex']}/{stats['scanned_stex']} .stex "
        f"(unique_blobs={stats['unique_blobs']}, non_gdst={stats['non_gdst']}, "
        f"size={stats['out_bytes'] / 1024.0:.1f} KB) -> {args.out_pck}"
    )


if __name__ == "__main__":
    main()
