"""sng.py — assemble a YARG / Clone Hero **SNG** package (Phase D, sibling of stfs.py).

SNG is the native single-file container for YARG and Clone Hero. Unlike the RB
PS3/CON builds (songs.dta + milo + mogg), an SNG simply packs a Clone-Hero-style
song folder: the song.ini key/values become the **Metadata** section, and the
chart + audio + artwork become the embedded **FileData** (XOR-masked, not encrypted).

Binary layout (spec: github.com/mdsitton/SngFileFormat — all numbers little-endian):
  Header:    "SNGPKG" (6) · version u32 · xorMask[16]
  Metadata:  u64 sectionLen · u64 count · [i32 keyLen·key · i32 valLen·val] …
  FileIndex: u64 sectionLen · u64 count · [u8 nameLen·name · u64 size · u64 dataIdx] …
  FileData:  u64 sectionLen · masked file bytes (concatenated)
Masking (per file, index i from 0): out[i] = in[i] XOR (xorMask[i & 15] XOR (i & 0xFF)).

Unlike the RB PS3/CON builds, the SNG is a pure verbatim repackage: it takes the
song folder as-is (the chart, audio, artwork) and the song.ini → Metadata. No pedal
variants, no MIDI validation, no milo — YARG/CH read what is already there.
"""
from __future__ import annotations
import os
import re
import struct
import tempfile
import threading
import shutil
import hashlib
import stat
import json
import zipfile
from dataclasses import dataclass

from . import ps3build as _ps3

_parse_song_ini = _ps3._parse_song_ini
_find_one = _ps3._find_one
_sanitize_shortname = _ps3._sanitize_shortname
_MIDO_SYSEX_CHECK_LOCK = threading.RLock()

# Windows-invalid filename characters + trailing space/dot
_INVALID_PATH_CHARS = re.compile("[<>:\"|?*]+")
_TRAILING_SPACE_DOT = re.compile(r"[. ]+$")


def _sanitize_path_component(name: str) -> str:
    """Sanitize a single path component (folder or filename) for Windows.

    - Removes/replaces characters that are invalid in Windows filenames
    - Strips trailing spaces and dots
    - Returns a safe string that can be used in a filesystem path
    """
    if not name:
        return "_"
    # Replace invalid chars with underscore
    safe = _INVALID_PATH_CHARS.sub("_", name)
    # Remove trailing spaces and dots
    safe = _TRAILING_SPACE_DOT.sub("", safe)
    # If nothing remains, use a placeholder
    return safe if safe else "_"


# Reserved Windows filenames (cannot be used as path components).
# Source: Microsoft documentation — these names are disallowed regardless of extension.
_RESERVED_NAMES: frozenset[str] = frozenset({
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
})


def _sanitize_path(path: str) -> str:
    r"""Sanitize an entire filesystem path by sanitizing each component.

    Handles:
      - Windows drive letters (e.g., 'Y:')
      - UNC paths (\\server\share) — preserves the leading \\
      - Reserved Windows names (CON, PRN, AUX, …) — replaced with underscore
    """
    if not path:
        return "."

    # Detect and preserve UNC prefix (\\server\share or \\?\UNC\server\share).
    # Must check BEFORE the drive-letter regex so `\\server` isn't mis-parsed.
    unc_prefix = ""
    rest = path
    if path.startswith("\\\\?\\UNC\\"):
        unc_prefix = "\\\\?\\UNC\\"
        rest = path[len(unc_prefix):]
    elif path.startswith("\\\\?\\"):
        unc_prefix = "\\\\?\\"
        rest = path[len(unc_prefix):]
    elif path.startswith("\\\\"):
        unc_prefix = "\\\\"
        rest = path[2:]

    # Handle Windows drive letter prefix (e.g., "Y:" or "Y:/" or "Y:\")
    drive_match = re.match(r"^([A-Za-z]:)[\\/]?", rest)
    if drive_match:
        drive = drive_match.group(1)  # e.g., "Y:"
        rest = rest[len(drive):]
    else:
        drive = ""

    # Determine primary separator to use in the output
    sep = "\\" if ("\\" in path and not path.startswith("/")) else "/"

    # Split remaining path into components, sanitize each, rejoin
    parts = rest.replace("\\", "/").split("/")
    sanitized = []
    for p in parts:
        if not p:
            continue
        safe = _sanitize_path_component(p)
        # Reserved name (e.g., a folder called "CON" or "PRN"):
        # Windows rejects these at the filesystem level regardless of extension.
        if safe.upper() in _RESERVED_NAMES:
            safe = "_"
        sanitized.append(safe)

    result = sep.join(sanitized) if sanitized else ""
    if drive:
        return drive + sep + result
    if unc_prefix:
        return unc_prefix + result
    return result


MAGIC = b"SNGPKG"
VERSION = 1

# Media copied verbatim into the package (CH/YARG conventions).
_AUDIO_EXT = (".ogg", ".opus", ".mp3", ".wav", ".flac")
_IMAGE_EXT = (".png", ".jpg", ".jpeg")
_VIDEO_EXT = (".mp4", ".avi", ".webm", ".ogv", ".mpeg", ".mpg", ".vp8")
_MEDIA_EXT = _AUDIO_EXT + _IMAGE_EXT + _VIDEO_EXT


def _noop_log(msg, tag=None):
    pass


def _decode_ini_bytes(raw: bytes) -> str:
    """Decode a song.ini's raw bytes, detecting UTF-16 (Windows editors like
    Notepad commonly save .ini files that way) via BOM before falling back to
    UTF-8 (BOM or not) and finally Latin-1 for un-BOM'd Western text. Reading
    a UTF-16 file as UTF-8 doesn't raise — every other byte is a NUL, the
    `[song]` header never matches, and the whole file silently yields zero
    metadata pairs."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        # "utf-16" (not "-le"/"-be") auto-detects endianness from the BOM
        # AND strips it; decoding with an explicit variant leaves the BOM
        # character (U+FEFF) glued to the first line.
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _read_ini_pairs(path: str) -> list:
    """(key, value) pairs from a song.ini's [song] section, byte-faithful to the
    reference SNG encoder's IniParser so YARG/Clone Hero round-trip the metadata
    intact: read only the `song` section (case-insensitive), skip `#`/`;` comment
    lines, split on the FIRST `=`, trim key and value, keep original case, and let
    the LAST duplicate key win — no lowercasing, no character stripping."""
    # Mirror the reference's OrdinalIgnoreCase dictionary: keys collide
    # case-insensitively (first-seen casing kept), and the last value wins.
    canon: dict[str, str] = {}         # lower(key) → original key casing
    values: dict[str, str] = {}        # original key → value
    order: list[str] = []              # first-seen order
    in_song = False
    try:
        with open(path, "rb") as f:
            text = _decode_ini_bytes(f.read())
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line[0] in "#;":
                continue
            if line.startswith("[") and line.endswith("]"):
                in_song = line[1:-1].strip().lower() == "song"
                continue
            if not in_song or "=" not in line:
                continue
            k, _, v = line.partition("=")
            k = k.strip()
            v = v.strip()
            if not k:
                continue
            lk = k.lower()
            if lk not in canon:
                canon[lk] = k
                order.append(k)
            values[canon[lk]] = v
    except Exception:
        pass
    return [(k, values[k]) for k in order]


def _xor_mask_bytes(blob: bytes, mask_arr) -> bytes:
    """Vectorized XOR mask: out[i] = in[i] XOR (xorMask[i & 15] XOR (i & 0xFF)).

    The combined mask value (xorMask[i & 15] ^ (i & 0xFF)) is periodic with
    period 256 (lcm of 16 and 256), so a 256-byte pattern computed once and
    tiled replaces the byte-by-byte Python loop with numpy array ops.
    """
    import numpy as np

    n = len(blob)
    if n == 0:
        return b""
    idx = np.arange(256, dtype=np.uint8)
    pattern = mask_arr[idx & 0x0F] ^ idx
    reps = (n + 255) // 256
    full_pattern = np.tile(pattern, reps)[:n]
    data = np.frombuffer(blob, dtype=np.uint8)
    return np.bitwise_xor(data, full_pattern).tobytes()


def pack_sng(metadata, files: dict, xor_mask: bytes | None = None) -> bytes:
    """Pack metadata pairs + a {filename: bytes} map into an SNG container.

    `metadata` is an ordered iterable of (key, value) string pairs.
    `files` maps a relative filename (max 255 bytes UTF-8) to its raw bytes.
    """
    if xor_mask is not None and len(xor_mask) != 16:
        raise ValueError("xor_mask must be 16 bytes")

    # ── Metadata section ──────────────────────────────────────────────────────
    meta_body = bytearray()
    count = 0
    for k, v in metadata:
        kb = str(k).encode("utf-8")
        vb = str(v).encode("utf-8")
        meta_body += struct.pack("<i", len(kb)) + kb
        meta_body += struct.pack("<i", len(vb)) + vb
        count += 1
    meta_section = struct.pack("<Q", len(meta_body) + 8) + struct.pack("<Q", count) + meta_body

    # ── FileIndex + Data ──────────────────────────────────────────────────────
    # contentsIndex is the ABSOLUTE offset of the file's data from the start of
    # the whole .sng (verified against the reference encoder), not relative to
    # the FileData body. The index body has a fixed size once filenames are
    # known, so we can pre-compute where FileData begins and offset from there.
    names = [n.encode("utf-8") for n in files]
    for nb in names:
        if len(nb) > 255:
            raise ValueError("filename too long (>255 bytes)")
    index_body_len = sum(1 + len(nb) + 16 for nb in names)  # u8 len + name + u64 size + u64 idx
    index_section_len = 8 + index_body_len                   # + u64 count
    data_start = (len(MAGIC) + 4 + 16              # header
                  + len(meta_section)               # metadata section (with its len field)
                  + (8 + index_section_len)         # file-index section (with its len field)
                  + 8)                              # FileData section length field

    # The XOR mask is NOT optional: readers (YARG SngFileStream / Clone Hero)
    # ALWAYS decode with out[i] = in[i] ^ (mask[i & 15] ^ (i & 0xFF)), whatever
    # the header mask says. A zero mask therefore still requires storing
    # in[i] ^ (i & 0xFF) — storing plain bytes under a zero mask reads back as
    # garbage (every byte flips except positions ≡ 0 mod 256). Regression
    # 30564db did exactly that and YARG scanned whole libraries as
    # "No notes found" / "Corruption"; verified against dev/sng_validate.py.
    import numpy as np
    header_mask = xor_mask if xor_mask is not None else b"\x00" * 16
    mask_arr = np.frombuffer(header_mask, dtype=np.uint8)
    index_body = bytearray()
    total_data_size = sum(len(blob) for blob in files.values())
    data_body = bytearray(total_data_size)
    offset = data_start
    write_pos = 0
    for nb, blob in zip(names, files.values()):
        index_body += struct.pack("<B", len(nb)) + nb
        index_body += struct.pack("<Q", len(blob))
        index_body += struct.pack("<Q", offset)
        masked = _xor_mask_bytes(blob, mask_arr)
        blob_len = len(masked)
        data_body[write_pos:write_pos + blob_len] = masked
        write_pos += blob_len
        offset += blob_len

    index_section = (struct.pack("<Q", index_section_len)
                     + struct.pack("<Q", len(files)) + index_body)
    data_section = struct.pack("<Q", len(data_body)) + data_body

    out = bytearray()
    out += MAGIC
    out += struct.pack("<I", VERSION)
    out += header_mask
    out += meta_section
    out += index_section
    out += data_section
    return bytes(out)


# Chart + non-media song files packed verbatim alongside the media.
_CHART_NAMES = ("notes.mid", "notes.chart")


def build_sng_song(src_folder: str, log_fn=None, out_base: str | None = None) -> str:
    """Pack `src_folder` into a YARG/Clone-Hero `<PKG>.sng`, verbatim.

    No pedal variants, no MIDI validation, no milo: the chart, audio, artwork and
    video are embedded exactly as they sit in the folder, and the song.ini becomes
    the SNG Metadata section. Returns the .sng path.
    """
    log = log_fn or _noop_log

    ini_path = _find_one(src_folder, lambda p: os.path.basename(p).lower() == "song.ini")

    # Name the .sng exactly like the source folder (matches the original).
    # Sanitize folder_name to remove invalid Windows filename characters.
    raw_folder_name = os.path.basename(os.path.abspath(src_folder)) or "song"
    folder_name = _sanitize_path_component(raw_folder_name)

    if out_base:
        # Sanitize each component of the output path
        out_base = _sanitize_path(out_base)
        base_dir = os.path.abspath(out_base)
    else:
        base_dir = os.path.dirname(os.path.abspath(src_folder))
    out_sng = os.path.join(base_dir, f"{folder_name}.sng")
    os.makedirs(base_dir, exist_ok=True)
    log(f"  → {os.path.basename(out_sng)}\n", "info")

    # 1) embed chart + media verbatim (top level; song.ini becomes metadata).
    files: dict[str, bytes] = {}
    try:
        entries = sorted(os.listdir(src_folder))
    except OSError:
        entries = []
    chart_count = other_count = 0
    for fn in entries:
        full = os.path.join(src_folder, fn)
        if not os.path.isfile(full):
            continue
        low = fn.lower()
        # song.ini becomes the Metadata section; everything else is embedded
        # verbatim — including .bak backups, so the user can rebuild the folder.
        if low == "song.ini":
            continue
        with open(full, "rb") as f:
            # known song files are registered lowercase (per the SNG spec)
            files[low] = f.read()
        if low in _CHART_NAMES:
            chart_count += 1
        else:
            other_count += 1
    if not chart_count:
        raise FileNotFoundError("no notes.mid / notes.chart found in source folder")
    log(f"    ◇ chart: {chart_count} file(s)  ·  other: {other_count} file(s)\n", "info")

    # 2) metadata from song.ini (ordered, original-case keys).
    if ini_path:
        metadata = _read_ini_pairs(ini_path)
        log(f"    ◇ meta: {len(metadata)} song.ini field(s)\n", "info")
    else:
        metadata = [("name", raw_folder_name)]
        log(f"    ! meta: no song.ini — minimal metadata\n", "warn")

    # 3) pack the SNG
    sng = pack_sng(metadata, files)
    with open(out_sng, "wb") as f:
        f.write(sng)
    log(f"  ✓ {os.path.basename(out_sng)} ({len(sng):,} bytes)\n", "ok")
    return out_sng


# ── SNG reader and safe in-place processing ──────────────────────────────────

@dataclass
class SngPackage:
    """Decoded SNG content. File names and metadata retain their package order."""
    metadata: list[tuple[str, str]]
    files: dict[str, bytes]
    version: int
    xor_mask: bytes


@dataclass
class _SngIndex:
    metadata: list[tuple[str, str]]
    entries: list[tuple[str, int, int]]  # name, size, absolute data offset
    version: int
    xor_mask: bytes


@dataclass(frozen=True)
class _PackedEntryRef:
    """Already-masked entry bytes reused from the original SNG file."""
    package_path: str
    offset: int
    size: int


def _read_exact(f, size: int) -> bytes:
    data = f.read(size)
    if len(data) != size:
        raise ValueError("truncated SNG package")
    return data


def _read_index(f) -> _SngIndex:
    f.seek(0, os.SEEK_END)
    file_size = f.tell()
    f.seek(0)
    if _read_exact(f, 6) != MAGIC:
        raise ValueError("not an SNGPKG file")
    version = struct.unpack("<I", _read_exact(f, 4))[0]
    if version != VERSION:
        raise ValueError(f"unsupported SNG version: {version}")
    mask = _read_exact(f, 16)
    meta_len = struct.unpack("<Q", _read_exact(f, 8))[0]
    if meta_len < 8 or 26 + 8 + meta_len > file_size:
        raise ValueError("invalid SNG metadata section length")
    meta_end = f.tell() + meta_len
    count = struct.unpack("<Q", _read_exact(f, 8))[0]
    if count > 1_000_000:
        raise ValueError("unreasonable SNG metadata item count")
    metadata = []
    for _ in range(count):
        kl = struct.unpack("<i", _read_exact(f, 4))[0]
        if kl < 0 or kl > 1_000_000:
            raise ValueError("invalid SNG metadata key length")
        key = _read_exact(f, kl).decode("utf-8")
        vl = struct.unpack("<i", _read_exact(f, 4))[0]
        if vl < 0 or vl > 16_000_000:
            raise ValueError("invalid SNG metadata value length")
        value = _read_exact(f, vl).decode("utf-8")
        metadata.append((key, value))
    if f.tell() != meta_end:
        raise ValueError("SNG metadata section length mismatch")
    idx_len = struct.unpack("<Q", _read_exact(f, 8))[0]
    if idx_len < 8 or f.tell() + idx_len + 8 > file_size:
        raise ValueError("invalid SNG file-index section length")
    idx_end = f.tell() + idx_len
    n = struct.unpack("<Q", _read_exact(f, 8))[0]
    if n > 1_000_000:
        raise ValueError("unreasonable SNG file count")
    entries = []
    seen_names: set[str] = set()
    for _ in range(n):
        nl = _read_exact(f, 1)[0]
        name = _read_exact(f, nl).decode("utf-8")
        size, offset = struct.unpack("<QQ", _read_exact(f, 16))
        parts = name.split("/")
        if (not name or name.startswith("/") or "\\" in name
                or any(p in ("", ".", "..") for p in parts)):
            raise ValueError(f"unsafe SNG entry name: {name!r}")
        if name.casefold() in seen_names:
            raise ValueError(f"duplicate SNG entry name: {name!r}")
        seen_names.add(name.casefold())
        if offset < 0 or size > file_size or offset + size > file_size:
            raise ValueError(f"SNG entry outside package bounds: {name}")
        entries.append((name, size, offset))
    if f.tell() != idx_end:
        raise ValueError("SNG file-index section length mismatch")
    data_len = struct.unpack("<Q", _read_exact(f, 8))[0]
    data_start = f.tell()
    if data_len != file_size - data_start:
        raise ValueError("SNG file-data section length mismatch")
    for name, size, offset in entries:
        if offset < data_start or offset + size > file_size:
            raise ValueError(f"SNG entry data range invalid: {name}")
    return _SngIndex(metadata, entries, version, mask)


def _xor_stream(source, target, mask: bytes, size: int, cancel=None) -> None:
    pos = 0
    while pos < size:
        if cancel is not None and cancel.is_set(): raise InterruptedError("SNG processing cancelled")
        raw = source.read(min(1024 * 1024, size - pos))
        if not raw:
            raise ValueError("truncated SNG file data")
        # Keep the SNG mask phase continuous across chunks, reset per file.
        import numpy as np
        ids = np.arange(pos, pos + len(raw), dtype=np.uint64)
        pat = np.frombuffer(mask, dtype=np.uint8)[ids & 15] ^ (ids & 255).astype(np.uint8)
        target.write(np.bitwise_xor(np.frombuffer(raw, dtype=np.uint8), pat).tobytes())
        pos += len(raw)


def _decode_entry(path: str, entry: tuple[str, int, int], mask: bytes, dest: str, cancel=None) -> None:
    _, size, offset = entry
    with open(path, "rb") as package, open(dest, "wb") as out:
        package.seek(offset)
        _xor_stream(package, out, mask, size, cancel)


def _missing_requested_diffs(source_path: str, is_chart: bool,
                              diffs: list[str]) -> bool:
    """Preflight: true iff some authored Expert part lacks a requested tier."""
    want = [d.lower() for d in diffs if d.lower() in ("easy", "medium", "hard")]
    if not want: return False
    if is_chart:
        from .chart import _parse
        _, sections = _parse(source_path)
        suffixes = ("Single", "DoubleGuitar", "DoubleBass", "DoubleRhythm", "Keyboard", "Drums")
        def has_notes(key, drums):
            valid = set(range(6)) | {32} if drums else set(range(5)) | {7}
            for _, kind, args in sections.get(key, []):
                if kind == "N" and args.split():
                    try:
                        if int(args.split()[0]) in valid: return True
                    except ValueError:
                        pass
            return False
        return any(has_notes("Expert" + s, s == "Drums")
                   and any(not has_notes(d.capitalize() + s, s == "Drums") for d in want)
                   for s in suffixes)
    import mido
    from .midi_utils import to_abs
    from .constants import TRACK_TYPES
    mid = mido.MidiFile(source_path)
    windows = {"expert": (95, 100), "easy": (59, 64),
               "medium": (71, 76), "hard": (83, 88)}
    for tr in mid.tracks:
        if TRACK_TYPES.get((tr.name or "").strip().upper()) not in ("guitar", "drums"):
            continue
        notes = [getattr(e.msg, "note", -1) for e in to_abs(tr)
                 if e.msg.type == "note_on" and e.msg.velocity > 0]
        if any(windows["expert"][0] <= n <= windows["expert"][1] for n in notes):
            if any(not any(lo <= n <= hi for n in notes) for d in want
                   for lo, hi in [windows[d]]):
                return True
    return False


def read_sng(path: str) -> SngPackage:
    """Read an SNG package, validating its bounds and decoding every embedded file."""
    files: dict[str, bytes] = {}
    with open(path, "rb") as f:
        index = _read_index(f)
        for name, size, offset in index.entries:
            f.seek(offset)
            # Entry sizes are bounded by the actual package; caller explicitly asked to load.
            masked = _read_exact(f, size)
            files[name] = _xor_mask_bytes(masked, __import__("numpy").frombuffer(index.xor_mask, dtype="uint8"))
    return SngPackage(index.metadata, files, index.version, index.xor_mask)


def _pack_sng_paths(metadata, files: dict[str, str | bytes | _PackedEntryRef], out_path: str,
                    xor_mask: bytes, cancel=None) -> None:
    """Stream the package data section from disk paths, avoiding media-sized RAM use."""
    if len(xor_mask) != 16:
        raise ValueError("xor_mask must be 16 bytes")
    items = list(files.items())
    encoded = [(name.encode("utf-8"), name, value) for name, value in items]
    if any(len(nb) > 255 for nb, _, _ in encoded):
        raise ValueError("filename too long (>255 bytes)")
    meta_body = bytearray()
    for key, value in metadata:
        kb, vb = str(key).encode("utf-8"), str(value).encode("utf-8")
        meta_body += struct.pack("<i", len(kb)) + kb + struct.pack("<i", len(vb)) + vb
    meta = struct.pack("<Q", len(meta_body) + 8) + struct.pack("<Q", len(metadata)) + meta_body
    sizes = []
    total = 0
    for _, _, src in encoded:
        size = src.size if isinstance(src, _PackedEntryRef) else (len(src) if isinstance(src, bytes) else os.path.getsize(src))
        sizes.append(size); total += size
    index_body_len = sum(1 + len(nb) + 16 for nb, _, _ in encoded)
    index_section_len = 8 + index_body_len
    offset = 26 + len(meta) + 8 + index_section_len + 8
    with open(out_path, "wb") as out:
        out.write(MAGIC + struct.pack("<I", VERSION) + xor_mask + meta)
        out.write(struct.pack("<Q", index_section_len) + struct.pack("<Q", len(encoded)))
        for (nb, _, _), size in zip(encoded, sizes):
            out.write(struct.pack("<B", len(nb)) + nb + struct.pack("<QQ", size, offset))
            offset += size
        out.write(struct.pack("<Q", total))
        mask_arr = __import__("numpy").frombuffer(xor_mask, dtype="uint8")
        for (_, _, src), size in zip(encoded, sizes):
            f = None
            try:
                if isinstance(src, _PackedEntryRef):
                    f = open(src.package_path, "rb")
                    f.seek(src.offset)
                elif isinstance(src, bytes):
                    import io
                    f = io.BytesIO(src)
                else:
                    f = open(src, "rb")
                pos = 0
                while pos < size:
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("SNG processing cancelled")
                    raw = f.read(min(1024 * 1024, size - pos))
                    if not raw:
                        raise ValueError("source file changed while packaging")
                    if isinstance(src, _PackedEntryRef):
                        out.write(raw)
                    else:
                        ids = __import__("numpy").arange(pos, pos + len(raw), dtype="uint64")
                        pat = mask_arr[ids & 15] ^ (ids & 255).astype("uint8")
                        out.write(__import__("numpy").bitwise_xor(__import__("numpy").frombuffer(raw, dtype="uint8"), pat).tobytes())
                    pos += len(raw)
            finally:
                if f is not None: f.close()


def _decoded_entry_digest(path: str, entry: tuple[str, int, int], mask: bytes, cancel=None) -> str:
    """Hash one decoded embedded file without loading or extracting it."""
    _, size, offset = entry
    digest = hashlib.sha256()
    mask_arr = __import__("numpy").frombuffer(mask, dtype="uint8")
    with open(path, "rb") as f:
        f.seek(offset)
        pos = 0
        while pos < size:
            if cancel is not None and cancel.is_set(): raise InterruptedError("SNG processing cancelled")
            raw = f.read(min(1024 * 1024, size - pos))
            if not raw: raise ValueError("truncated SNG entry")
            np = __import__("numpy")
            ids = np.arange(pos, pos + len(raw), dtype="uint64")
            pat = mask_arr[ids & 15] ^ (ids & 255).astype("uint8")
            digest.update(np.bitwise_xor(np.frombuffer(raw, dtype="uint8"), pat).tobytes())
            pos += len(raw)
    return digest.hexdigest()


def _encoded_entry_digest(path: str, offset: int, size: int, cancel=None) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(offset)
        pos = 0
        while pos < size:
            if cancel is not None and cancel.is_set(): raise InterruptedError("SNG processing cancelled")
            chunk = f.read(min(1024 * 1024, size - pos))
            if not chunk: raise ValueError("truncated SNG data")
            digest.update(chunk); pos += len(chunk)
    return digest.hexdigest()


def _chart_backup_path(path: str, backup_dir: str | None) -> str:
    """Stable, collision-safe sidecar name for one source package."""
    canonical = os.path.normcase(os.path.realpath(os.path.abspath(path)))
    suffix = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    root = os.path.abspath(os.path.expanduser(backup_dir)) if backup_dir else os.path.dirname(os.path.abspath(path))
    return os.path.join(root, f"{suffix}.chartbak")


def backup_chart_sng(path: str, backup_dir: str | None = None, cancel=None) -> str | None:
    """Save only the embedded notes.chart/notes.mid plus package identity metadata.

    The first backup is immutable: repeated processing keeps the original chart.
    """
    with open(path, "rb") as f:
        index = _read_index(f)
    entry = next((e for e in index.entries if e[0].lower() in ("notes.chart", "notes.mid")), None)
    if entry is None:
        return None
    destination = _chart_backup_path(path, backup_dir)
    if os.path.isfile(destination):
        _load_chart_backup(destination, path)
        return destination
    if cancel is not None and cancel.is_set(): raise InterruptedError("SNG backup cancelled")
    name, size, offset = entry
    # Decode the selected chart into a temporary file, then atomically publish a
    # compact archive containing no package media or unrelated assets.
    root = os.path.dirname(destination)
    os.makedirs(root, exist_ok=True)
    fd, tmpchart = tempfile.mkstemp(prefix=".sng-chart-", suffix=".tmp", dir=root)
    os.close(fd)
    fd, tmparchive = tempfile.mkstemp(prefix=".sng-backup-", suffix=".tmp", dir=root)
    os.close(fd)
    try:
        _decode_entry(path, entry, index.xor_mask, tmpchart, cancel)
        chart_digest = hashlib.sha256()
        with open(tmpchart, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                if cancel is not None and cancel.is_set(): raise InterruptedError("SNG backup cancelled")
                chart_digest.update(chunk)
        manifest = {
            "format": 1,
            "source": os.path.normcase(os.path.realpath(os.path.abspath(path))),
            "entry": name,
            "chart_sha256": chart_digest.hexdigest(),
        }
        with zipfile.ZipFile(tmparchive, "w", compression=zipfile.ZIP_STORED) as zf:
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False,
                                                     separators=(",", ":")))
            zf.write(tmpchart, "chart.bin")
        # A competing backup creator may have won; never overwrite its original.
        try:
            # Same-directory hard link publishes atomically without replacing a
            # first backup if two processing jobs race to create it.
            os.link(tmparchive, destination)
        except FileExistsError:
            _load_chart_backup(destination, path)
            return destination
        return destination
    finally:
        for candidate in (tmpchart, tmparchive):
            if os.path.exists(candidate): os.unlink(candidate)


def _load_chart_backup(backup: str, path: str) -> tuple[dict, bytes]:
    """Validate sidecar structure, source binding, and chart integrity."""
    try:
        with zipfile.ZipFile(backup, "r") as zf:
            if set(zf.namelist()) != {"manifest.json", "chart.bin"}:
                raise ValueError("invalid chart backup contents")
            manifest = json.loads(zf.read("manifest.json"))
            chart = zf.read("chart.bin")
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError) as exc:
        raise ValueError("invalid chart backup") from exc
    expected_source = os.path.normcase(os.path.realpath(os.path.abspath(path)))
    if manifest.get("format") != 1 or manifest.get("source") != expected_source:
        raise ValueError("chart backup belongs to a different SNG package")
    if manifest.get("entry", "").lower() not in ("notes.chart", "notes.mid"):
        raise ValueError("invalid chart backup entry")
    if hashlib.sha256(chart).hexdigest() != manifest.get("chart_sha256"):
        raise ValueError("chart backup integrity check failed")
    return manifest, chart


def restore_chart_sng(path: str, backup_dir: str | None = None, cancel=None) -> bool:
    """Restore the backed up notes entry while streaming all other entries unchanged."""
    backup = _chart_backup_path(path, backup_dir)
    if not os.path.isfile(backup):
        return False
    if cancel is not None and cancel.is_set(): raise InterruptedError("SNG restore cancelled")
    manifest, chart = _load_chart_backup(backup, path)
    with open(path, "rb") as f:
        index = _read_index(f)
    name = manifest.get("entry")
    entry_map = {n: (n, size, offset) for n, size, offset in index.entries}
    if name not in entry_map:
        raise ValueError("backed up chart entry is missing")
    sources: dict[str, str | bytes | _PackedEntryRef] = {}
    for entry_name, size, offset in index.entries:
        sources[entry_name] = chart if entry_name == name else _PackedEntryRef(path, offset, size)
    directory = os.path.dirname(os.path.abspath(path))
    fd, candidate = tempfile.mkstemp(prefix=".sng-chart-restore-", suffix=".tmp", dir=directory)
    os.close(fd)
    try:
        _pack_sng_paths(index.metadata, sources, candidate, index.xor_mask, cancel)
        with open(candidate, "rb") as f:
            restored = _read_index(f)
        if (restored.metadata != index.metadata
                or [e[0] for e in restored.entries] != [e[0] for e in index.entries]):
            raise ValueError("restored SNG structure changed unexpectedly")
        for before, after in zip(index.entries, restored.entries):
            if before[0] == name:
                continue
            if (_encoded_entry_digest(path, before[2], before[1], cancel)
                    != _encoded_entry_digest(candidate, after[2], after[1], cancel)):
                raise ValueError(f"restored SNG asset validation failed: {before[0]}")
        target = next((e for e in restored.entries if e[0] == name), None)
        if not target or _decoded_entry_digest(candidate, target, index.xor_mask, cancel) != manifest["chart_sha256"]:
            raise ValueError("restored chart failed validation")
        if cancel is not None and cancel.is_set(): raise InterruptedError("SNG restore cancelled")
        os.chmod(candidate, stat.S_IMODE(os.stat(path).st_mode))
        os.replace(candidate, path)
        return True
    finally:
        if os.path.exists(candidate): os.unlink(candidate)


def _merge_generated_difficulties(source_path: str, processed_path: str,
                                  diffs: list[str], destination: str) -> None:
    """Copy only newly generated gem events onto source MIDI tracks.

    `process_midi` is used as a reducer, but its normalization/Expert+ work must
    not rewrite a chart author's existing notes. This merge keeps source tracks
    intact except for selected lower-tier gems.
    """
    import mido
    from .midi_utils import to_abs, to_track
    original = mido.MidiFile(source_path)
    reduced = mido.MidiFile(processed_path, clip=True)
    windows = {"easy": (59, 64), "medium": (71, 76), "hard": (83, 88),
               "expert": (95, 100)}
    requested = [(d.lower(), windows[d.lower()],
                  ((59, 66) if d.lower() == "easy" else
                   (71, 78) if d.lower() == "medium" else
                   (83, 90) if d.lower() == "hard" else (95, 102)))
                 for d in diffs if d.lower() in windows]
    scale = original.ticks_per_beat / float(reduced.ticks_per_beat)
    out_tracks = []
    for src in original.tracks:
        name = (src.name or "").strip().upper()
        candidates = [tr for tr in reduced.tracks
                      if (tr.name or "").strip().upper() == name]
        if not candidates or not name.startswith("PART ") or not requested:
            out_tracks.append(src.copy())
            continue
        src_events = to_abs(src)
        if not any(e.msg.type == "note_on" and e.msg.velocity > 0
                   and 95 <= getattr(e.msg, "note", -1) <= 100 for e in src_events):
            out_tracks.append(src.copy())
            continue
        existing = {diff for diff, (lo, hi), _ in requested
                    if any(e.msg.type == "note_on" and e.msg.velocity > 0
                           and lo <= getattr(e.msg, "note", -1) <= hi for e in src_events)}
        additions = []
        for tr in candidates:
            for event in to_abs(tr):
                msg = event.msg
                note = getattr(msg, "note", -1)
                if (msg.type in ("note_on", "note_off")
                        and any(diff not in existing and event_lo <= note <= event_hi
                                for diff, _, (event_lo, event_hi) in requested)):
                    from .midi_utils import AbsEvent
                    additions.append(AbsEvent(round(event.abs_tick * scale), msg.copy(time=0)))
        if additions:
            from .midi_utils import AbsEvent
            events = [AbsEvent(e.abs_tick, e.msg.copy(time=0)) for e in src_events] + additions
            rebuilt = to_track(events)
            rebuilt.name = src.name
            out_tracks.append(rebuilt)
        else:
            out_tracks.append(src.copy())
    original.tracks = mido.MidiTrack(out_tracks)
    original.save(destination)


def _append_chart_difficulties(chart_path: str, processed_mid: str,
                               diffs: list[str], destination: str) -> None:
    """Append only requested generated gems to the original .chart sections."""
    import re
    import mido
    from .midi_utils import to_abs
    raw = open(chart_path, "rb").read()
    text = raw.decode("utf-8-sig", errors="replace")
    resolution_match = re.search(r"(?im)^\s*Resolution\s*=\s*(\d+)", text)
    resolution = int(resolution_match.group(1)) if resolution_match else 192
    mid = mido.MidiFile(processed_mid, clip=True)
    winbase = {"easy": 60, "medium": 72, "hard": 84, "expert": 96}
    suffixes = {"PART GUITAR": "Single", "PART GUITAR COOP": "DoubleGuitar",
                "PART BASS": "DoubleBass", "PART RHYTHM": "DoubleRhythm",
                "PART KEYS": "Keyboard", "PART DRUMS": "Drums"}
    generated: dict[str, list[tuple[int, int, int]]] = {}
    scale = resolution / float(mid.ticks_per_beat)
    from .chart import _parse
    _, original_sections = _parse(chart_path)
    for tr in mid.tracks:
        name = (tr.name or "").strip().upper()
        suffix = suffixes.get(name)
        if suffix is None: continue
        events = to_abs(tr)
        for diff in diffs:
            base = winbase.get(diff.lower())
            if base is None: continue
            section_name = diff.capitalize() + suffix
            # Chart reducer emits notes for all populated tiers as input. Never
            # append those authored events a second time.
            valid_lanes = set(range(6)) | {32} if suffix == "Drums" else set(range(5)) | {7}
            chart_section = original_sections.get(section_name, [])
            has_gems = False
            for _, kind, args in chart_section:
                try:
                    if kind == "N" and int(args.split()[0]) in valid_lanes:
                        has_gems = True
                        break
                except (IndexError, ValueError):
                    pass
            if has_gems:
                continue
            opens: dict[int, list[int]] = {}
            for e in events:
                msg = e.msg
                note = getattr(msg, "note", -1)
                if msg.type == "note_on" and msg.velocity > 0:
                    opens.setdefault(note, []).append(e.abs_tick)
                elif msg.type in ("note_off", "note_on"):
                    stack = opens.get(note)
                    if stack:
                        start = stack.pop(0)
                        if (base - 1 <= note <= base + 4
                                or (name != "PART DRUMS" and base + 5 <= note <= base + 6)
                                or (name != "PART DRUMS" and note == 104)):
                            if name != "PART DRUMS" and note in (base + 5, base + 6):
                                lane = 5
                            elif name != "PART DRUMS" and note == 104:
                                lane = 6
                            else:
                                lane = 32 if name == "PART DRUMS" and note == base - 1 else (7 if note == base - 1 else note - base)
                            if lane < 0: continue
                            tick = max(0, round(start * scale))
                            length = max(0, round((e.abs_tick - start) * scale))
                            section = section_name
                            generated.setdefault(section, []).append((tick, lane, length))
    if not generated:
        shutil.copy2(chart_path, destination)
        return
    # Insert into an existing empty/marker-only section when one is present;
    # otherwise append a new section. Splicing by byte offset preserves all
    # original chart bytes outside the exact insertion points.
    newline = b"\r\n" if b"\r\n" in raw else b"\n"
    target_sections = set(generated)
    insertion_offsets: dict[str, int] = {}
    current: str | None = None
    opened = False
    pos = 0
    for line in raw.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith(b"[") and stripped.endswith(b"]"):
            try: current = stripped[1:-1].decode("utf-8")
            except UnicodeDecodeError: current = None
            opened = False
        elif stripped == b"{":
            opened = True
        elif stripped == b"}" and opened:
            if current in target_sections and current not in insertion_offsets:
                insertion_offsets[current] = pos
            current = None
            opened = False
        pos += len(line)

    splices: list[tuple[int, bytes]] = []
    missing: list[bytes] = []
    for section, notes in generated.items():
        if not notes: continue
        lines = b"".join(f"  {tick} = N {lane} {length}".encode("ascii") + newline
                         for tick, lane, length in sorted(notes))
        insertion = insertion_offsets.get(section)
        if insertion is not None:
            prefix = b"" if insertion == 0 or raw[:insertion].endswith((b"\n", b"\r")) else newline
            splices.append((insertion, prefix + lines))
        else:
            missing.append(b"[" + section.encode("ascii") + b"]" + newline + b"{" + newline
                           + lines + b"}" + newline)
    updated = raw
    for offset, content in sorted(splices, reverse=True):
        updated = updated[:offset] + content + updated[offset:]
    if missing:
        if updated and not updated.endswith((b"\n", b"\r")):
            updated += newline
        for section_bytes in missing:
            if updated and not updated.endswith(newline + newline):
                updated += newline
            updated += section_bytes
    with open(destination, "wb") as out:
        out.write(updated)


def _process_sng(path: str, diffs_to_gen: list[str], *, log_fn=None,
                do_expert_plus: bool = True, threshold_ms: float = 125.0,
                cancel=None, backup: bool = True, backup_dir: str | None = None) -> dict:
    """Add selected missing MIDI difficulties in one SNG, preserving every other entry.

    Only the embedded notes entry is retained in a compact sidecar; replacement
    occurs only after the rebuilt package passes structural validation. Media is copied in chunks.
    """
    log = log_fn or _noop_log
    if cancel is not None and cancel.is_set(): return {"status": "cancelled"}
    with open(path, "rb") as f: index = _read_index(f)
    if not diffs_to_gen: return {"status": "skipped", "reason": "no difficulties selected"}
    directory = os.path.dirname(os.path.abspath(path))
    with tempfile.TemporaryDirectory(prefix="downcharter-sng-") as work:
        file_sources: dict[str, str | bytes | _PackedEntryRef] = {}
        entry_lookup = {name.lower(): (name, size, offset) for name, size, offset in index.entries}
        midi_key = next((k for k in entry_lookup if k in ("notes.mid", "notes.chart")), None)
        if midi_key is None: raise FileNotFoundError("SNG contains no notes.mid or notes.chart")
        original_name, original_size, original_offset = entry_lookup[midi_key]
        is_chart = midi_key.endswith(".chart")
        source_path = os.path.join(work, "source.chart" if is_chart else "source.mid")
        try:
            _decode_entry(path, (original_name, original_size, original_offset), index.xor_mask, source_path, cancel)
        except InterruptedError:
            return {"status": "cancelled"}
        if not _missing_requested_diffs(source_path, is_chart, diffs_to_gen):
            return {"status": "skipped", "reason": "no missing requested difficulties"}
        for name, size, offset in index.entries:
            if name == original_name:
                src = source_path
            else:
                src = _PackedEntryRef(path, offset, size)
            file_sources[name] = src
        input_name, input_path = entry_lookup[midi_key][0], file_sources[entry_lookup[midi_key][0]]
        if is_chart:
            from .chart import chart_to_midi
            mid = chart_to_midi(input_path, all_difficulties=True, apply_offset=False)
            midi_path = os.path.join(work, "notes.mid")
            mid.save(midi_path)
            input_path = midi_path
            input_name = "notes.mid"
        from .processor import process_midi
        output_mid = os.path.join(work, "processed.mid")
        stats = process_midi(input_path, output_mid, list(diffs_to_gen), False,
                             threshold_ms, False, None, False, False, do_vocal_sep=False)
        if cancel is not None and cancel.is_set(): return {"status": "cancelled"}
        if not os.path.isfile(output_mid): raise ValueError("MIDI processing did not produce output")
        import mido
        result_mid = mido.MidiFile(output_mid)
        if not any((tr.name or "").strip().upper().startswith("PART ") for tr in result_mid.tracks):
            raise ValueError("processed MIDI failed validation: no instrument tracks")
        if is_chart:
            updated_chart = os.path.join(work, "updated.chart")
            _append_chart_difficulties(file_sources[entry_lookup[midi_key][0]], output_mid,
                                       list(diffs_to_gen), updated_chart)
            file_sources[entry_lookup[midi_key][0]] = updated_chart
        else:
            merged_mid = os.path.join(work, "merged.mid")
            _merge_generated_difficulties(input_path, output_mid, list(diffs_to_gen), merged_mid)
            file_sources[input_name] = merged_mid
        fd, candidate = tempfile.mkstemp(prefix=".sng-candidate-", suffix=".tmp", dir=directory)
        os.close(fd)
        try:
            try:
                _pack_sng_paths(index.metadata, file_sources, candidate, index.xor_mask, cancel)
            except InterruptedError:
                return {"status": "cancelled"}
            with open(candidate, "rb") as f: packed_index = _read_index(f)
            if packed_index.metadata != index.metadata:
                raise ValueError("rebuilt SNG metadata changed unexpectedly")
            if [e[0] for e in packed_index.entries] != [e[0] for e in index.entries]:
                raise ValueError("rebuilt SNG file list changed unexpectedly")
            # Compare decoded bytes for every embedded asset against the source
            # used to build this candidate, without loading them into memory.
            try:
                for expected, actual in zip(index.entries, packed_index.entries):
                    if cancel is not None and cancel.is_set(): return {"status": "cancelled"}
                    src = file_sources[expected[0]]
                    if isinstance(src, _PackedEntryRef):
                        source_digest = _encoded_entry_digest(src.package_path, src.offset, src.size, cancel)
                        result_digest = _encoded_entry_digest(candidate, actual[2], actual[1], cancel)
                    else:
                        if isinstance(src, bytes):
                            source_digest = hashlib.sha256(src).hexdigest()
                        else:
                            digest = hashlib.sha256()
                            with open(src, "rb") as sf:
                                for chunk in iter(lambda: sf.read(1024 * 1024), b""):
                                    if cancel is not None and cancel.is_set(): return {"status": "cancelled"}
                                    digest.update(chunk)
                            source_digest = digest.hexdigest()
                        result_digest = _decoded_entry_digest(candidate, actual, index.xor_mask, cancel)
                    if (expected[0] != actual[0] or result_digest != source_digest):
                        raise ValueError(f"rebuilt SNG data verification failed: {expected[0]}")
            except InterruptedError:
                return {"status": "cancelled"}
            # Validate the embedded MIDI without materializing large audio/video.
            validation_name = original_name
            with open(candidate, "rb") as f:
                packed_index = _read_index(f)
                embedded = next((e for e in packed_index.entries if e[0] == validation_name), None)
                if not embedded or embedded[1] < 14:
                    raise ValueError("rebuilt SNG MIDI validation failed")
                f.seek(embedded[2])
                midi_tmp = os.path.join(work, "validation.mid")
                with open(midi_tmp, "wb") as out:
                    try:
                        _xor_stream(f, out, packed_index.xor_mask, embedded[1], cancel)
                    except InterruptedError:
                        return {"status": "cancelled"}
            if is_chart:
                from .chart import chart_to_midi
                chart_to_midi(midi_tmp, all_difficulties=True)
            else:
                with open(midi_tmp, "rb") as mf:
                    if mf.read(4) != b"MThd":
                        raise ValueError("rebuilt SNG MIDI validation failed")
                mido.MidiFile(midi_tmp)
            if cancel is not None and cancel.is_set(): return {"status": "cancelled"}
            backup_path = None
            if backup:
                try:
                    backup_path = backup_chart_sng(path, backup_dir, cancel)
                except InterruptedError:
                    return {"status": "cancelled"}
            if cancel is not None and cancel.is_set(): return {"status": "cancelled"}
            os.chmod(candidate, stat.S_IMODE(os.stat(path).st_mode))
            os.replace(candidate, path)
        finally:
            if os.path.exists(candidate): os.unlink(candidate)
    log("  ✓ SNG updated atomically\n", "ok")
    return {"status": "processed", "generated_diffs": list(diffs_to_gen),
            "backup_path": backup_path if backup else None, "stats": stats}


def process_sng(path: str, diffs_to_gen: list[str], *, log_fn=None,
                do_expert_plus: bool = True, threshold_ms: float = 125.0,
                cancel=None, backup: bool = True, backup_dir: str | None = None) -> dict:
    """Process an SNG while retaining Phase Shift's non-standard sysex bytes.

    Mido validates sysex payloads as 7-bit MIDI data. Phase Shift stores 0xFF
    in those payloads; temporarily allow byte values through Mido's *sysex
    data* validator for the duration of this complete read/merge/write flow.
    Other MIDI fields keep their normal validation.
    """
    import mido.messages.checks as checks
    import mido.midifiles.midifiles as midifiles

    # Other threads continue to use Mido's normal validation while this
    # operation accepts the extended bytes in Phase Shift messages.
    with _MIDO_SYSEX_CHECK_LOCK:
        original_check = checks._CHECKS["data"]
        original_read_track = midifiles.read_track
        owner_thread = threading.get_ident()

        def check_sysex_octets(data):
            if threading.get_ident() != owner_thread:
                return original_check(data)
            for value in data:
                if not isinstance(value, int) or not 0 <= value <= 255:
                    raise ValueError("sysex data byte must be in range 0..255")

        checks._CHECKS["data"] = check_sysex_octets

        def read_track_preserving_channel_running_status(infile, debug=False, clip=False):
            # Some SNG MIDI tracks place a Phase Shift sysex between events
            # encoded with channel running status. Mido treats F0/F7 as the new
            # running status, then consumes following channel bytes as sysex
            # lengths. Keep the last channel status across sysex events.
            if threading.get_ident() != owner_thread:
                return original_read_track(infile, debug=debug, clip=clip)
            from mido.midifiles.midifiles import (
                MidiTrack, read_chunk_header, read_variable_int, read_byte,
                read_meta_message, read_sysex, read_message, _dbg,
            )
            track = MidiTrack()
            name, size = read_chunk_header(infile)
            if name != b"MTrk":
                raise OSError("no MTrk header at start of track")
            if debug:
                _dbg(f"-> size={size}"); _dbg()
            start = infile.tell()
            last_status = None
            while infile.tell() - start < size:
                if debug: _dbg("Message:")
                delta = read_variable_int(infile)
                if debug: _dbg(f"-> delta={delta}")
                status_byte = read_byte(infile)
                if status_byte < 0x80:
                    if last_status is None:
                        raise OSError("running status without last_status")
                    peek_data = [status_byte]
                    status_byte = last_status
                else:
                    peek_data = []
                    # System exclusive messages don't replace channel running
                    # status in these files. Meta messages never replace it.
                    if status_byte != 0xff and status_byte not in (0xf0, 0xf7):
                        last_status = status_byte
                if status_byte == 0xff:
                    msg = read_meta_message(infile, delta)
                elif status_byte in (0xf0, 0xf7):
                    msg = read_sysex(infile, delta, clip)
                else:
                    msg = read_message(infile, status_byte, peek_data, delta, clip)
                track.append(msg)
                if debug: _dbg(f"-> {msg!r}"); _dbg()
            if infile.tell() - start != size:
                raise OSError("track size mismatch")
            return track

        midifiles.read_track = read_track_preserving_channel_running_status
        try:
            return _process_sng(path, diffs_to_gen, log_fn=log_fn,
                                do_expert_plus=do_expert_plus,
                                threshold_ms=threshold_ms, cancel=cancel,
                                backup=backup, backup_dir=backup_dir)
        finally:
            checks._CHECKS["data"] = original_check
            midifiles.read_track = original_read_track
