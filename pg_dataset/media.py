"""Read reviewed local assets with explicit bounds and canonical file names."""

import hashlib
import io
import os
import shutil
import stat
import struct
import subprocess
import zlib
from pathlib import Path

LIMITS = {"image": 8 * 1024 * 1024, "video": 16 * 1024 * 1024}
SUFFIXES = {"image": ".png", "video": ".mp4"}
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_ALLOWED_CHUNKS = {b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS"}


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def input_path(root, relative, *, suffix):
    root = Path(root).resolve(strict=True)
    if not isinstance(relative, str) or not relative or "\\" in relative or "\0" in relative:
        raise ValueError("invalid relative media path")
    nominal = Path(relative)
    if nominal.is_absolute() or ".." in nominal.parts or nominal.suffix.casefold() != suffix:
        raise ValueError(f"expected a root-relative {suffix} asset path")
    resolved = (root / nominal).resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError("media path escapes configured media root")
    return resolved


def read_asset(path, limit):
    # The descriptor check covers FIFOs and last-component replacements after
    # canonical path resolution. Use sources in a directory controlled by the curator.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit:
            raise ValueError("asset must be a nonempty regular file inside the byte limit")
        data = file.read(limit + 1)
        if not 0 < len(data) <= limit:
            raise ValueError("asset changed size or exceeds the byte limit")
        return data


def _validate_png(data):
    if not data.startswith(_PNG_SIGNATURE):
        raise ValueError("expected a PNG file")
    i, image_data, first = 8, False, True
    while i < len(data):
        if i + 12 > len(data):
            break
        length, kind = struct.unpack_from(">I4s", data, i)
        next_i = i + 12 + length
        if next_i > len(data):
            break
        if kind not in _PNG_ALLOWED_CHUNKS:
            raise ValueError("PNG contains unapproved metadata or animation chunks; export a clean 256x256 PNG")
        chunk = memoryview(data)[i + 4 : next_i - 4]
        crc = struct.unpack_from(">I", data, next_i - 4)[0]
        if zlib.crc32(chunk) != crc:
            raise ValueError("PNG chunk checksum mismatch")
        if first:
            if kind != b"IHDR" or length != 13 or struct.unpack_from(">II", data, i + 8) != (256, 256):
                raise ValueError("expected a 256x256 PNG")
        elif kind == b"IHDR":
            raise ValueError("PNG contains more than one header")
        if kind == b"IDAT" and length > 0:
            image_data = True
        if kind == b"IEND" and length == 0 and next_i == len(data) and image_data:
            return
        if kind == b"IEND":
            break
        first, i = False, next_i
    raise ValueError("PNG has missing image data, invalid chunks, or trailing data")


def _decode_png(data, *, perceptual):
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Image decoding and perceptual matching require Pillow") from exc
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.size != (256, 256):
                raise ValueError("expected a 256x256 PNG")
            image.load()
            if not perceptual:
                return None
            # Composite transparency on white before measuring dhash.
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            gray = Image.alpha_composite(background, rgba).convert("L")
            pixels = gray.resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    except OSError as exc:
        raise ValueError("could not decode PNG pixels") from exc
    result = 0
    for y in range(8):
        for x in range(8):
            offset = y * 9 + x
            result = (result << 1) | (pixels[offset] > pixels[offset + 1])
    return result


def decode_mp4(path):
    encoder = shutil.which("ffmpeg")
    if encoder is None:
        raise RuntimeError("Video decode verification requires local FFmpeg")
    args = [
        encoder, "-nostdin", "-hide_banner", "-loglevel", "error", "-xerror",
        "-protocol_whitelist", "file,pipe", "-f", "mov", "-enable_drefs", "0",
        "-threads", "1", "-i", str(path), "-map", "0:v:0",
        "-an", "-sn", "-dn", "-f", "null", "-",
    ]
    try:
        subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
    except subprocess.CalledProcessError as exc:
        raise ValueError("FFmpeg could not decode the video stream") from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("FFmpeg video decode exceeded the 20-second budget") from exc


def read_reviewed(root, row, *, perceptual, verify_decode):
    kind = "video" if row["family"] == "temporal" else "image"
    source = input_path(root, row["media"]["path"], suffix=SUFFIXES[kind])
    data = read_asset(source, LIMITS[kind])
    if digest_bytes(data) != row["media"]["sha256"]:
        raise ValueError("source asset checksum mismatch")
    fingerprint = None
    if kind == "image":
        _validate_png(data)
        if perceptual or verify_decode:
            fingerprint = _decode_png(data, perceptual=perceptual)
    elif data[4:8] != b"ftyp":
        raise ValueError("expected an MP4 container")
    return kind, data, fingerprint
