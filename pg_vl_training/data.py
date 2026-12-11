"""Local image and split validation for Qwen3-VL SFT."""

import hashlib
import io
import json
import re
import struct
import unicodedata
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

MAX_BYTES = 32 * 1024 * 1024
MAX_PIXELS = 24_000_000
MAX_LINE = 128 * 1024
MAX_ROWS = 100_000
MAX_MANIFEST_BYTES = 128 * 1024 * 1024
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")
SPECIAL = re.compile(r"<\|[^<>\n]*\|>")
FIELDS = frozenset(("id", "group_id", "split", "images", "prompt", "response"))
SPLITS = frozenset(("train", "dev", "test"))


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def _parse(text):
    return json.loads(text, object_pairs_hook=_object, parse_constant=_invalid_constant)


def _text(value, field, limit):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"{field} must contain 1–{limit} characters")
    if SPECIAL.search(value) or any(
        unicodedata.category(char) in ("Cs", "Cc") and char not in "\t\n\r"
        for char in value
    ):
        raise ValueError(f"{field} includes a reserved chat marker or control character")
    return value.strip()


def _location(root, name):
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
        raise ValueError("image path must be relative to --image-root")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or ":" in name:
        raise ValueError("image path must be relative to --image-root")
    candidate = (root / relative).resolve(strict=True)
    if not candidate.is_relative_to(root) or not candidate.is_file():
        raise ValueError("image path is not a file beneath --image-root")
    return candidate


def _decode(path):
    from PIL import Image, ImageOps, UnidentifiedImageError

    with path.open("rb") as handle:
        blob = handle.read(MAX_BYTES + 1)
    if len(blob) > MAX_BYTES:
        raise ValueError("encoded image exceeds 32 MiB")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(blob), formats=["JPEG", "PNG", "WEBP"]) as source:
                if source.width * source.height > MAX_PIXELS:
                    raise ValueError("decoded image exceeds 24 megapixels")
                if getattr(source, "n_frames", 1) != 1:
                    raise ValueError("animated image is unsupported")
                image = ImageOps.exif_transpose(source).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning, OSError) as error:
        raise ValueError("invalid static JPEG, PNG, or WebP image") from error
    digest = hashlib.sha256(struct.pack(">II", *image.size))
    digest.update(image.tobytes())
    return image, digest.hexdigest()


@dataclass(frozen=True)
class Row:
    id: str
    group_id: str
    split: str
    image: str
    image_digest: str
    prompt: str
    response: str

    def open_image(self, root):
        image, current = _decode(_location(root, self.image))
        if current != self.image_digest:
            raise ValueError(f"image changed since audit for {self.id}")
        return image

    def fingerprint_bytes(self):
        fields = (self.id, self.group_id, self.split, self.image_digest, self.prompt, self.response)
        return json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def audit(manifest, root):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("--image-root must name a directory")
    seen_id = set()
    seen_groups = {}
    seen_media = {}
    seen_pairs = set()
    media_cache = {}
    rows = []
    total_bytes = 0
    with Path(manifest).open("rb") as handle:
        for line_number in range(1, MAX_ROWS + 2):
            line = handle.readline(MAX_LINE + 1)
            if not line:
                break
            try:
                total_bytes += len(line)
                if line_number > MAX_ROWS or len(line) > MAX_LINE or total_bytes > MAX_MANIFEST_BYTES:
                    raise ValueError("manifest exceeds byte, row, or line limit")
                record = _parse(line.decode("utf-8"))
                if not isinstance(record, dict) or record.keys() != FIELDS:
                    raise ValueError(f"expected fields {sorted(FIELDS)}")
                item, group, split = (record[key] for key in ("id", "group_id", "split"))
                if not all(isinstance(value, str) and ID.fullmatch(value) for value in (item, group)):
                    raise ValueError("id and group_id must be safe identifiers")
                if not isinstance(split, str) or split not in SPLITS:
                    raise ValueError("split must be train, dev, or test")
                if item in seen_id:
                    raise ValueError("duplicate id")
                if seen_groups.setdefault(group, split) != split:
                    raise ValueError("group overlaps splits")
                images = record["images"]
                if not isinstance(images, list) or len(images) != 1:
                    raise ValueError("images must contain exactly one path")
                path = _location(root, images[0])
                if path not in media_cache:
                    _, media_cache[path] = _decode(path)
                digest = media_cache[path]
                if seen_media.setdefault(digest, group) != group:
                    raise ValueError("same decoded RGB image appears in multiple groups")
                prompt = _text(record["prompt"], "prompt", 16_384)
                response = _text(record["response"], "response", 16_384)
                if (digest, prompt) in seen_pairs:
                    raise ValueError("duplicate image and prompt")
                seen_id.add(item)
                seen_pairs.add((digest, prompt))
                rows.append(Row(item, group, split, images[0], digest, prompt, response))
            except (OSError, RuntimeError, ValueError) as error:
                raise ValueError(f"manifest line {line_number}: {error}") from error
    if not any(row.split == "train" for row in rows):
        raise ValueError("manifest requires at least one train row")

    fingerprint = hashlib.sha256(b"pg-vl-sft-dataset-v1\n")
    for row in sorted(rows, key=lambda item: item.id):
        fingerprint.update(row.fingerprint_bytes() + b"\n")
    return rows, {
        "schema_version": 1,
        "data_sha256": fingerprint.hexdigest(),
        "rows_by_split": dict(sorted(Counter(row.split for row in rows).items())),
        "group_count": len(seen_groups),
        "unique_images": len(seen_media),
    }
