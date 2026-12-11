"""Generate non-sensitive PNG fixtures without external dependencies."""

import hashlib
import json
import random
import struct
import zlib
from pathlib import Path

from .documents import build_documents, prepare_cjk_font
from .video import VIDEO_FPS, VIDEO_FRAMES, VIDEO_GROUPS, ffmpeg_encoder, temporal_group

SIZE = 256
COLORS = {
    "red": (206, 42, 51),
    "blue": (41, 99, 219),
    "green": (41, 154, 82),
    "yellow": (235, 175, 18),
}
SHAPES = ("square", "circle", "triangle")
IMAGE_FAMILIES = ("count", "spatial", "grounding", "ocr", "table")
FAMILIES = (*IMAGE_FAMILIES, "temporal")
SPLIT_SIZES = {"train": 10, "dev": 15, "test": 30}
LEVELS = ("easy", "hard")


def write_jsonl(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def _png_chunk(kind, content):
    payload = kind + content
    return struct.pack(">I", len(content)) + payload + struct.pack(">I", zlib.crc32(payload))


def _png_bytes(pixels):
    stride = SIZE * 3
    scanlines = b"".join(b"\x00" + pixels[y : y + stride] for y in range(0, len(pixels), stride))
    header = struct.pack(">IIBBBBB", SIZE, SIZE, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(scanlines, level=9))
        + _png_chunk(b"IEND", b"")
    )


def _box(obj):
    col, row, color, shape = obj
    cx, cy = col * 60 + 38, row * 60 + 38
    return [cx - 15, cy - 15, cx + 15, cy + 15]


def _render(objects):
    pixels = bytearray(bytes((250, 250, 250)) * SIZE * SIZE)
    for obj in objects:
        left, top, right, bottom = _box(obj)
        _, _, color, shape = obj
        rgb = bytes(COLORS[color])
        for y in range(top, bottom):
            for x in range(left, right):
                dx, dy = 2 * x + 1 - left - right, 2 * y + 1 - top - bottom
                if shape == "circle" and dx * dx + dy * dy > 30**2:
                    continue
                if shape == "triangle" and abs(dx) > y - top + 1:
                    continue
                offset = (y * SIZE + x) * 3
                pixels[offset : offset + 3] = rgb
    return _png_bytes(pixels)


def _latent_group(rng, family, level):
    cells = [(i % 4, i // 4) for i in rng.sample(range(16), 12)]
    pairs = [(c, s) for c in COLORS for s in SHAPES]
    first, second = rng.sample(pairs, 2)
    n = 3 if level == "easy" else 8
    alternatives = [pair for pair in pairs if pair not in (first, second)]
    # Hard distractors share the target's shape or color and compete visually.
    near = [pair for pair in alternatives if pair[0] == first[0] or pair[1] == first[1]]
    distractors = rng.choices(near if level == "hard" else alternatives, k=n)
    if family == "count":
        count = rng.randint(1, 2 if level == "easy" else 3)
        before = [(cells[i], first) for i in range(count)]
        img_a = before + [(cells[count + i], d) for i, d in enumerate(distractors)]
        img_b = img_a.copy()
        img_b[count] = (img_b[count][0], first)
        prompt = f"How many {first[0]} {first[1]}s are visible? Return one integer."
        return img_a, img_b, prompt, count, count + 1
    if family == "spatial":
        a, b = cells[0], next(cell for cell in cells[1:] if cell[0] != cells[0][0])
        before = [(a, first), (b, second)]
        after = [(b, first), (a, second)]
        rest = [(cell, word) for cell, word in zip((c for c in cells if c not in (a, b)), distractors)]
        prompt = (
            f"Is the {first[0]} {first[1]} to the left or right of the {second[0]} "
            f"{second[1]}? Return only left or right."
        )
        label = "left" if a[0] < b[0] else "right"
        return before + rest, after + rest, prompt, label, "right" if label == "left" else "left"
    a, b = cells[:2]
    rest = [(cell, word) for cell, word in zip(cells[2:], distractors)]
    prompt = (
        f"Locate the {first[0]} {first[1]} in this 256 by 256 image. "
        "Return one JSON array [x_min, y_min, x_max, y_max] in image pixels, "
        "with the top-left at [0, 0]. Use the tight bounding rectangle."
    )
    return [(a, first)] + rest, [(b, first)] + rest, prompt, _box((*a, *first)), _box((*b, *first))


def make_fixtures(
    output, seed=42, split_sizes=None, cjk_font=None, font_index=0, *,
    include_video=False, video_groups_per_split=None,
):
    """Write task assets and separate gold labels to a new directory."""
    fonts = prepare_cjk_font(cjk_font, font_index) if cjk_font is not None else None
    if video_groups_per_split is not None and (
        not include_video or type(video_groups_per_split) is not int or not 1 <= video_groups_per_split <= 32
    ):
        raise ValueError("Video groups per split require video fixtures and must be in [1, 32]")
    video_info = ffmpeg_encoder() if include_video else None
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    rng = random.Random(seed)
    seen, video_scenes = set(), set()
    split_sizes = SPLIT_SIZES if split_sizes is None else split_sizes
    if include_video:
        (output / "videos").mkdir()
        video_rng = random.Random(f"pg_eval/temporal/v1/{seed}")
        video_sizes = {split: video_groups_per_split or VIDEO_GROUPS[split] for split in split_sizes}
    for split, groups in split_sizes.items():
        tasks, labels = [], []
        for index in range(groups):
            family = IMAGE_FAMILIES[index % len(IMAGE_FAMILIES)]
            level = LEVELS[(index // len(IMAGE_FAMILIES)) % len(LEVELS)]
            group = f"{split}-{index:03d}"
            for _ in range(100):
                if family in ("ocr", "table"):
                    image_a, image_b, prompt, val_a, val_b = build_documents(
                        rng, family, level, _png_bytes, fonts=fonts
                    )
                    images = [image_a, image_b]
                else:
                    img_a, img_b, prompt, val_a, val_b = _latent_group(rng, family, level)
                    images = [
                        _render([(*cell, *pair) for cell, pair in objects])
                        for objects in (img_a, img_b)
                    ]
                hashes = [hashlib.sha256(image).hexdigest() for image in images]
                if len(set(hashes)) == 2 and not seen.intersection(hashes):
                    break
            else:
                raise RuntimeError(f"Failed to construct distinct fixtures for {group}")
            seen.update(hashes)
            for variant, (value, image, digest) in enumerate(zip((val_a, val_b), images, hashes)):
                item_id = f"{group}-{variant}"
                relative = Path("images") / f"{item_id}.png"
                (output / relative).write_bytes(image)
                tasks.append(
                    dict(
                        id=item_id, split=split, group=group, difficulty=level, family=family,
                        image=relative.as_posix(), sha256=digest, prompt=prompt, schema=1,
                    )
                )
                labels.append(dict(id=item_id, value=value))
        if include_video:
            for index in range(video_sizes[split]):
                level = LEVELS[index % len(LEVELS)]
                group = f"{split}-video-{index:03d}"
                prompt, pair = temporal_group(video_info[0], video_rng, level == "hard", seen, video_scenes)
                for variant, (movie, digest, label) in enumerate(pair):
                    item_id = f"{group}-{variant}"
                    relative = Path("videos") / f"{item_id}.mp4"
                    (output / relative).write_bytes(movie)
                    tasks.append(dict(
                        id=item_id, split=split, group=group, difficulty=level, family="temporal",
                        video=relative.as_posix(), sha256=digest, prompt=prompt, schema=1,
                    ))
                    labels.append(dict(id=item_id, value=label))
        write_jsonl(output / f"tasks-{split}.jsonl", tasks)
        write_jsonl(output / f"gold-{split}.jsonl", labels)
    info = {"schema": 1, "generator": "pg_eval.synthetic.v1", "synthetic": True, "seed": seed,
            "groups": split_sizes, "cjk_font": fonts[2] if fonts is not None else None}
    if include_video:
        info["video"] = {
            "generator": "pg_eval.temporal.v1", "encoder": video_info[1], "groups": video_sizes,
            "frame_rate": VIDEO_FPS, "frames": VIDEO_FRAMES,
        }
    (output / "fixture-info.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8",
    )
