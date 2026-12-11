"""Render paired synthetic temporal-order clips with a local FFmpeg encoder."""

import hashlib
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

VIDEO_GROUPS = {"train": 4, "dev": 4, "test": 8}
VIDEO_COLORS = {
    "blue": (39, 92, 222),
    "green": (31, 174, 81),
    "red": (219, 39, 54),
    "yellow": (235, 179, 28),
}
VIDEO_WIDTH = 96
VIDEO_FPS = 6
VIDEO_FRAMES = 12


def ffmpeg_encoder():
    encoder = shutil.which("ffmpeg")
    if encoder is None:
        raise RuntimeError("Video fixtures require FFmpeg with the libx264 encoder")
    try:
        version = subprocess.run(
            [encoder, "-version"], check=True, capture_output=True, timeout=10,
        ).stdout.decode("utf-8", "replace").splitlines()[0]
    except (subprocess.SubprocessError, IndexError) as exc:
        raise RuntimeError("Could not identify the local FFmpeg encoder") from exc
    return encoder, version


def _fill(pixels, left, top, width, height, rgb):
    line = bytes(rgb) * width
    for y in range(top, top + height):
        offset = (y * VIDEO_WIDTH + left) * 3
        pixels[offset : offset + len(line)] = line


def _frames(layout, first, second, hard):
    center_x, center_y, side, marker = layout
    phases = [None] * 2 + [first] * 4 + [second] * 4 + [None] * 2
    for frame_index, shade in enumerate(phases):
        pixels = bytearray(bytes((232, 232, 232)) * VIDEO_WIDTH * VIDEO_WIDTH)
        # Static scene marker is shared by each pair. The hard scene also
        # contains a muted moving detail well outside the target square.
        _fill(pixels, 6, 6, 5 + marker % 11, 4, (103, 103, 103))
        if hard:
            _fill(pixels, 75, 8 + 5 * frame_index, 12, 5, (155, 155, 155))
        rgb = VIDEO_COLORS[shade] if shade else (128, 128, 128)
        _fill(pixels, center_x - side // 2, center_y - side // 2, side, side, rgb)
        yield pixels


def _encode(encoder, frames):
    with TemporaryDirectory() as directory:
        movie = Path(directory) / "fixture.mp4"
        command = [
            encoder, "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size",
            f"{VIDEO_WIDTH}x{VIDEO_WIDTH}", "-framerate", str(VIDEO_FPS), "-i", "pipe:0",
            "-an", "-c:v", "libx264", "-threads", "1", "-preset", "ultrafast", "-crf", "12",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-fflags", "+bitexact", "-flags:v", "+bitexact", "-map_metadata", "-1", str(movie),
        ]
        try:
            subprocess.run(command, input=b"".join(frames), check=True, capture_output=True, timeout=20)
        except subprocess.CalledProcessError as exc:
            detail = exc.stderr.decode("utf-8", "replace").strip()
            raise RuntimeError(f"FFmpeg video fixture encoding failed: {detail}") from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("FFmpeg video fixture encoding timed out") from exc
        return movie.read_bytes()


def temporal_group(encoder, rng, hard, seen, used_scenes):
    for _ in range(100):
        layout = (rng.randrange(40, 56), rng.randrange(35, 62), rng.randrange(26, 39), rng.randrange(22))
        scene_identity = (*layout[:3], layout[3] % 11)
        if scene_identity in used_scenes:
            continue
        a, b = rng.sample(tuple(VIDEO_COLORS), 2)
        orders = (f"{a} then {b}", f"{b} then {a}")
        assets = tuple(_encode(encoder, _frames(layout, x, y, hard)) for x, y in ((a, b), (b, a)))
        digests = tuple(hashlib.sha256(asset).hexdigest() for asset in assets)
        if len(set(digests)) == 2 and not seen.intersection(digests):
            used_scenes.add(scene_identity)
            seen.update(digests)
            choices = sorted(orders)
            prompt = (
                "Watch the central square in the video. Ignoring gray, which color appears first "
                f"and which appears second? Choose exactly '{choices[0]}' or '{choices[1]}'."
            )
            return prompt, tuple(zip(assets, digests, orders))
    raise RuntimeError("Could not construct distinct temporal video assets")


def normalize_order(value):
    if not isinstance(value, str):
        return None
    parts = value.casefold().strip().split()
    if (len(parts) == 3 and parts[1] == "then" and parts[0] in VIDEO_COLORS
            and parts[2] in VIDEO_COLORS and parts[0] != parts[2]):
        return " ".join(parts)
    return None
