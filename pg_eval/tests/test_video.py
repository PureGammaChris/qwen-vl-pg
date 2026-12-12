import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pg_eval.__main__ import main
from pg_eval.fixtures import make_fixtures, write_jsonl
from pg_eval.runner import _build_backend
from pg_eval.verify import check_answer, load_gold, load_tasks, media_path, read_jsonl
from pg_eval.video import VIDEO_COLORS, VIDEO_FRAMES, VIDEO_WIDTH


class VideoAdapterTest(unittest.TestCase):
    def test_passes_video_to_llava_without_image_arguments(self):
        runtime = Mock()
        runtime.generate.return_value = SimpleNamespace(text="red then blue")
        module = SimpleNamespace(
            LlavaRuntime=SimpleNamespace(load=Mock(return_value=runtime)),
            RuntimeConfig=Mock(),
        )
        args = SimpleNamespace(
            backend="llava", model="/models/checkpoint", device="npu:0",
            revision=None, offline=True, max_tokens=12, video_frames=6,
        )
        with patch.dict(sys.modules, {"pg_llava": module}):
            predict = _build_backend(args)
            self.assertEqual(predict("order?", Path("clip.mp4"), "video"), "red then blue")
        runtime.generate.assert_called_once_with(
            "order?", video=Path("clip.mp4"), video_frames=6, max_new_tokens=12,
        )

    def test_passes_video_to_qwen_as_video(self):
        client = Mock()
        client.complete.return_value = {"text": "red then blue", "finish_reason": "stop"}
        module = SimpleNamespace(
            Client=Mock(return_value=client), Media=lambda kind, path: (kind, path),
        )
        args = SimpleNamespace(
            backend="qwen", model="model", base_url="http://127.0.0.1:8000/v1", timeout=120, max_tokens=12,
        )
        with patch.dict(sys.modules, {"pg_qwenvl.client": module}):
            predict = _build_backend(args)
            self.assertEqual(predict("order?", Path("clip.mp4"), "video"), "red then blue")
        client.complete.assert_called_once_with(
            prompt="order?", media=(("video", Path("clip.mp4")),), max_tokens=12,
        )
        self.assertTrue(module.Client.call_args.kwargs["require_reported_model"])
        client.complete.return_value = {"text": "red then blue", "finish_reason": "length"}
        with self.assertRaisesRegex(ValueError, "finish normally"):
            predict("order?", Path("clip.mp4"), "video")

    def test_temporal_answer_requires_distinct_order(self):
        self.assertEqual(check_answer("temporal", "  RED then   blue ", "red then blue"), ("correct", None))
        self.assertEqual(check_answer("temporal", "blue then red", "red then blue"), ("wrong", None))
        self.assertEqual(check_answer("temporal", "red then red", "red then blue"), ("invalid", None))
        self.assertEqual(check_answer("temporal", "red then blue or blue then red", "red then blue"), ("invalid", None))


class VideoFixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = shutil.which("ffmpeg")
        if not cls.encoder:
            raise unittest.SkipTest("FFmpeg unavailable")
        encoders = subprocess.run([cls.encoder, "-hide_banner", "-encoders"], check=True, capture_output=True, timeout=10)
        if b"libx264 " not in encoders.stdout:
            raise unittest.SkipTest("FFmpeg libx264 encoder unavailable")
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.dataset = cls.root / "fixture"
        cls.groups = {"train": 1, "dev": 1, "test": 1}
        make_fixtures(cls.dataset, seed=43, split_sizes=cls.groups, include_video=True, video_groups_per_split=2)
        cls.tasks = load_tasks(cls.dataset)
        cls.gold = load_gold(cls.dataset, cls.tasks)

    def test_video_pairs_share_scene_and_reverse_order(self):
        images = {item_id: item for item_id, item in self.tasks.items() if "image" in item}
        videos = {item_id: item for item_id, item in self.tasks.items() if "video" in item}
        self.assertEqual(len(images), 6)
        self.assertEqual(len(videos), 12)
        self.assertEqual(len(set(item["sha256"] for item in videos.values())), 12)
        other = self.root / "regenerated"
        make_fixtures(other, seed=43, split_sizes=self.groups, include_video=True, video_groups_per_split=2)
        self.assertEqual(load_tasks(other), self.tasks)
        image_only = self.root / "images-only"
        make_fixtures(image_only, seed=43, split_sizes=self.groups)
        self.assertEqual(load_tasks(image_only), images)
        pair = [item for item in videos.values() if item["group"] == "test-video-001"]
        self.assertEqual(pair[0]["prompt"], pair[1]["prompt"])
        first, _, last = self.gold[pair[0]["id"]].split()
        self.assertEqual(self.gold[pair[1]["id"]], f"{last} then {first}")
        self.assertEqual(self._decoded_colors(pair[0]), [first, last])
        self.assertEqual(self._decoded_colors(pair[1]), [last, first])

    def _decoded_colors(self, item):
        path = media_path(self.dataset, item)
        decoded = subprocess.run(
            [self.encoder, "-hide_banner", "-loglevel", "error", "-i", str(path),
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", "pipe:1"],
            capture_output=True, check=True, timeout=10,
        ).stdout
        self.assertEqual(len(decoded), VIDEO_FRAMES * VIDEO_WIDTH * VIDEO_WIDTH * 3)
        distances = []
        for frame in (3, 7):
            offset = (frame * VIDEO_WIDTH**2 + VIDEO_WIDTH * 48 + 48) * 3
            rgb = decoded[offset : offset + 3]
            shade = min(VIDEO_COLORS, key=lambda label: sum((a - b)**2 for a, b in zip(VIDEO_COLORS[label], rgb)))
            distances.append(shade)
        return distances

    def test_rejects_mutations_and_cross_split_groups(self):
        def copy_with(note, change):
            destination = self.root / note
            shutil.copytree(self.dataset, destination)
            rows = read_jsonl(destination / "tasks-test.jsonl")
            change(rows)
            write_jsonl(destination / "tasks-test.jsonl", rows)
            return destination

        with self.assertRaisesRegex(ValueError, "video sha256 mismatch"):
            load_tasks(copy_with("digest", lambda rows: rows[-1].update(sha256="0" * 64)))
        with self.assertRaisesRegex(ValueError, "group overlaps splits"):
            load_tasks(copy_with("group", lambda rows: rows[-1].update(group="train-video-001")))
        with self.assertRaisesRegex(ValueError, "expected one video"):
            load_tasks(copy_with("unexpected", lambda rows: rows[-1].update(image=rows[0]["image"])))
        with self.assertRaisesRegex(ValueError, "same prompt"):
            load_tasks(copy_with("unpaired", lambda rows: rows[-1].update(prompt="different prompt")))

        destination = copy_with("wrong-label", lambda rows: None)
        rows = read_jsonl(destination / "gold-test.jsonl")
        rows[-1]["value"] = rows[-2]["value"]
        write_jsonl(destination / "gold-test.jsonl", rows)
        with self.assertRaisesRegex(ValueError, "reversed video gold orders"):
            load_gold(destination, self.tasks)

    def test_family_selects_only_video_and_scoring_validates_full_gold_manifest(self):
        working = self.root / "inference"
        shutil.copytree(self.dataset, working)
        (working / "gold-test.jsonl").unlink()
        predictions = working / "dev-predictions.jsonl"
        expected = [self.gold[item_id] for item_id, item in self.tasks.items()
                    if item["family"] == "temporal" and item["split"] == "test"]

        def fake(prompt, path, kind):
            self.assertEqual(kind, "video")
            self.assertIn("central square", prompt)
            self.assertEqual(path.read_bytes()[4:8], b"ftyp")
            return answers.pop(0)

        answers = expected.copy()
        with patch("pg_eval.__main__._build_backend", return_value=fake), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main([
                "run", "--backend", "llava", "--family", "temporal", "--model", "mock",
                "--data", str(working), "--output", str(predictions),
            ]), 0)
        self.assertFalse(answers)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(main([
                "score", "--family", "temporal", "--data", str(self.dataset), "--predictions", str(predictions),
            ]), 0)
        self.assertEqual(json.loads(buffer.getvalue())["overall"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
