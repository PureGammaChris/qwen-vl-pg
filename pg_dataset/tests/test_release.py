import contextlib
import io
import json
import shutil
import struct
import tempfile
import unittest
import zlib
from importlib.util import find_spec
from pathlib import Path

from pg_dataset.__main__ import main
from pg_dataset.media import digest_bytes
from pg_dataset.partition import partition
from pg_dataset.release import assemble_scoring, build_release, verify_release_inputs
from pg_eval.fixtures import _png_chunk, make_fixtures, write_jsonl
from pg_eval.verify import load_gold, load_tasks, read_jsonl


def _record(source, task, answer):
    media = {name: task.get(name) for name in ("image", "video") if task.get(name)}
    return {
        **{name: task[name] for name in ("schema", "id", "group", "family", "difficulty", "prompt")},
        "media": {"path": next(iter(media.values())), "sha256": task["sha256"]},
        "answer": answer,
        "source": {
            "collection": "curator-fixture", "record": source,
            "license": "CC-BY-4.0", "uri": "urn:pg-dataset:synthetic-test",
            "classification": "public", "distribution": "internal",
        },
        "review": {
            "review_id": "QA-001", "rights_confirmed": True,
            "privacy_reviewed": True, "label_verified": True, "approved_for_model_use": True,
        },
        "leakage_keys": [f"manual:{source}"],
    }


class ReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        holder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(holder.cleanup)
        cls.root = Path(holder.name)
        cls.media_root = cls.root / "synthetic"
        make_fixtures(cls.media_root, seed=99, split_sizes={"train": 5, "dev": 5, "test": 5})
        tasks = load_tasks(cls.media_root)
        labels = load_gold(cls.media_root, tasks)
        cls.tasks = [_record(item["group"], item, labels[item_id]) for item_id, item in tasks.items()]

    def _manifest(self, destination, records):
        path = self.root / f"{destination}.jsonl"
        write_jsonl(path, records)
        return path

    def test_separated_release_scored_by_native_evaluator(self):
        manifest = self._manifest("reviewed", self.tasks)
        out, assembled = self.root / "release", self.root / "assembled"
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main(["build", "--manifest", str(manifest), "--media-root", str(self.media_root),
                                   "--output", str(out), "--weights", "2", "1", "1",
                                   "--allow-license", "CC-BY-4.0"]), 0)
        public = out / "model_input"
        private = out / "private"
        self.assertEqual(set(path.name for path in public.iterdir()), {"assets", "tasks-train.jsonl", "tasks-dev.jsonl", "tasks-test.jsonl"})
        self.assertEqual(set(json.loads(stdout.getvalue())["splits"]), {"train", "dev", "test"})
        self.assertTrue(all("answer" not in item and "review" not in item and "source" not in item for item in load_tasks(public).values()))
        self.assertFalse(list(public.rglob("gold-*.jsonl")))
        with self.assertRaises(FileNotFoundError):
            load_gold(public, load_tasks(public))
        receipt = assemble_scoring(public, private, assembled)
        self.assertEqual(len(load_gold(assembled, load_tasks(assembled))), len(self.tasks))
        self.assertEqual(receipt["release_id"], json.loads(stdout.getvalue())["release_id"])
        self.assertFalse((assembled / "audit.json").exists())
        self.assertFalse((assembled / "provenance.jsonl").exists())
        audit = json.loads((private / "audit.json").read_text())
        self.assertEqual(audit["distribution"], "internal")
        self.assertEqual(len(read_jsonl(private / "provenance.jsonl")), len(self.tasks))
        with self.assertRaises(FileExistsError):
            assemble_scoring(public, private, assembled)

    def test_split_determinism_across_input_order_and_explicit_groups(self):
        row = self.tasks[0]
        records = [{**item, "split": "test"} if item["id"] == row["id"] else item for item in self.tasks]
        first, second = self.root / "first", self.root / "second"
        for release, source in ((first, records), (second, records[::-1])):
            build_release(self._manifest(release.name, source), self.media_root, release, seed="fixed", weights=(2, 1, 1))
        a, b = load_tasks(first / "model_input"), load_tasks(second / "model_input")
        self.assertEqual(a, b)
        self.assertTrue(all(item["split"] == "test" for item in a.values() if item["group"] == row["group"]))
        self.assertEqual({item["split"] for item in a.values()}, {"train", "dev", "test"})

    def test_conflicting_source_lineage_rejects_release(self):
        first, other = self.tasks[0], self.tasks[2]
        rows = [
            {**first, "split": "train"},
            {**other, "split": "test", "source": {**other["source"], "record": first["source"]["record"]}},
        ]
        manifest = self._manifest("lineage-conflict", rows)
        output = self.root / "must-not-publish"
        with self.assertRaisesRegex(ValueError, "linked groups have conflicting"):
            build_release(manifest, self.media_root, output)
        self.assertFalse(output.exists())

    def test_rights_checksum_and_duplicates_are_hard_errors(self):
        first, second = self.tasks[:2]
        attempts = [
            ("permission", [{**first, "review": {**first["review"], "approved_for_model_use": False}}], "unresolved rights"),
            ("checksum", [{**first, "media": {**first["media"], "sha256": "0" * 64}}], "checksum mismatch"),
            ("duplicates", [first, {**second, "media": first["media"]}], "exact duplicate"),
            ("traversal", [{**first, "media": {**first["media"], "path": "../outside.png"}}], "root-relative"),
        ]
        for slug, rows, error in attempts:
            with self.subTest(slug=slug):
                output = self.root / f"invalid-{slug}"
                with self.assertRaisesRegex(ValueError, error):
                    build_release(self._manifest(slug, rows), self.media_root, output)
                self.assertFalse(output.exists())

    def test_tampering_with_detached_references_does_not_publish_scoring_root(self):
        folder = self.root / "tampers"
        release = build_release(self._manifest("tampers", self.tasks), self.media_root, folder)
        self.assertEqual(len(release["release_id"]), 64)
        private = folder / "private"
        (private / "gold-test.jsonl").write_text('{"id":"edited","value":2}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "receipt checksum mismatch"):
            assemble_scoring(folder / "model_input", private, self.root / "mismatched")
        self.assertFalse((self.root / "mismatched").exists())

    def test_selected_receipt_verification_never_needs_heldout_labels(self):
        destination = self.root / "train-only-release"
        release = build_release(self._manifest("train-only-inputs", self.tasks), self.media_root, destination)
        reference, public = destination / "private", destination / "model_input"
        for filename in ("gold-dev.jsonl", "gold-test.jsonl", "provenance.jsonl", "audit.json"):
            (reference / filename).unlink()
        self.assertEqual(verify_release_inputs(public, reference), release["release_id"])
        with self.assertRaises(FileNotFoundError):
            verify_release_inputs(public, reference, gold_splits=("test",))
        (public / "tasks-test.jsonl").write_text("\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "receipt checksum mismatch for tasks-test"):
            verify_release_inputs(public, reference)

    @unittest.skipUnless(find_spec("PIL"), "Pillow is required for perceptual matching")
    def test_dhash_merges_recoded_images_across_source_groups(self):
        data_root = self.root / "pixels"
        data_root.mkdir()
        rgb = bytes(channel for y in range(256) for x in range(256) for channel in ((x+y) % 255, y, x))
        raw = b"".join(b"\x00" + rgb[offset : offset + 768] for offset in range(0, len(rgb), 768))
        ihdr = _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 256, 256, 8, 2, 0, 0, 0))
        base = b"\x89PNG\r\n\x1a\n" + ihdr
        records = []
        for index, (level, split) in enumerate(((1, "train"), (9, "test"))):
            data = base + _png_chunk(b"IDAT", zlib.compress(raw, level)) + _png_chunk(b"IEND", b"")
            name = f"asset-{index}.png"
            (data_root / name).write_bytes(data)
            row = {
                **self.tasks[index * 2], "split": split,
                "media": {"path": name, "sha256": digest_bytes(data)},
            }
            records.append(row)
        curated = self._manifest("perceptual", records)
        release = self.root / "pixel-split"
        build_release(curated, data_root, release)
        with self.assertRaisesRegex(ValueError, "linked groups have conflicting"):
            build_release(curated, data_root, self.root / "pixel-guarded", near_duplicate_distance=0)
        records[1].pop("split")
        guarded = self.root / "pixel-grouped"
        build_release(self._manifest("pixel-unpinned", records), data_root, guarded, near_duplicate_distance=0)
        self.assertEqual({item["split"] for item in load_tasks(guarded / "model_input").values()}, {"train"})
        audit = json.loads((guarded / "private/audit.json").read_text())
        self.assertEqual(audit["links"]["image_similarity_merges"], 1)

    @unittest.skipUnless(shutil.which("ffmpeg"), "local FFmpeg is required for test video generation")
    def test_video_pair_is_validated_and_scored_without_schema_changes(self):
        media = self.root / "video"
        make_fixtures(media, seed=90, split_sizes={"train": 1, "dev": 1, "test": 1},
                      include_video=True, video_groups_per_split=1)
        tasks = load_tasks(media)
        gold = load_gold(media, tasks)
        rows = [
            _record(item["group"], item, gold[item_id])
            for item_id, item in tasks.items() if item["family"] == "temporal"
        ]
        output = self.root / "video-release"
        build_release(self._manifest("temporal", rows), media, output, verify_decode=True)
        score_dir = self.root / "video-scoring"
        assemble_scoring(output / "model_input", output / "private", score_dir)
        produced = load_tasks(score_dir)
        self.assertEqual(len(produced), 6)
        self.assertEqual({item["family"] for item in produced.values()}, {"temporal"})
        self.assertEqual(len(load_gold(score_dir, produced)), 6)

    def test_split_component_transitive_media_links(self):
        rows = [
            {"id": name, "group": name, "family": "ocr", "difficulty": "easy",
             "leakage_keys": keys, "split": explicit}
            for name, keys, explicit in (
                ("a", ["same-doc"], "dev"), ("b", ["same-doc"], None), ("c", ["other-doc"], None),
            )
        ]
        result, stats = partition(rows, {"b": 0, "c": 7}, seed="sample", weights=(2, 1, 1), near_duplicate_distance=3)
        self.assertEqual(result, dict(a="dev", b="dev", c="dev"))
        self.assertEqual(stats["components"], 1)


if __name__ == "__main__":
    unittest.main()
