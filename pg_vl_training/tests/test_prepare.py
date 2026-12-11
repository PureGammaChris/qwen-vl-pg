import hashlib
import io
import json
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest

from pg_eval.fixtures import make_fixtures
from pg_eval.verify import check_answer, load_gold, load_tasks

import pg_vl_training.tests.test_training as tiny_fixture
from pg_vl_training.__main__ import main as train_main
from pg_vl_training.data import audit
from pg_vl_training.prepare import _answer, main, prepare


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def write_lines(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def _publish_reviewed(source, root):
    from pg_dataset.release import build_release

    tasks = load_tasks(source)
    gold = load_gold(source, tasks)
    reviewed = []
    for key, row in tasks.items():
        reviewed.append({
            **{name: row[name] for name in ("schema", "id", "group", "family", "difficulty", "prompt", "split")},
            "media": {"path": row["image"], "sha256": row["sha256"]}, "answer": gold[key],
            "source": {"collection": "smoke", "record": row["group"], "license": "CC-BY-4.0",
                       "uri": "urn:puregamma:synthetic", "classification": "public", "distribution": "internal"},
            "review": {"review_id": "test-001", "rights_confirmed": True, "privacy_reviewed": True,
                       "label_verified": True, "approved_for_model_use": True},
            "leakage_keys": [f"source:{row['group']}"],
        })
    feed = root / "reviewed.jsonl"
    write_lines(feed, reviewed)
    released = root / "released"
    receipt = build_release(feed, source, released)
    public, private = released / "model_input", released / "private"
    return public, private, receipt


class ImportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "source"
        make_fixtures(self.source, split_sizes={"train": 5, "dev": 5, "test": 5})

    def test_train_only_does_not_require_other_reference_files(self):
        (self.source / "gold-dev.jsonl").unlink()
        (self.source / "gold-test.jsonl").unlink()
        out = self.root / "sft"
        with redirect_stdout(io.StringIO()) as stdout:
            status = main(["--data", str(self.source), "--output", str(out)])
        self.assertEqual(status, 0)
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["dataset"]["rows_by_split"], {"train": 10})
        self.assertEqual(result["selection"]["excluded_rows_by_split"], {"train": 0, "dev": 10, "test": 10})
        self.assertFalse(result["selection"]["test_gold_opened"])
        self.assertEqual(len(list((out / "media").glob("*.png"))), 10)
        self.assertTrue(all(row["split"] == "train" for row in read_lines(out / "lineage.jsonl")))
        self.assertFalse(list(out.glob("gold-*")))

    def test_dev_import_is_reproducible_and_round_trips_typed_verifiers(self):
        for name in ("tasks-train.jsonl", "gold-train.jsonl"):
            path = self.source / name
            rows = read_lines(path)
            for row in rows:
                row["id"] += ".approved"
                if "group" in row:
                    row["group"] += ".template"
            write_lines(path, list(reversed(rows)))
        tasks = load_tasks(self.source, splits=("train", "dev"))
        gold = load_gold(self.source, tasks, splits=("train", "dev"))
        (self.source / "gold-test.jsonl").unlink()
        out = self.root / "sft"
        options = {"include_dev": True, "families": ("table", "grounding", "ocr")}
        result = prepare(self.source, out, **options)
        again = prepare(self.source, self.root / "sft2", **options)
        self.assertEqual(result, again)
        self.assertEqual(result["dataset"]["rows_by_split"], {"train": 6, "dev": 6})
        rows = {row.id: row for row in audit(out / "manifest.jsonl", out)[0]}
        groups = {}
        for lineage in read_lines(out / "lineage.jsonl"):
            row, task = rows[lineage["sft_id"]], tasks[lineage["source_id"]]
            self.assertEqual(row.prompt, task["prompt"])
            self.assertEqual(row.group_id, groups.setdefault(task["group"], row.group_id))
            self.assertEqual(check_answer(task["family"], row.response, gold[task["id"]])[0], "correct")
            self.assertEqual(hashlib.sha256((out / row.image).read_bytes()).hexdigest(), task["sha256"])
            if task["family"] == "grounding":
                self.assertEqual(json.loads(row.response), gold[task["id"]])

    def test_detached_release_binds_labels_without_opening_unselected_references(self):
        public, private, receipt = _publish_reviewed(self.source, self.root)
        for file in ("gold-test.jsonl", "gold-dev.jsonl", "audit.json", "provenance.jsonl"):
            (private / file).unlink()
        out = self.root / "detached-export"
        report = prepare(public, out, references=private)
        self.assertEqual(report["source"]["release_id"], receipt["release_id"])
        self.assertEqual(report["dataset"]["rows_by_split"], {"train": 10})

        train_gold = private / "gold-train.jsonl"
        contents = read_lines(train_gold)
        contents[0]["value"] = 0 if contents[0]["value"] != 0 else 1
        write_lines(train_gold, contents)
        missing = self.root / "invalid-export"
        with self.assertRaisesRegex(ValueError, "receipt checksum mismatch for gold-train"):
            prepare(public, missing, references=private)
        self.assertFalse(missing.exists())

    def test_cross_split_pixel_duplicate_with_different_encoded_hash_is_rejected(self):
        from PIL import Image, PngImagePlugin

        initial = read_lines(self.source / "tasks-train.jsonl")[0]
        path = self.source / "tasks-test.jsonl"
        rows = read_lines(path)
        victim = rows[0]
        annotation = PngImagePlugin.PngInfo()
        annotation.add_text("different-encoding", "pixel-identical")
        with Image.open(self.source / initial["image"]) as image:
            image.save(self.source / victim["image"], pnginfo=annotation)
        victim["sha256"] = hashlib.sha256((self.source / victim["image"]).read_bytes()).hexdigest()
        self.assertNotEqual(victim["sha256"], initial["sha256"])
        write_lines(path, rows)
        load_tasks(self.source)  # Raw encoded hashes cannot catch this exact pixel duplication.
        target = self.root / "sft"
        with self.assertRaisesRegex(ValueError, "same decoded image occurs across"):
            prepare(self.source, target)
        self.assertFalse(target.exists())

    def test_source_ocr_label_characters_are_preserved(self):
        self.assertEqual(_answer({"family": "ocr", "id": "x"}, "北京市"), "北京市")
        self.assertEqual(_answer({"family": "ocr", "id": "y"}, "00123"), "00123")

    def test_incomplete_development_split_errors_without_publishing_partial_data(self):
        (self.source / "gold-dev.jsonl").unlink()
        out = self.root / "sft"
        with self.assertRaises(FileNotFoundError):
            prepare(self.source, out, include_dev=True)
        self.assertFalse(out.exists())


@unittest.skipUnless(os.environ.get("PG_VL_TINY_TRAIN") == "1", "requires pinned Qwen3-VL dependencies")
class ImportTrainIntegrationTests(tiny_fixture.DatasetFixture):
    def test_verified_structured_import_drives_tiny_cpu_training_and_eval(self):
        import torch
        from tokenizers.pre_tokenizers import Whitespace

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        source = self.root / "source"
        font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
        font_options = {"cjk_font": font, "font_index": 2} if font.is_file() else {}
        make_fixtures(source, split_sizes={"train": 5, "dev": 5, "test": 5}, **font_options)
        public, private, release = _publish_reviewed(source, self.root)
        (private / "gold-test.jsonl").unlink()
        output, adapter, comparison = (self.root / name for name in ("sft", "adapter", "pair"))
        receipt = prepare(public, output, references=private, families=("ocr", "table", "grounding"), include_dev=True)
        self.assertEqual(receipt["source"]["release_id"], release["release_id"])
        manifest = output / "manifest.jsonl"
        sft_rows = read_lines(manifest)
        if font_options:
            self.assertTrue(any(any("\u4e00" <= char <= "\u9fff" for char in row["response"]) for row in sft_rows))
        extra_tokens = tuple(sorted({token for row in sft_rows
                                     for token, _ in Whitespace().pre_tokenize_str(row["response"])}))
        model = tiny_fixture.TinyQwenTests._checkpoint(self, extra_vocabulary=extra_tokens)

        common = ["--model", str(model), "--manifest", str(manifest), "--image-root", str(output),
                  "--device", "cpu", "--dtype", "float32"]
        examples = [
            ["train", *common, "--output", str(adapter), "--base-id", "local-qwen3-vl", "--max-tokens", "96",
             "--max-image-tokens", "8", "--accumulate", "6", "--max-steps", "1", "--rank", "2"],
            ["evaluate", *common, "--adapter", str(adapter), "--split", "dev", "--output", str(comparison),
             "--max-new-tokens", "3"],
        ]
        for args in examples:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
                status = train_main(args)
            self.assertEqual(status, 0, stderr.getvalue())

        training = json.loads((adapter / "training_report.json").read_text())
        evaluated = json.loads((comparison / "evaluation_report.json").read_text())
        self.assertEqual(training["dataset"], receipt["dataset"])
        self.assertEqual(evaluated["dataset"], receipt["dataset"])
        self.assertEqual(training["epochs"][0]["train_rows_seen"], 6)
        self.assertEqual(evaluated["results"]["adapter"]["rows"], 6)
        self.assertAlmostEqual(training["epochs"][0]["dev_response_nll"],
                               evaluated["results"]["adapter"]["response_nll_per_token"], places=6)


if __name__ == "__main__":
    unittest.main()
