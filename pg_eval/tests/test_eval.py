import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pg_eval.__main__ import main
from pg_eval.compare import compare_models, item_panel
from pg_eval.fixtures import IMAGE_FAMILIES, make_fixtures, write_jsonl
from pg_eval.rubric import CRITERIA, review_report
from pg_eval.runner import evaluate
from pg_eval.verify import (
    check_answer, load_gold, load_predictions, load_tasks, read_jsonl, score_predictions, summarize,
)


class EvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.scratch.cleanup)
        cls.path = Path(cls.scratch.name)
        cls.dataset = cls.path / "data"
        cls.sizes = {"train": 5, "dev": 5, "test": 10}
        make_fixtures(cls.dataset, seed=913, split_sizes=cls.sizes)
        cls.tasks = load_tasks(cls.dataset, ("test",))
        cls.gold = load_gold(cls.dataset, cls.tasks, ("test",))
        cls.oracle = {item_id: {"id": item_id, "text": json.dumps(label, ensure_ascii=False) if isinstance(label, list) else str(label)}
                      for item_id, label in cls.gold.items()}

    def test_grouped_holdout_and_reproducibility(self):
        all_tasks = load_tasks(self.dataset)
        self.assertEqual(len(all_tasks), 40)
        self.assertEqual(len({task["sha256"] for task in all_tasks.values()}), 40)
        self.assertEqual(set(task["family"] for task in all_tasks.values()), set(IMAGE_FAMILIES))
        gold = load_gold(self.dataset, all_tasks)
        groups = {}
        for item_id, item in all_tasks.items():
            self.assertNotIn("value", item)
            groups.setdefault(item["group"], []).append((item["split"], item["prompt"], gold[item_id]))
        self.assertEqual(len(groups), 20)
        for before, after in groups.values():
            self.assertEqual(before[:2], after[:2])
            self.assertNotEqual(before[-1], after[-1])
        other = self.path / "same-seed"
        make_fixtures(other, seed=913, split_sizes=self.sizes)
        self.assertEqual(load_tasks(other), all_tasks)
        self.assertEqual(load_gold(other, all_tasks), gold)
        with self.assertRaises(FileExistsError):
            make_fixtures(other)

    def _bad_manifest(self, name, transform):
        import shutil

        copy = self.path / name
        shutil.copytree(self.dataset, copy)
        rows = read_jsonl(copy / "tasks-test.jsonl")
        transform(rows, copy)
        write_jsonl(copy / "tasks-test.jsonl", rows)
        return copy

    def test_reject_duplicate_paths_hashes_and_groups(self):
        def duplicate(rows, _):
            rows[1]["image"] = rows[0]["image"]
            rows[1]["sha256"] = rows[0]["sha256"]

        with self.assertRaisesRegex(ValueError, "duplicate image"):
            load_tasks(self._bad_manifest("duplicate", duplicate))

        def leak(rows, copy):
            rows[0]["group"] = read_jsonl(copy / "tasks-train.jsonl")[0]["group"]

        with self.assertRaisesRegex(ValueError, "overlaps"):
            load_tasks(self._bad_manifest("leak", leak))
        with self.assertRaisesRegex(ValueError, "must be relative"):
            load_tasks(self._bad_manifest("escape", lambda rows, _: rows[0].update(image="../outside.png")))
        with self.assertRaisesRegex(ValueError, "sha256 mismatch"):
            load_tasks(self._bad_manifest("digest", lambda rows, _: rows[0].update(sha256="1" * 64)))

    def test_split_gold_is_separate_and_complete(self):
        data = self._bad_manifest("missing-label", lambda *_: None)
        gold_path = data / "gold-test.jsonl"
        write_jsonl(gold_path, read_jsonl(gold_path)[1:])
        with self.assertRaisesRegex(ValueError, "Missing 1"):
            load_gold(data, load_tasks(data, ("test",)), ("test",))
        path = self.path / "duplicate-key.jsonl"
        path.write_text('{"id":"item-a","id":"item-b"}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            read_jsonl(path)

    def test_strict_parsing(self):
        self.assertEqual(check_answer("count", " 3\n", 3), ("correct", None))
        self.assertEqual(check_answer("count", "there are 3 or 4", 3), ("invalid", None))
        self.assertEqual(check_answer("count", "103", 3), ("invalid", None))
        self.assertEqual(check_answer("spatial", "LEFT", "left"), ("correct", None))
        self.assertEqual(check_answer("spatial", "left and right", "left"), ("invalid", None))
        self.assertEqual(check_answer("table", "999", 999), ("correct", None))
        self.assertEqual(check_answer("ocr", "深圳", "深圳"), ("correct", None))
        self.assertEqual(check_answer("ocr", "城市为深圳", "深圳"), ("wrong", None))
        self.assertEqual(check_answer("ocr", "CODE 01234", "01234"), ("invalid", None))
        self.assertEqual(check_answer("grounding", "[0,0,10,10]", [0, 0, 10, 20]), ("correct", 0.5))
        for value in ("[0,true,5,10]", "[0,0,NaN,1]", "[0,0,257,1]", "[9,0,2,9]", "[0,0,1.0,1]"):
            with self.subTest(value=value):
                self.assertEqual(check_answer("grounding", value, [0, 0, 10, 20]), ("invalid", None))

    def test_runs_and_missing_predictions_keep_denominator(self):
        item_ids = list(self.tasks)
        mixed = dict(self.oracle)
        mixed.pop(item_ids[0])
        mixed[item_ids[1]] = {"id": item_ids[1], "error": "RuntimeError"}
        mixed[item_ids[2]] = {"id": item_ids[2], "text": "unparseable"}
        report = summarize(self.tasks, score_predictions(self.tasks, self.gold, mixed))
        self.assertEqual(report["overall"]["accuracy"], 17 / 20)
        self.assertEqual(report["overall"]["verifier_coverage"], 17 / 20)
        self.assertEqual(report["overall"]["statuses"], dict(correct=17, wrong=0, invalid=1, missing=1, error=1))
        self.assertEqual(report["all_siblings_correct"], dict(groups=10, rate=0.8))

    def test_missing_timing_directory_does_not_reserve_other_outputs(self):
        output = self.path / "retry.jsonl"
        report = self.path / "retry-runtime.json"
        timings = self.path / "retry-timing" / "rows.jsonl"
        argv = ["run", "--backend", "llava", "--model", "mock", "--data", str(self.dataset),
                "--output", str(output), "--timings", str(timings), "--runtime-report", str(report)]

        def fake(prompt, path, kind):
            return "left"

        fake.runtime_report = {"kind": "fixture"}
        with patch("pg_eval.__main__._build_backend", return_value=fake) as build:
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(argv), 2)
            self.assertFalse(output.exists())
            self.assertFalse(report.exists())
            build.assert_not_called()

            timings.parent.mkdir()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(argv), 0)
            self.assertEqual(json.loads(report.read_text()), fake.runtime_report)
            self.assertEqual(len(read_jsonl(timings)), len(self.tasks))
            self.assertEqual(set(load_predictions(output, self.tasks)), set(self.tasks))

    def test_runner_does_not_read_gold_and_sanitizes_errors(self):
        data = self._bad_manifest("runner", lambda *_: None)
        (data / "gold-test.jsonl").unlink()
        count = 0
        output = self.path / "predictions.jsonl"
        timings = self.path / "timings.jsonl"

        def fake(prompt, path, kind):
            nonlocal count
            count += 1
            self.assertEqual(kind, "image")
            self.assertTrue(prompt and path.read_bytes().startswith(b"\x89PNG"))
            if count == 1:
                raise ValueError("private backend context")
            return "left"

        with patch("pg_eval.__main__._build_backend", return_value=fake), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["run", "--backend", "qwen", "--data", str(data), "--model", "mock",
                                   "--output", str(output), "--timings", str(timings)]), 1)
        self.assertEqual(count, 20)
        rows = load_predictions(output, self.tasks)
        self.assertIn({"error": "ValueError", "id": next(iter(rows))}, rows.values())
        self.assertNotIn("private backend context", output.read_text())
        timing_rows = read_jsonl(timings)
        self.assertEqual({row["id"] for row in timing_rows}, set(rows) - {next(iter(rows))})
        self.assertTrue(all(row["latency_ms"] > 0 for row in timing_rows))
        with self.assertRaises(FileExistsError):
            evaluate(data, self.tasks, output, fake)

    def test_qwen_only_scores_complete_answers_from_the_requested_model(self):
        output = self.path / "qwen-predictions.jsonl"
        timings = self.path / "qwen-timings.jsonl"
        ids = list(self.tasks)
        # Every answer would score as correct if the runner ignored response metadata.
        responses = [
            {"model": "mock", "choices": [{
                "message": {"content": self.oracle[ident]["text"]}, "finish_reason": "stop",
            }]}
            for ident in ids
        ]
        responses[0]["model"] = "other"
        del responses[1]["model"]
        responses[2]["choices"][0]["finish_reason"] = "length"
        del responses[3]["choices"][0]["finish_reason"]
        with patch("pg_qwenvl.client.Client._request", side_effect=responses), contextlib.redirect_stdout(io.StringIO()):
            status = main(["run", "--backend", "qwen", "--model", "mock", "--data", str(self.dataset),
                           "--output", str(output), "--timings", str(timings)])
        self.assertEqual(status, 1)
        rows = load_predictions(output, self.tasks)
        outcomes = score_predictions(self.tasks, self.gold, rows)
        self.assertEqual([outcomes[i]["status"] for i in ids], ["error"] * 4 + ["correct"] * (len(ids) - 4))
        self.assertEqual([row["id"] for row in read_jsonl(timings)], ids[4:])

    def test_unencodable_prediction_is_isolated_before_writing_timings(self):
        output = self.path / "encoding-predictions.jsonl"
        timings = self.path / "encoding-timings.jsonl"
        first, second = list(self.tasks)[:2]
        tasks = {key: self.tasks[key] for key in (first, second)}
        replies = iter(["\ud800", "深圳"])
        counts, status = evaluate(self.dataset, tasks, output, lambda *_: next(replies), timings)
        self.assertEqual((counts, status), ({"outputs": 1, "runtime_errors": 1}, 1))
        self.assertEqual(read_jsonl(output), [
            {"id": first, "error": "UnicodeEncodeError"},
            {"id": second, "text": "深圳"},
        ])
        self.assertEqual([row["id"] for row in read_jsonl(timings)], [second])

    def test_cluster_paired_comparison(self):
        best = score_predictions(self.tasks, self.gold, self.oracle)
        empty = score_predictions(self.tasks, self.gold, {})
        report = compare_models(self.tasks, empty, best, resamples=100, seed=99)["overall"]
        self.assertEqual(report["candidate_only"], 20)
        self.assertEqual(report["accuracy_delta"], 1.0)
        self.assertEqual(report["bootstrap_95_ci"], [1.0, 1.0])
        self.assertEqual(report["cluster_sign_permutation_p_two_sided"], 2 / 2**10)
        same = compare_models(self.tasks, best, best, resamples=100)["overall"]
        self.assertEqual(same["accuracy_delta"], 0)
        self.assertEqual(same["cluster_sign_permutation_p_two_sided"], 1)
        self.assertEqual(item_panel(self.tasks, [empty, best])[0]["fraction_correct"], 0.5)
        self.assertIsNone(item_panel(self.tasks, [empty, best])[0]["point_biserial_leave_group_out"])
        self.assertAlmostEqual(
            item_panel(self.tasks, [empty, best, empty, best])[0]["point_biserial_leave_group_out"], 1
        )

    def test_review_family_filters_a_validated_split(self):
        path = self.path / "all-reviews.jsonl"
        ids = [key for key, task in self.tasks.items() if task["family"] == "ocr"]
        other = next(key for key in self.tasks if key not in ids)
        rows = [
            dict(id=item_id, rater=rater, kind="human", criteria=dict.fromkeys(CRITERIA, True), reason="")
            for item_id, rater in ((ids[0], "a"), (ids[0], "b"), (other, "a"), (other, "c"))
        ]
        argv = ["review", "--data", str(self.dataset), "--reviews", str(path),
                "--rater-a", "a", "--rater-b", "b", "--family", "ocr"]
        write_jsonl(path, rows)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(argv), 0)
        report = json.loads(output.getvalue())
        self.assertEqual(set(report["by_rater"]), {"a", "b"})
        self.assertEqual(report["by_rater"]["a"]["review_coverage"], 1 / len(ids))
        self.assertEqual(report["acceptance_agreement"]["paired"], 1)

        for extra, error in (
            (rows[-1], "Duplicate review"),
            (dict(rows[-1], id="not-in-this-split"), "Unknown reviewed task"),
            (dict(rows[-1], rater="d", criteria={}), "Invalid criteria"),
        ):
            write_jsonl(path, rows + [extra])
            with self.subTest(error=error), contextlib.redirect_stderr(io.StringIO()) as stderr:
                self.assertEqual(main(argv), 2)
                self.assertIn(error, stderr.getvalue())

        write_jsonl(path, [rows[0], dict(rows[-1], rater="b")])
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            self.assertEqual(main(argv), 2)
            self.assertIn("Both raters", stderr.getvalue())

    def test_review_acceptance_and_agreement(self):
        ids = list(self.tasks)
        rows = []
        for i, item_id in enumerate(ids[:4]):
            for reviewer, kind, fail in (("a", "human", i >= 2), ("b", "judge", i == 3)):
                criteria = dict.fromkeys(CRITERIA, True)
                criteria["verifiable"] = not fail
                rows.append(dict(id=item_id, rater=reviewer, kind=kind, criteria=criteria, reason="ambiguous" if fail else ""))
        report = review_report(self.tasks, rows, "a", "b")
        self.assertEqual(report["by_rater"]["a"]["accept_rate"], 0.5)
        self.assertEqual(report["by_rater"]["b"]["review_coverage"], 0.2)
        self.assertEqual(report["acceptance_agreement"]["observed"], 0.75)
        self.assertEqual(report["acceptance_agreement"]["kappa"], 0.5)
        self.assertIsNone(report["by_criterion_agreement"]["clarity"]["kappa"])
        invalid = [{**row, "reason": ""} for row in rows]
        with self.assertRaisesRegex(ValueError, "requires reason"):
            review_report(self.tasks, invalid, "a", "b")


if __name__ == "__main__":
    unittest.main()
