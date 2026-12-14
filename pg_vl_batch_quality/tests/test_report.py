"""Offline checks using the real batch exporter and synthetic reference data."""

import base64
import hashlib
import io
import json
import shutil
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from pg_eval.fixtures import make_fixtures, write_jsonl
from pg_eval.verify import load_gold, load_tasks, read_jsonl
from pg_qwenvl.deepseek import WEIGHTS
from pg_vl_batch import state
from pg_vl_batch.manifest import load
from pg_vl_batch.runner import run

from pg_vl_batch_quality.__main__ import main
from pg_vl_batch_quality.report import prepare, report

TIMESTAMP = "2026-12-11T08:50:00.000+00:00"


def _synthetic_reference_rows(data, manifest, *, split="dev", model="fixture"):
    tasks = load_tasks(data, (split,))
    gold = load_gold(data, tasks, (split,))
    jobs, source = load(manifest)
    results = []
    for ordinal, job in enumerate(jobs):
        target = gold[job.id]
        text = target if isinstance(target, str) else json.dumps(target)
        timing = 15 + ordinal if job.modalities == ["image"] else 80 + ordinal
        results.append({
            "version": 1, "id": job.id, "ordinal": ordinal, "modalities": job.modalities,
            "status": "succeeded", "attempts": 1, "model": model,
            "request_sha256": job.sha256, "manifest_sha256": source,
            "completed_at": TIMESTAMP, "error": None,
            "result": {"text": text, "model": model, "latency_ms": timing, "finish_reason": "stop", "usage": {}},
        })
    return results


class QwenBatchQualityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lifecycle = tempfile.TemporaryDirectory()
        cls.addClassCleanup(lifecycle.cleanup)
        cls.data = Path(lifecycle.name) / "data"
        make_fixtures(cls.data, seed=55)

    def setUp(self):
        lifecycle = tempfile.TemporaryDirectory()
        self.addCleanup(lifecycle.cleanup)
        self.root = Path(lifecycle.name)
        self.manifest = self.root / "manifest.jsonl"
        self.baseline = self.root / "baseline.jsonl"
        self.candidate = self.root / "candidate.jsonl"
        prepare(self.data, self.manifest, split="dev")
        self.rows = _synthetic_reference_rows(self.data, self.manifest)

    def _score(self, **kwargs):
        return report(self.data, self.manifest, self.candidate, split="dev", resamples=100, **kwargs)

    def test_prepare_never_reads_gold_and_preserves_asset_identity(self):
        target = self.root / "ocr.jsonl"
        with patch("pg_vl_batch_quality.report.load_gold", side_effect=AssertionError("opened holdout answers")):
            result = prepare(self.data, target, split="dev", family="ocr", max_tokens=32)
        tasks = load_tasks(self.data, ("dev",))
        jobs, digest = load(target)
        self.assertEqual(result["manifest_sha256"], digest)
        self.assertGreater(len(jobs), 1)
        for job in jobs:
            task = tasks[job.id]
            self.assertEqual(task["family"], "ocr")
            self.assertEqual(job.max_tokens, 32)
            self.assertEqual(job.prompt, task["prompt"])
            self.assertEqual(job.media[0].sha256, task["sha256"])
        self.assertEqual(target.stat().st_mode & 0o077, 0)
        content = target.read_bytes()
        with self.assertRaises(FileExistsError):
            prepare(self.data, target, split="dev")
        self.assertEqual(target.read_bytes(), content)

    def test_real_state_export_scores_exactly_and_reports_its_bytes(self):
        jobs, manifest_sha = load(self.manifest)
        with state.layout(self.root / "job", write=True) as connection:
            state.init(connection, {"version": 1, "model": "fixture", "manifest_sha256": manifest_sha}, jobs)
            for row in self.rows:
                state.reserve(connection, row["id"], 1)
                state.settle(connection, row["id"], 1, result=row["result"], error=None, retry=False)
            self.assertEqual(state.export(connection, self.candidate), len(jobs))
        result = self._score()
        self.assertEqual(result["candidate"]["quality"]["overall"]["accuracy"], 1)
        self.assertEqual(result["candidate"]["operation"]["stop_completion_rate"], 1)
        self.assertEqual(result["candidate"]["export"]["sha256"], hashlib.sha256(self.candidate.read_bytes()).hexdigest())
        self.assertEqual(result["candidate"]["operation"]["attempts"], len(jobs))
        self.assertEqual(result["candidate"]["by_modality"]["image"]["operation"]["successful_stop_latency"]["p50_ms"],
                         15 + (len(jobs) - 1) // 2)
        self.assertIsNone(result["gate"]["passed"])
        self.assertNotIn("text", result["candidate"]["export"])

    def test_partial_export_and_nonstop_answers_cannot_pass_paired_latency_gate(self):
        write_jsonl(self.baseline, self.rows)
        candidate = self.rows[1:]
        # This answer would score correctly if the finish reason were ignored.
        candidate[0]["result"]["finish_reason"] = "length"
        candidate[1].update(status="failed", result=None, attempts=2,
                            error={"code": "http_status", "http_status": 429, "retryable": True})
        write_jsonl(self.candidate, candidate)
        result = self._score(baseline=self.baseline, max_p95_ratio=100, min_stop_rate=1.0)
        self.assertFalse(result["gate"]["passed"])
        self.assertEqual(result["candidate"]["quality"]["overall"]["statuses"]["missing"], 1)
        self.assertEqual(result["candidate"]["quality"]["overall"]["statuses"]["error"], 2)
        stats = result["candidate"]["operation"]
        self.assertEqual(stats["latest_error_codes"], {"http_status": 1, "non_stop_completion": 1})
        self.assertEqual(stats["jobs_with_multiple_attempts"], 1)
        self.assertEqual(result["paired"]["latency"]["matched_stop_completions"], len(self.rows) - 3)
        self.assertEqual(result["paired"]["overall"]["baseline_only"], 3)
        self.assertEqual(result["paired"]["latency"]["p95_ratio"], 1)

    def test_corrupt_request_binding_is_rejected(self):
        for field, value in (
            ("request_sha256", "0" * 64), ("manifest_sha256", "1" * 64),
            ("ordinal", 9999), ("modalities", ["video"]), ("id", "unknown"),
        ):
            with self.subTest(field=field):
                write_jsonl(self.candidate, [{**self.rows[0], field: value}, *self.rows[1:]])
                with self.assertRaisesRegex(ValueError, "batch export"):
                    self._score()

    def test_expected_model_ids_reject_swapped_or_empty_exports(self):
        write_jsonl(self.baseline, self.rows)
        write_jsonl(self.candidate, _synthetic_reference_rows(self.data, self.manifest, model=WEIGHTS))
        options = dict(baseline=self.baseline, expect_candidate_model=WEIGHTS, expect_baseline_model="fixture")
        result = self._score(**options)
        self.assertEqual(result["candidate"]["export"]["model"], WEIGHTS)
        with self.assertRaisesRegex(ValueError, "candidate export"):
            self._score(**(options | {"expect_candidate_model": "fixture"}))
        with self.assertRaisesRegex(ValueError, "baseline export"):
            self._score(**(options | {"expect_baseline_model": WEIGHTS}))
        with self.assertRaisesRegex(ValueError, "requires --baseline"):
            self._score(expect_baseline_model="fixture")
        self.candidate.write_text("")
        with self.assertRaisesRegex(ValueError, "candidate export"):
            self._score(**options)

    def test_manifest_rejects_altered_prompt_and_asset_binding(self):
        for field in ("prompt", "asset"):
            with self.subTest(field=field):
                varied = read_jsonl(self.manifest)
                if field == "prompt":
                    varied[0]["prompt"] += " Altered prompt."
                else:
                    varied[0]["media"][0]["sha256"] = "4" * 64
                target = self.root / f"{field}.jsonl"
                write_jsonl(target, varied)
                write_jsonl(self.candidate, self.rows)
                with self.assertRaisesRegex(ValueError, "differs from the evaluation task"):
                    report(self.data, target, self.candidate, split="dev")

    def test_duplicate_records_and_nonfinite_or_boolean_timings_are_rejected(self):
        write_jsonl(self.candidate, [self.rows[0], self.rows[0]])
        with self.assertRaisesRegex(ValueError, "duplicate task ID"):
            self._score()
        self.rows[0]["result"]["latency_ms"] = True
        write_jsonl(self.candidate, self.rows)
        with self.assertRaisesRegex(ValueError, "invalid response telemetry"):
            self._score()
        self.rows[0]["result"]["latency_ms"] = 1257
        write_jsonl(self.candidate, self.rows)
        content = self.candidate.read_bytes().replace(b"1257", b"1e999", 1)
        self.candidate.write_bytes(content)
        with self.assertRaisesRegex(ValueError, "nonfinite JSON number"):
            self._score()

    def test_paired_latency_undefined_for_zero_baseline(self):
        write_jsonl(self.candidate, self.rows)
        for row in self.rows:
            row["result"]["latency_ms"] = 0.0
        write_jsonl(self.baseline, self.rows)
        result = self._score(baseline=self.baseline, max_p95_ratio=2.0)
        self.assertFalse(result["gate"]["passed"])
        self.assertIsNone(result["paired"]["latency"]["p95_ratio"])

    def _timed(self, elapsed, parallel=2):
        rows = json.loads(json.dumps(self.rows))
        start = datetime.fromisoformat(TIMESTAMP) - timedelta(milliseconds=elapsed)
        for row in rows:
            row.update(version=2, timing={
                "started_at": start.isoformat(), "interrupted": False,
                "policy": {"parallel": parallel, "max_attempts": 2, "request_timeout": 20},
            })
        return rows

    def test_timed_paired_report_tracks_regressions_and_tail(self):
        write_jsonl(self.baseline, self._timed(200))
        rows = self._timed(100)
        write_jsonl(self.candidate, rows[::-1])
        paired = self._score(baseline=self.baseline)["paired"]["end_to_end"]
        self.assertTrue(paired["pareto_improvement"])
        self.assertEqual(paired["p95_ratio"], 0.5)
        self.assertEqual(paired["paired_delta"]["p50_ms"], -100)
        rows[0]["result"]["text"] = "wrong"
        rows[1]["timing"] = self._timed(500)[1]["timing"]
        write_jsonl(self.candidate, rows)
        paired = self._score(baseline=self.baseline)["paired"]["end_to_end"]
        self.assertIs(paired["pareto_improvement"], False)
        self.assertEqual(paired["quality_regression_ordinals"], [0])
        self.assertEqual(paired["slower_tasks"], 1)

    def test_failed_requests_stay_in_wall_times_but_cannot_win(self):
        write_jsonl(self.baseline, self._timed(200))
        rows = self._timed(100)
        rows[0].update(status="failed", attempts=2, result=None,
                       error={"code": "http_error", "http_status": 503, "retryable": True})
        write_jsonl(self.candidate, rows)
        result = self._score(baseline=self.baseline)
        stats = result["candidate"]["operation"]
        self.assertEqual(stats["successful_stop_latency"]["samples"], len(rows) - 1)
        self.assertEqual(stats["end_to_end"]["samples"], len(rows))
        paired = result["paired"]["end_to_end"]
        self.assertEqual(paired["matched_terminal"], len(rows))
        self.assertIsNone(paired["pareto_improvement"])
        self.assertIn("failed or non-stop requests", paired["inconclusive_reasons"])

    def test_legacy_missing_interrupted_or_policy_drift_cannot_claim_pareto(self):
        write_jsonl(self.baseline, self._timed(200))
        interrupted = self._timed(100)
        interrupted[0]["timing"]["interrupted"] = True
        interrupted[0]["attempts"] = 2
        for rows in (self.rows, self._timed(100)[1:], interrupted, self._timed(100, parallel=1)):
            write_jsonl(self.candidate, rows)
            paired = self._score(baseline=self.baseline)["paired"]["end_to_end"]
            self.assertIsNone(paired["pareto_improvement"])
            self.assertTrue(paired["inconclusive_reasons"])

    def test_invalid_clock_policy_and_mixed_versions_rejected(self):
        for timing in ({"started_at": "2027-01-01T00:00:00+00:00"}, {"started_at": None},
                       {"interrupted": 1}, {"policy": {}}, self._timed(100, 1)[0]["timing"]):
            rows = self._timed(100)
            rows[0]["timing"].update(timing)
            write_jsonl(self.candidate, rows)
            with self.assertRaisesRegex(ValueError, "batch export"):
                self._score()
        write_jsonl(self.candidate, [self.rows[0], *self._timed(100)[1:]])
        with self.assertRaisesRegex(ValueError, "single batch export version"):
            self._score()

    def test_transport_complete_overlong_answer_is_invalid_to_verifier(self):
        self.rows[0]["result"]["text"] = "x" * 16385
        write_jsonl(self.candidate, self.rows)
        result = self._score()
        self.assertEqual(result["candidate"]["quality"]["overall"]["statuses"]["invalid"], 1)
        self.assertEqual(result["candidate"]["operation"]["stop_completion_rate"], 1)
        self.assertEqual(result["candidate"]["operation"]["latest_error_codes"], {"answer_exceeds_verifier_limit": 1})

    def test_cli_gate_status_preserves_exclusive_report(self):
        write_jsonl(self.candidate, self.rows[2:])
        output = self.root / "report.json"
        argv = [
            "score", "--data", str(self.data), "--manifest", str(self.manifest),
            "--candidate", str(self.candidate), "--split", "dev", "--min-stop-rate", "1", "--output", str(output),
        ]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(main(argv), 2)
        self.assertFalse(json.loads(output.read_text())["gate"]["passed"])
        self.assertEqual(output.stat().st_mode & 0o077, 0)


@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required for the mixed fixture")
class MixedModalitiesTest(unittest.TestCase):
    def test_image_and_video_latency_are_separate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            manifest = root / "manifest.jsonl"
            baseline = root / "baseline.jsonl"
            candidate = root / "candidate.jsonl"
            make_fixtures(data, seed=7, split_sizes={"train": 1, "dev": 2, "test": 1},
                          include_video=True, video_groups_per_split=1)
            info = prepare(data, manifest, split="dev")
            rows = _synthetic_reference_rows(data, manifest)
            write_jsonl(baseline, rows)
            write_jsonl(candidate, rows)
            result = report(data, manifest, candidate, split="dev", baseline=baseline,
                            max_p95_ratio=1.1, max_accuracy_drop=0.0, resamples=100)
        self.assertTrue(result["gate"]["passed"])
        self.assertEqual(info["by_modality"], {"image": 4, "video": 2})
        modalities = result["candidate"]["by_modality"]
        image = modalities["image"]["operation"]["successful_stop_latency"]
        video = modalities["video"]["operation"]["successful_stop_latency"]
        self.assertEqual(image["samples"], 4)
        self.assertEqual(video["samples"], 2)
        self.assertLess(image["p99_ms"], video["p50_ms"])
        self.assertEqual(result["paired"]["by_modality"]["video"]["quality"]["groups"], 1)
        self.assertEqual(result["paired"]["by_modality"]["video"]["latency"]["p95_ratio"], 1.0)

    def test_loopback_runner_export_scores_the_selected_image_and_video_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, manifest, job, output = (root / name for name in ("data", "manifest.jsonl", "job", "export.jsonl"))
            make_fixtures(data, seed=8, split_sizes={"train": 1, "dev": 1, "test": 1},
                          include_video=True, video_groups_per_split=1)
            prepare(data, manifest, split="dev")
            tasks = load_tasks(data, ("dev",))
            gold = load_gold(data, tasks, ("dev",))
            expected = {task["sha256"]: (task["prompt"], gold[ident]) for ident, task in tasks.items()}
            received = set()

            class Service(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def send_json(self, status, response):
                    payload = json.dumps(response).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)

                def do_GET(self):
                    self.send_json(200, {"data": [{"id": "synthetic/oracle"}]})

                def do_POST(self):
                    payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    prompt, image_or_video = payload["messages"][0]["content"]
                    data_url = image_or_video[image_or_video["type"]]["url"]
                    checksum = hashlib.sha256(base64.b64decode(data_url.split(",", 1)[1], validate=True)).hexdigest()
                    answer = expected.get(checksum)
                    if answer is None or answer[0] != prompt["text"]:
                        self.send_json(422, {"error": "unknown synthetic request"})
                        return
                    received.add(checksum)
                    text = answer[1] if isinstance(answer[1], str) else json.dumps(answer[1])
                    self.send_json(200, {"model": "synthetic/oracle", "choices": [
                        {"finish_reason": "stop", "message": {"content": text}},
                    ]})

            with ThreadingHTTPServer(("127.0.0.1", 0), Service) as service:
                thread = threading.Thread(target=service.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
                thread.start()
                try:
                    with patch.dict("os.environ", {"PG_VL_BATCH_API_KEY": ""}):
                        summary = run(manifest=manifest, workdir=job, root=data,
                                      origin=f"http://127.0.0.1:{service.server_port}/v1", model="synthetic/oracle",
                                      request_timeout=5, parallel=2, max_attempts=1, retry_uncertain=False,
                                      allow_remote=False, record_timing=True)
                finally:
                    service.shutdown()
                    thread.join()
            self.assertTrue(summary["ok"])
            self.assertEqual(received, set(expected))
            with state.layout(job, write=False) as connection:
                self.assertEqual(state.export(connection, output), len(tasks))
            result = report(data, manifest, output, split="dev", min_stop_rate=1, min_accuracy=1)
        self.assertTrue(result["gate"]["passed"])
        self.assertEqual(result["candidate"]["operation"]["end_to_end"]["samples"], len(tasks))
        self.assertEqual(result["candidate"]["export"]["model"], "synthetic/oracle")
        self.assertEqual(result["candidate"]["quality"]["overall"]["accuracy"], 1)


if __name__ == "__main__":
    unittest.main()
