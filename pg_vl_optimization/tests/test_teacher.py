"""Real loopback HTTP integration with simulated, deterministic model answers."""

import base64
import hashlib
import json
import os
import tempfile
import threading
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from pg_eval.fixtures import make_fixtures
from pg_eval.verify import load_gold, load_tasks, read_jsonl

from pg_vl_optimization.__main__ import main
from pg_vl_optimization.teacher import run_teacher

MODEL = "local/teacher-fixture"
REVISION = "2" * 40


@contextmanager
def _serve(tasks_by_sha, *, bad_sha=None, fault=None):
    observations = []

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, payload):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

        def do_GET(self):
            observations.append((self.path, self.headers.get("Authorization")))
            self._send(200, {"data": [{"id": MODEL}]})

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            content = payload["messages"][0]["content"]
            image = content[1]["image_url"]["url"]
            prefix, encoded = image.split(",", 1)
            digest = hashlib.sha256(base64.b64decode(encoded, validate=True)).hexdigest()
            observations.append(
                (self.path, self.headers.get("Authorization"), payload, content[0]["text"], digest, prefix)
            )
            known = tasks_by_sha.get(digest)
            if not known:
                self._send(500, {"error": "request contained an unexpected image"})
                return
            text = known[1]
            if digest == bad_sha and fault == "answer":
                text = "This deliberately violates the fixture's answer format."
            finish = "length" if digest == bad_sha and fault == "length" else "stop"
            model = "wrong/model" if digest == bad_sha and fault == "identity" else MODEL
            self._send(200, {"model": model, "choices": [
                {"message": {"role": "assistant", "content": text}, "finish_reason": finish},
            ]})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/v1", observations
        finally:
            server.shutdown()
            thread.join()


class TeacherHttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lifecycle = tempfile.TemporaryDirectory()
        cls.addClassCleanup(lifecycle.cleanup)
        cls.fixtures = Path(lifecycle.name) / "fixtures"
        make_fixtures(cls.fixtures, seed=12)
        cls.tasks = load_tasks(cls.fixtures, splits=("train",))
        cls.gold = load_gold(cls.fixtures, cls.tasks, splits=("train",))
        cls.oracle = {row["sha256"]: (row["prompt"], cls.gold[key] if isinstance(cls.gold[key], str)
                                     else json.dumps(cls.gold[key])) for key, row in cls.tasks.items()}
        # Teacher collection and curation do not need holdout labels.
        for split in ("dev", "test"):
            (cls.fixtures / f"gold-{split}.jsonl").unlink()

    def setUp(self):
        lifecycle = tempfile.TemporaryDirectory()
        self.addCleanup(lifecycle.cleanup)
        self.output = Path(lifecycle.name) / "run"

    def _run(self, url, **overrides):
        return run_teacher(self.fixtures, self.output, teacher_model=MODEL,
                           teacher_revision=REVISION, base_url=url, **overrides)

    def test_collect_train_only_without_ambient_secrets_and_export(self):
        with _serve(self.oracle) as (url, sent):
            gold_loads = []

            def load_after_collection(*args, **kwargs):
                gold_loads.append((len(sent), kwargs["splits"]))
                return load_gold(*args, **kwargs)

            with patch("pg_vl_optimization.data.load_gold", side_effect=load_after_collection), \
                    patch.dict(os.environ, {"OPENAI_API_KEY": "unrelated-token"}):
                result = self._run(url)
        self.assertTrue(result["passed"])
        self.assertEqual(gold_loads, [(1 + len(self.tasks), ("train",))])
        self.assertEqual(sent[0], ("/v1/models", None))
        sent_hashes = set()
        for method, token, payload, prompt, digest, prefix in sent[1:]:
            self.assertEqual(method, "/v1/chat/completions")
            self.assertIsNone(token)
            self.assertEqual(prefix, "data:image/png;base64")
            self.assertEqual(prompt, self.oracle[digest][0])
            self.assertEqual(set(payload), {"model", "messages", "temperature", "stream", "max_tokens"})
            self.assertEqual(payload["messages"][0]["role"], "user")
            self.assertEqual(payload["temperature"], 0)
            sent_hashes.add(digest)
        self.assertEqual(sent_hashes, set(self.oracle))
        export = read_jsonl(self.output / "student-data" / "train.jsonl")
        self.assertEqual(set(self.tasks), {row["id"] for row in export})
        self.assertTrue(all(row["split"] == "train" and len(row["images"]) == 1 for row in export))
        self.assertEqual(0, self.output.stat().st_mode & 0o077)

    def test_group_filter_removes_correct_sibling(self):
        first = self.tasks[min(self.tasks)]
        with _serve(self.oracle, bad_sha=first["sha256"], fault="answer") as (url, sent):
            result = self._run(url)
        self.assertTrue(result["passed"])
        self.assertEqual(len(sent), 1 + len(self.tasks))
        self.assertEqual(result["curation"]["counts"]["invalid"], 1)
        siblings = {key for key, row in self.tasks.items() if row["group"] == first["group"]}
        rows = read_jsonl(self.output / "student-data" / "train.jsonl")
        self.assertEqual({row["id"] for row in rows}, set(self.tasks) - siblings)
        self.assertEqual(result["curation"]["counts"]["incomplete_group"], len(siblings) - 1)

    def test_family_threshold_writes_audit_without_student_manifest(self):
        first = self.tasks[min(self.tasks)]
        with _serve(self.oracle, bad_sha=first["sha256"], fault="answer") as (url, _):
            result = self._run(url, min_family_accept_rate=1.0)
        self.assertFalse(result["passed"])
        self.assertTrue(any(first["family"] in reason for reason in result["reasons"]))
        self.assertFalse((self.output / "student-data").exists())
        self.assertTrue((self.output / "predictions.jsonl").exists())
        self.assertTrue((self.output / "run.json").exists())

    def test_incomplete_or_misidentified_output_aborts_early(self):
        first = self.tasks[min(self.tasks)]
        for fault, expected in (("length", "incomplete_response"), ("identity", "model_id_mismatch")):
            with self.subTest(fault=fault):
                self.output = self.output.with_name(fault)
                with _serve(self.oracle, bad_sha=first["sha256"], fault=fault) as (url, sent):
                    result = self._run(url)
                self.assertFalse(result["passed"])
                self.assertEqual(result["request_errors"], {expected: 1})
                self.assertEqual(len(sent), 2)
                self.assertFalse((self.output / "student-data").exists())

    def test_nonlocal_endpoint_and_excessive_request_scope_fail_preflight(self):
        with self.assertRaisesRegex(ValueError, "literal loopback"):
            self._run("https://teacher.example/v1")
        self.assertFalse(self.output.exists())
        with _serve(self.oracle) as (url, sent):
            with self.assertRaisesRegex(ValueError, "request limit"):
                self._run(url, max_requests=1)
        self.assertEqual(sent, [])
        self.assertFalse(self.output.exists())

    def test_cli_failure_keeps_request_evidence_without_key(self):
        first = self.tasks[min(self.tasks)]
        with _serve(self.oracle, bad_sha=first["sha256"], fault="length") as (url, sent), \
                patch.dict(os.environ, {"PG_LOCAL_TEACHER_TEST": "loopback-fixture-key"}):
            status = main([
                "teacher-run", "--tasks-root", str(self.fixtures), "--output", str(self.output),
                "--teacher-model", MODEL, "--teacher-revision", REVISION, "--base-url", url,
                "--api-key-env", "PG_LOCAL_TEACHER_TEST",
            ])
        self.assertEqual(status, 2)
        self.assertEqual(sent[0], ("/v1/models", "Bearer loopback-fixture-key"))
        self.assertNotIn("loopback-fixture-key", (self.output / "run.json").read_text())


if __name__ == "__main__":
    unittest.main()
