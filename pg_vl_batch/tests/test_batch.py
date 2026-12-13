import base64
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from pg_qwenvl.smoke import _png
from pg_vl_batch import state
from pg_vl_batch.manifest import load
from pg_vl_batch.runner import run


MODEL = "Qwen/batch-model"
PNG = _png((255, 0, 0))
MP4_SIGNATURE = b"\x00\x00\x00\x18ftypmp42"


def row(ident, prompt=None, media=()):
    return {"version": 1, "id": ident, "prompt": prompt or ident, "max_tokens": 32, "media": list(media)}


def asset(kind, filename, data):
    return {"kind": kind, "path": filename, "sha256": hashlib.sha256(data).hexdigest()}


class API(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, status, payload):
        data = json.dumps(payload).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        with self.server.lock:
            self.server.models_seen += 1
            self.server.auth.append(self.headers.get("Authorization"))
        self.reply(self.server.list_status, {"data": [{"id": MODEL}]})

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        content = request["messages"][0]["content"]
        prompt = content[0]["text"]
        with self.server.lock:
            self.server.active += 1
            self.server.peak = max(self.server.peak, self.server.active)
            previous = sum(item[0] == prompt for item in self.server.requests)
            self.server.requests.append((prompt, request))
            self.server.auth.append(self.headers.get("Authorization"))
        try:
            if prompt == "slow" or (prompt == "block" and previous == 0):
                self.server.entered.set()
                self.server.unblock.wait(5)
            if prompt == "paired":
                # Prove overlap even if preparing the media request takes longer.
                self.server.entered.wait(5)
            if prompt == "transient" and previous == 0:
                self.reply(503, {"private": "should not be logged"})
                return
            if prompt == "interrupted" and previous == 0:
                self.send_response(200)
                self.send_header("Content-Length", "100")
                self.end_headers()
                self.wfile.write(b'{"choices":')
                return
            if prompt == "permanent":
                self.reply(400, {"private": "should not be logged"})
                return
            model = "Qwen/different-model" if prompt == "wrong-model" else MODEL
            reason = "length" if prompt == "truncated" else "stop"
            self.reply(200, {
                "model": model,
                "choices": [{"finish_reason": reason, "message": {"content": f"answer {prompt}"}}],
                "usage": {"completion_tokens": 4, "private": "internal"},
            })
        finally:
            with self.server.lock:
                self.server.active -= 1
                self.server.finished.append(prompt)
            if prompt == "paired":
                self.server.unblock.set()


class BatchTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.manifest = self.folder / "requests.jsonl"
        self.work = self.folder / "job"
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), API)
        self.server.lock = threading.Lock()
        self.server.requests = []
        self.server.finished = []
        self.server.auth = []
        self.server.active = self.server.peak = self.server.models_seen = 0
        self.server.list_status = 200
        self.server.entered = threading.Event()
        self.server.unblock = threading.Event()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join, 5)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.unblock.set)
        self.origin = f"http://127.0.0.1:{self.server.server_port}/v1"
        self.env = patch.dict(os.environ, {"PG_VL_BATCH_API_KEY": "", "OPENAI_API_KEY": "unrelated"})
        self.env.start()
        self.addCleanup(self.env.stop)

    def write(self, *rows, spaced=False):
        self.manifest.write_text(
            "".join(json.dumps(item, indent=None, ensure_ascii=False,
                               separators=(", ", ": ") if spaced else (",", ":")) + "\n" for item in rows),
            encoding="utf-8",
        )

    def run_job(self, **overrides):
        flags = dict(
            manifest=self.manifest, workdir=self.work, root=None, origin=self.origin, model=MODEL,
            request_timeout=3, parallel=2, max_attempts=1, retry_uncertain=False, allow_remote=False,
        )
        return run(**(flags | overrides))

    def export(self, filename="results.jsonl"):
        out = self.folder / filename
        with state.layout(self.work, write=False) as db:
            state.export(db, out)
        return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]

    def test_mixed_payload_parallel_bound_and_stable_export(self):
        self.folder.joinpath("image.png").write_bytes(PNG)
        self.folder.joinpath("movie.mp4").write_bytes(MP4_SIGNATURE)
        image, video = asset("image", "image.png", PNG), asset("video", "movie.mp4", MP4_SIGNATURE)
        jobs = [row("one", "slow"), row("two", "paired", (video, image)), row("three", "image", (image,)),
                row("four", "video", (video,))]
        self.write(*jobs)
        with patch.dict(os.environ, {"PG_VL_BATCH_API_KEY": "scoped-batch-secret"}):
            report = self.run_job()
        self.assertTrue(report["ok"])
        self.assertEqual(self.server.peak, 2)
        self.assertLess(self.server.finished.index("paired"), self.server.finished.index("slow"))
        self.assertEqual(set(self.server.auth), {"Bearer scoped-batch-secret"})
        sent = dict(self.server.requests)["paired"]["messages"][0]["content"]
        self.assertEqual([item["type"] for item in sent], ["text", "video_url", "image_url"])
        self.assertEqual(base64.b64decode(sent[1]["video_url"]["url"].split(",", 1)[1]), MP4_SIGNATURE)
        self.assertEqual(base64.b64decode(sent[2]["image_url"]["url"].split(",", 1)[1]), PNG)
        output = self.export()
        self.assertEqual([item["id"] for item in output], [row["id"] for row in jobs])
        self.assertEqual([item["ordinal"] for item in output], [0, 1, 2, 3])
        self.assertEqual(output[1]["modalities"], ["image", "video"])
        self.assertEqual(output[1]["result"]["usage"], {"completion_tokens": 4})
        raw = self.folder.joinpath("results.jsonl").read_bytes()
        self.assertNotIn(b"scoped-batch-secret", raw)
        self.write(*jobs, spaced=True)
        self.assertTrue(self.run_job()["ok"])
        self.assertEqual(len(self.server.requests), 4)
        self.assertEqual(self.server.models_seen, 1)
        self.assertEqual(self.export("again.jsonl"), output)
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual(self.folder.joinpath("results.jsonl").read_bytes(), raw)

    def test_retry_budget_and_terminal_errors(self):
        self.write(row("retry", "transient"), row("never", "permanent"),
                   row("wrong", "wrong-model"), row("length", "truncated"))
        report = self.run_job(max_attempts=2)
        self.assertEqual(report["counts"]["succeeded"], 1)
        self.assertEqual(report["counts"]["failed"], 3)
        output = self.export()
        by_id = {r["id"]: r for r in output}
        self.assertEqual(by_id["retry"]["attempts"], 2)
        self.assertEqual(by_id["never"]["error"], {"code": "http_error", "http_status": 400, "retryable": False})
        self.assertEqual(by_id["wrong"]["error"]["code"], "response_protocol_error")
        self.assertEqual(by_id["length"]["error"]["code"], "truncated_output")
        self.assertIsNone(by_id["length"]["result"])
        self.assertNotIn(b"should not be logged", self.folder.joinpath("results.jsonl").read_bytes())
        with state.layout(self.work, write=False) as db:
            rows = db.execute("SELECT number,outcome FROM attempts WHERE id='retry' ORDER BY number").fetchall()
        self.assertEqual([tuple(item) for item in rows], [(1, "failed"), (2, "succeeded")])
        self.run_job(max_attempts=2)
        self.assertEqual(len(self.server.requests), 5)

    def test_interrupted_response_uses_transport_retry_budget(self):
        self.write(row("interrupted"))
        self.assertTrue(self.run_job(max_attempts=2)["ok"])
        self.assertEqual(self.export()[0]["attempts"], 2)
        with state.layout(self.work, write=False) as db:
            error = db.execute("SELECT error FROM attempts WHERE number=1").fetchone()[0]
        self.assertEqual(json.loads(error), {"code": "transport_error", "http_status": None, "retryable": True})

    def test_default_does_not_retry_and_rejects_policy_drift(self):
        self.write(row("retry", "transient"))
        self.assertEqual(self.run_job()["counts"]["failed"], 1)
        self.assertEqual(self.export()[0]["attempts"], 1)
        self.assertEqual(len(self.server.requests), 1)
        self.assertNotIn("Bearer unrelated", self.server.auth)
        with self.assertRaisesRegex(ValueError, "differs"):
            self.run_job(max_attempts=2)
        self.write(row("retry", "different input"))
        with self.assertRaisesRegex(ValueError, "differs"):
            self.run_job()

    def test_media_hash_and_symlink_fail_before_dispatch(self):
        self.folder.joinpath("image.png").write_bytes(PNG)
        self.folder.joinpath("alias.png").symlink_to(self.folder / "image.png")
        self.write(
            row("bad", media=(asset("image", "image.png", b"changed bytes"),)),
            row("link", media=(asset("image", "alias.png", PNG),)),
            row("good", media=(asset("image", "image.png", PNG),)),
        )
        report = self.run_job()
        self.assertEqual(report["counts"]["failed"], 2)
        self.assertEqual([row[0] for row in self.server.requests], ["good"])
        self.assertEqual([item["error"]["code"] if item["error"] else None for item in self.export()],
                         ["media_digest_mismatch", "media_unavailable", None])

    def test_sudden_process_loss_requires_explicit_resume_of_inflight_request(self):
        self.write(row("inflight", "block"))
        argv = [
            sys.executable, "-m", "pg_vl_batch", "run", "--manifest", str(self.manifest),
            "--workdir", str(self.work), "--base-url", self.origin, "--model", MODEL,
            "--request-timeout", "3", "--max-attempts", "2",
        ]
        proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            self.assertTrue(self.server.entered.wait(3.0), "child did not send the reserved request")
            with state.layout(self.work, write=False) as db:
                self.assertEqual(state.summary(db)["counts"]["running"], 1)
            with self.assertRaises(state.Busy):
                self.run_job(max_attempts=2)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=5)
            self.server.unblock.set()
        self.assertEqual(self.run_job(max_attempts=2)["counts"]["uncertain"], 1)
        self.assertEqual(len(self.server.requests), 1)
        uncertain = self.export("uncertain.jsonl")[0]
        self.assertEqual(uncertain["error"]["code"], "request_outcome_unknown")
        self.assertTrue(self.run_job(max_attempts=2, retry_uncertain=True)["ok"])
        self.assertEqual(len(self.server.requests), 2)
        self.assertEqual(self.export()[0]["attempts"], 2)

    def test_graceful_interrupt_keeps_responses_at_settlement_boundaries(self):
        original_settle = state.settle
        for commit_first in (False, True):
            with self.subTest(commit_first=commit_first):
                ready = f"ready-{commit_first}"
                workdir = self.folder / f"interrupted-{commit_first}"
                self.write(row(ready), row("other", "slow"))
                self.server.unblock.clear()
                request_start = len(self.server.requests)
                interrupted = False

                def settle(db, ident, attempt, **outcome):
                    nonlocal interrupted
                    if ident != ready or interrupted or commit_first:
                        original_settle(db, ident, attempt, **outcome)
                    if ident == ready and not interrupted:
                        interrupted = True
                        self.server.unblock.set()
                        raise KeyboardInterrupt

                with patch.object(state, "settle", side_effect=settle):
                    with self.assertRaises(KeyboardInterrupt):
                        self.run_job(workdir=workdir)

                with state.layout(workdir, write=False) as db:
                    self.assertTrue(state.summary(db)["ok"])
                    attempts = db.execute("SELECT number, outcome FROM attempts ORDER BY id").fetchall()
                self.assertEqual([tuple(attempt) for attempt in attempts], [(1, "succeeded"), (1, "succeeded")])
                self.assertTrue(self.run_job(workdir=workdir)["ok"])
                self.assertCountEqual([prompt for prompt, _ in self.server.requests[request_start:]],
                                      [ready, "slow"])

    def test_preflight_failure_does_not_spend_any_attempt(self):
        self.write(row("job"))
        self.server.list_status = 503
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.run_job()
        with state.layout(self.work, write=False) as db:
            self.assertEqual(state.summary(db)["counts"]["pending"], 1)
        self.assertEqual(self.server.requests, [])
        self.server.list_status = 200
        self.assertTrue(self.run_job()["ok"])

    def test_failed_retry_preflight_keeps_uncertain_dispatch_opt_in(self):
        self.write(row("unresolved"))
        self.server.list_status = 503
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.run_job(max_attempts=2)
        with state.layout(self.work, write=True) as db:
            state.reserve(db, "unresolved", 1)

        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.run_job(max_attempts=2, retry_uncertain=True)
        self.server.list_status = 200
        report = self.run_job(max_attempts=2)
        self.assertEqual(self.server.requests, [])
        self.assertEqual(report["counts"]["uncertain"], 1)
        self.assertEqual(self.export("still-uncertain.jsonl")[0]["attempts"], 1)

        self.assertTrue(self.run_job(max_attempts=2, retry_uncertain=True)["ok"])
        self.assertEqual([prompt for prompt, _ in self.server.requests], ["unresolved"])
        self.assertEqual(self.export()[0]["attempts"], 2)

    def test_resume_restores_uncertainty_for_legacy_prequeued_requests(self):
        self.write(row("unresolved"))
        self.server.list_status = 503
        with self.assertRaisesRegex(RuntimeError, "HTTP 503"):
            self.run_job(max_attempts=2)
        finished = "2026-12-12T00:00:00.000+00:00"
        error = {"code": "request_outcome_unknown", "http_status": None, "retryable": False}
        with state.layout(self.work, write=True) as db:
            state.reserve(db, "unresolved", 1)
            # Older runners requeued the row before checking service availability.
            with db:
                db.execute("UPDATE requests SET status='pending' WHERE id='unresolved'")
                db.execute(
                    "UPDATE attempts SET outcome='uncertain', finished_at=?, error=? "
                    "WHERE id='unresolved' AND number=1", (finished, json.dumps(error)),
                )

        self.server.list_status = 200
        report = self.run_job(max_attempts=2)
        self.assertEqual(self.server.requests, [])
        self.assertEqual(report["counts"]["uncertain"], 1)
        exported = self.export()[0]
        self.assertEqual((exported["attempts"], exported["completed_at"], exported["error"]),
                         (1, finished, error))

    def test_remote_opt_in_and_private_state_checks(self):
        self.write(row("job"))
        with self.assertRaisesRegex(ValueError, "allow-remote"):
            self.run_job(origin="https://example.invalid/v1")
        self.work.mkdir()
        self.work.chmod(0o755)  # mkdir respects the caller’s umask.
        with self.assertRaisesRegex(ValueError, "operator-owned"):
            self.run_job()
        self.work.chmod(0o700)
        other = self.folder / "unrelated.sqlite3"
        with sqlite3.connect(other) as db:
            db.execute("CREATE TABLE unrelated (num INTEGER)")
        other.chmod(0o600)
        other.rename(self.work / state.DB)
        with self.assertRaisesRegex(ValueError, "different application"):
            self.run_job()
        with sqlite3.connect(self.work / state.DB) as db:
            tables = db.execute("SELECT name FROM sqlite_schema").fetchall()
        self.assertEqual(tables, [("unrelated",)])

    def test_manifest_rejects_duplicate_keys_and_paths(self):
        self.manifest.write_text('{"version":1,"version":1,"id":"one","prompt":"x","max_tokens":8,"media":[]}\n')
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            load(self.manifest)
        self.write(row("x", media=(asset("image", "../private", PNG),)))
        with self.assertRaisesRegex(ValueError, "canonical relative"):
            load(self.manifest)
        self.write(row("x"), row("x"))
        with self.assertRaisesRegex(ValueError, "duplicate request"):
            load(self.manifest)
        self.write(row("x", "图片"))
        loaded, signature = load(self.manifest)
        self.assertEqual(len(signature), 64)
        self.assertEqual(loaded[0].modalities, ["text"])


if __name__ == "__main__":
    unittest.main()
