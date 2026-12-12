import base64
import json
import os
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from pg_qwenvl import DEFAULT_MODEL
from pg_qwenvl.__main__ import main
from pg_qwenvl.client import MAX_IMAGE_BYTES, MAX_RESPONSE_BYTES, Client, ClientError, Media
from pg_qwenvl.smoke import _png, run


class DemoModelHandler(BaseHTTPRequestHandler):
    def log_message(self, _format, *args):
        pass

    def _reply(self, status, payload):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def do_GET(self):
        if self.path == "/chunked/v1/models":
            self.send_response(200)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.write(b'a\r\n{"data":')
        elif self.path == "/large/v1/models":
            self.send_response(200)
            self.send_header("Content-Length", str(MAX_RESPONSE_BYTES + 1))
            self.end_headers()
        elif self.path == "/short/v1/models":
            # Even a parseable prefix is not a complete HTTP response.
            self.send_response(200)
            self.send_header("Content-Length", "32")
            self.end_headers()
            self.wfile.write(b'{"data":[]}')
        elif self.path.endswith("/redirect/v1/models"):
            self.send_response(302)
            self.send_header("Location", "/v1/models")
            self.end_headers()
        elif self.path == "/v1/models":
            self._reply(200, {"data": [{"id": DEFAULT_MODEL}]})
        else:
            self._reply(404, {})

    def do_POST(self):
        self.server.records.append((
            self.path,
            self.headers.get("Authorization"),
            json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
        ))
        if self.path == "/wrong/v1/chat/completions":
            self._reply(422, {"error": "unavailable"})
        elif self.path == "/bad/v1/chat/completions":
            self._reply(200, {"choices": [{}]})
        else:
            self._reply(200, {
                "model": DEFAULT_MODEL,
                "choices": [{"message": {"content": "项目 OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 28, "completion_tokens": 3},
            })


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), DemoModelHandler)
        cls.server.records = []
        cls.runner = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.runner.start()
        cls.server_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.runner.join(timeout=5)
        cls.server.server_close()

    def client(self, path="/v1", **kwargs):
        return Client(base_url=self.server_url + path, **kwargs)

    def test_api_with_local_images_and_video(self):
        red_png = _png((255, 0, 0))
        blue_png = _png((0, 0, 255))
        mp4_signature = b"\x00\x00\x00\x18ftypmp42"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = [
                ("image", "one.png", red_png),
                ("video", "two.mp4", mp4_signature),
                ("image", "three.png", blue_png),
            ]
            sample = []
            for kind, name, data in sources:
                path = root / name
                path.write_bytes(data)
                sample.append(Media(kind, path))
            result = self.client(api_key="test-key").complete(
                prompt="请看图和视频", media=tuple(sample), max_tokens=48
            )
        self.assertEqual(result["text"], "项目 OK")
        self.assertEqual(result["usage"]["completion_tokens"], 3)
        self.assertGreaterEqual(result["latency_ms"], 0)
        path, key, body = self.server.records[-1]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(key, "Bearer test-key")
        self.assertEqual(body["max_tokens"], 48)
        content = body["messages"][0]["content"]
        self.assertEqual([item["type"] for item in content], ["text", "image_url", "video_url", "image_url"])
        for item, (_, _, data) in zip(content[1:], sources):
            url = item[item["type"]]["url"]
            self.assertEqual(base64.b64decode(url.split(",")[1]), data)

    def test_invalid_inputs_are_rejected_before_request(self):
        client = self.client()
        before = len(self.server.records)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            invalid = root / "asset.png"
            invalid.write_bytes(b"not a PNG")
            with self.assertRaisesRegex(ValueError, "PNG"):
                client.complete(prompt="input", media=(Media("image", invalid),))
            with self.assertRaisesRegex(ValueError, "regular file"):
                client.complete(prompt="input", media=(Media("image", root / "missing"),))
            with invalid.open("wb") as stream:
                stream.truncate(MAX_IMAGE_BYTES + 1)
            with self.assertRaisesRegex(ValueError, "byte limit"):
                client.complete(prompt="input", media=(Media("image", invalid),))
            with self.assertRaisesRegex(ValueError, "at most"):
                client.complete(prompt="input", media=(Media("image", invalid),) * 5)
        for kwargs in ({"prompt": ""}, {"prompt": "ok", "max_tokens": 0}):
            with self.assertRaises(ValueError):
                client.complete(**kwargs)
        self.assertEqual(before, len(self.server.records))

    def test_cli_preserves_media_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            image = path / "image.png"
            image.write_bytes(_png((255, 0, 0)))
            video = path / "video.mp4"
            video.write_bytes(b"\x00\x00\x00\x18ftypmp42")
            with redirect_stdout(StringIO()) as out:
                code = main(["infer", "--prompt", "颜色？", "--base-url", self.server_url + "/v1",
                             "--video", str(video), "--image", str(image)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["text"], "项目 OK")
        content = self.server.records[-1][2]["messages"][0]["content"]
        self.assertEqual([item["type"] for item in content], ["text", "video_url", "image_url"])

    def test_api_list_errors_and_redirects(self):
        self.assertEqual(self.client().list_models(), [DEFAULT_MODEL])
        with self.assertRaisesRegex(ClientError, "HTTP 302"):
            self.client("/redirect/v1", api_key="test").list_models()
        with self.assertRaisesRegex(ClientError, "HTTP 422"):
            self.client("/wrong/v1").complete(prompt="hello")
        with self.assertRaisesRegex(ClientError, "missing message"):
            self.client("/bad/v1").complete(prompt="hello")

    def test_interrupted_model_list_reports_a_client_error(self):
        for path in ("/chunked/v1", "/short/v1"):
            with self.subTest(path=path), self.assertRaisesRegex(ClientError, "could not complete"):
                self.client(path).list_models()
        with self.assertRaisesRegex(ClientError, "byte limit"):
            self.client("/large/v1").list_models()

    def test_url_and_key_handling(self):
        for url in ("http://example.com/v1", self.server_url, "file:///tmp/v1",
                    "https://user@host/v1", "http://127.0.0.1:0/v1", "https://a/v1?a=b"):
            with self.assertRaises(ValueError):
                Client(base_url=url)
        with patch.dict(os.environ, {"OPENAI_API_KEY": "scoped-value"}):
            self.client().complete(prompt="hello")
        self.assertEqual(self.server.records[-1][1], "Bearer scoped-value")


class SmokeTests(unittest.TestCase):
    def test_smoke_checks_paths_and_answers(self):
        def response(**kwargs):
            data = [item.path.read_bytes() for item in kwargs["media"]]
            if not data:
                out = "READY."
            elif data == [_png((255, 0, 0))]:
                out = "red"
            elif data == [_png((0, 0, 255))]:
                out = "blue"
            elif data == [_png((0, 0, 255)), _png((255, 0, 0))]:
                out = "blue, red"
            else:
                out = "unexpected payload"
            return {"text": out}

        client = Mock(model=DEFAULT_MODEL)
        client.list_models.return_value = [DEFAULT_MODEL]
        client.complete.side_effect = response
        result = run(client)
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["checks"]), 4)

    def test_wrong_model_or_wrong_cue_fails(self):
        client = Mock(model=DEFAULT_MODEL)
        client.list_models.return_value = ["some-other-model"]
        with self.assertRaisesRegex(ClientError, "absent"):
            run(client)
        client.list_models.return_value = [DEFAULT_MODEL]
        client.complete.return_value = {"text": "red"}
        self.assertFalse(run(client)["ok"])

    def test_video_smoke_requires_explicit_label(self):
        with self.assertRaisesRegex(ValueError, "video smoke"):
            run(Mock(), video=Path("video.mp4"))


if __name__ == "__main__":
    unittest.main()
