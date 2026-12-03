"""Public native transport fixtures. No engine or model downloads."""
import io
import json
import urllib.error
import unittest
from unittest.mock import patch

from reax_yardstick.readout import Client, answer_row
from reax_yardstick.run import finished_ids


class TestNativeReadout(unittest.TestCase):
    def setUp(self):
        self.client = Client("http://127.0.0.1:8000/v1", "fixture", api_key="fixture-token")
        self.client.native = True
        self.row = {
            "state": "read the fixture",
            "questions": {
                "choice": {"type": "choice", "criteria": {"B": "beta", "A": "alpha"}},
                "binary": {"type": "noul"},
                "ordinal": {"type": "score", "criteria": ["low", "high"]},
            },
        }

    def test_native_wire_and_kit_scoring_shapes(self):
        body = {
            "model": "fixture",
            "answers": {
                "choice": {"probabilities": {"B": 0.6, "A": 0.4}},
                "binary": {"probabilities": {"false": 0.2, "true": 0.8}},
                "ordinal": {"probabilities": {"0": 0.1, "1": 0.9}},
            },
        }

        def serve(request, **_):
            self.assertEqual(request.full_url, "http://127.0.0.1:8000/v1/systemone")
            self.assertEqual(request.get_header("X-s1m-internal-token"), "fixture-token")
            payload = json.loads(request.data)
            self.assertEqual(payload, self.row)
            self.assertEqual(list(payload["questions"]["choice"]["criteria"]), ["B", "A"])
            return io.BytesIO(json.dumps(body).encode())

        with patch("urllib.request.urlopen", side_effect=serve):
            result = answer_row(self.client, self.row, "hf")["answers"]
        self.assertEqual(result["choice"]["choice"], "B")
        self.assertEqual(result["binary"]["noul"], 0.8)
        self.assertEqual(result["ordinal"]["score"], "1")
        self.assertEqual(self.client.calls, 1)

    def test_context_limit_is_a_specific_422(self):
        def error(body):
            return urllib.error.HTTPError("http://127.0.0.1:8000/v1/systemone", 422, "",
                                          {}, io.BytesIO(json.dumps(body).encode()))

        for body, expected in [
            ({"code": "context_length"}, "context_exceeded"),
            ({"error": {"message": "maximum context length exceeded"}}, "context_exceeded"),
            ({"code": "invalid_images", "error": {"message": "details stay private"}}, None),
        ]:
            with self.subTest(body=body):
                self.client.failure_kind = None
                with patch("urllib.request.urlopen", side_effect=error(body)):
                    with self.assertRaisesRegex(RuntimeError, "^HTTP 422$"):
                        answer_row(self.client, self.row, "hf")
                self.assertEqual(self.client.failure_kind, expected)

    def test_model_mismatch_is_rejected(self):
        body = io.BytesIO(b'{"model":"wrong","answers":{}}')
        with patch("urllib.request.urlopen", return_value=body):
            with self.assertRaisesRegex(ValueError, "different model name"):
                answer_row(self.client, self.row, "hf")

    def test_explicit_context_rejection_is_terminal_on_resume(self):
        rows = [
            {"run_id": "length", "status": "error", "failure_kind": "context_exceeded"},
            {"run_id": "transient", "status": "error"},
        ]
        self.assertEqual(finished_ids(rows, retry_errors=True), {"length"})
