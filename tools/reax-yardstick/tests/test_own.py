"""Offline v5.1 integration, including the kit run, rescore, and direction entry points."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reax_yardstick import own
from reax_yardstick.__main__ import main

try:
    from reax_subnet.spec import v5
except ImportError:
    v5 = None


@unittest.skipIf(v5 is None, "optional PV-OWN requires NumPy and PYTHONPATH=../../src")
class TestPublicDevset(unittest.TestCase):
    def test_readout_and_raw_parts_match_v5(self):
        fixture = Path(__file__).parent / "fixtures/direction-refs.json"
        pairs, info = own.load(0)
        self.assertEqual(info["indexed"], 300)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            out = Path(tmp)
            args = ["run", "--out", tmp, "--model", "mock/dev", "--engine-url", "http://example.invalid",
                    "--families", "PV-OWN", "--concurrency", "1", "--engine-version", "fixture", "--max-model-len", "8192"]
            # Deterministic positional logits independent of gold. Exercise code ordering, ties, IDK and long codes.
            def logits(client, messages, labels):
                self.assertEqual(len(messages), 2)
                self.assertTrue(messages[0]["content"].startswith("Make one decision"))
                return [float((i + len(messages[1]["content"])) % 7) for i in range(len(labels))]

            with patch("reax_yardstick.readout.label_scores", side_effect=logits) as score:
                self.assertEqual(main(args), 3)  # No preview composite.
                self.assertEqual(main(args), 3)
                self.assertEqual(score.call_count, sum(len(req["questions"]) for req, _ in pairs))
            first = json.loads((out / "yardstick.json").read_text())
            self.assertIsNone(first["composite"])
            self.assertEqual(first["weights_used"], {})
            self.assertEqual(main(["score", "--out", tmp]), 0)
            self.assertEqual(main(["direction", "--out", tmp, "--refs", str(fixture)]), 0)
            report = json.loads((out / "direction.json").read_text())
            self.assertEqual(report["private_style"], first["private_style"])
            self.assertEqual(report["private_style"]["weight"], 0)
            self.assertIn(own.LABEL, (out / "direction.md").read_text())
            journals = [json.loads(s) for s in (out / "PV-OWN/results.jsonl").read_text().splitlines()]
            responses = {r["run_id"]: r["response"]["probs"] for r in journals}
            for req, gold in pairs:
                probs = responses[gold["id"]]
                if isinstance(probs, dict):
                    probs = [probs]
                self.assertEqual(len(probs), len(req["questions"]))
                for question, answer in zip(req["questions"], probs):
                    self.assertEqual(list(answer), list(question["keys"]))
                    raw = [(i + len(question["user"])) % 7 for i in range(len(question["keys"]))]
                    for actual, expected_p in zip(answer.values(), v5.P.softmax_t(raw)):
                        self.assertAlmostEqual(actual, expected_p)
            from dataclasses import replace
            expected = v5.score_v5_detail(responses, [gold["item"] for _, gold in pairs], responses,
                                           replace(v5.DEFAULT, resamples=2)).as_dict()
            for part, n in [("T", 180), ("N", 120)]:
                measured = report["private_style"]["parts"][part]
                self.assertEqual(measured["n"], n)
                self.assertAlmostEqual(measured["score"], expected[part])
                self.assertGreater(measured["se"], 0)
            partial, _ = own.assess(pairs, journals[:-1])
            self.assertEqual(partial["answered"], 299)
            self.assertFalse(partial["parts"])


if __name__ == "__main__":
    unittest.main()
