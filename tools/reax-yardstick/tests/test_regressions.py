"""Offline regression tests for scoring, acquisition, and resume."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from reax_yardstick import common, items, run, scoring, serve
from test_diagnostics import pair, response


class StageTests(unittest.TestCase):
    def test_stage_rejects_different_pinned_identity(self):
        old = {"repo": "synthetic/old", "revision": "a" * 40}
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            model = work / "model"
            model.mkdir()
            common.atomic_write_json(work / "staged.json", old)
            hub = Mock()
            with patch.dict("sys.modules", huggingface_hub=hub):
                for repo, revision in [("synthetic/new", old["revision"]), (old["repo"], "b" * 40)]:
                    with self.subTest(repo=repo, revision=revision), self.assertRaises(ValueError):
                        serve.stage(repo, revision, work)
                self.assertEqual(serve.stage(old["repo"], old["revision"], work), model)
            hub.snapshot_download.assert_not_called()
            self.assertEqual(common.read_json(work / "staged.json"), old)


def synthetic_report(out, answer):
    loaded = {f: [pair("synthetic-1")] for f in items.FAMILIES}
    loaders = {f: {"indexed": 1, "loaded": 1} for f in loaded}
    for fam in loaded:
        row = {"run_id": "synthetic-1", "status": "ok", "response": answer}
        common.atomic_write_text(out / fam / "results.jsonl", json.dumps(row) + "\n")
    return run.build_report(loaded, out, "synthetic/model", None, {}, loaders, "fixture")


class CoverageTests(unittest.TestCase):
    def test_complete_report_requires_scorable_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            body = synthetic_report(out, {"answers": {}})
            self.assertTrue(all(q["n_unscorable"] == 1 for q in body["quality"].values()))
            self.assertFalse(body["complete"])
            for fam in items.FAMILIES:
                coverage = body["diagnostics"]["families"][fam]["coverage"]
                self.assertEqual(coverage["unscorable"], 1)
                self.assertEqual(coverage["unanswered"], 1)
                self.assertEqual(coverage["full_denominator_accuracy"], 0.)
            self.assertIn("unscorable", (out / "summary.md").read_text())
            self.assertTrue(synthetic_report(out, response())["complete"])

    def test_empty_answers_are_retryable_in_new_and_legacy_journals(self):
        args = ("PV-W2C", [pair("synthetic-1")])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            journal = out / args[0] / "results.jsonl"
            def acquire(retry=False):
                return run.run_family(*args, out, "http://example.invalid", "synthetic/model",
                                      concurrency=1, retry_errors=retry)["new_rows"]

            with patch.object(run, "answer_row", return_value={"answers": {}}):
                self.assertEqual(acquire(), 1)
            row, = common.read_jsonl_tolerant(journal)
            self.assertEqual(row["status"], "unscorable")
            self.assertEqual(run.score_family(args[1], out, args[0])[0]["n_unscorable"], 1)
            for status in ("unscorable", "ok"):
                with self.subTest(status=status):
                    common.atomic_write_text(journal, json.dumps({**row, "status": status}) + "\n")
                    self.assertFalse(run.has_pending(*args, out, False))
                    self.assertTrue(run.has_pending(*args, out, True))
                    with patch.object(run, "answer_row", return_value=response()):
                        self.assertEqual(acquire(retry=True), 1)
                        self.assertEqual(acquire(retry=True), 0)
                    self.assertEqual(run.score_family(args[1], out, args[0])[1]["n"], 1)


class UncertaintyTests(unittest.TestCase):
    def test_unknown_family_uncertainty_remains_unknown(self):
        for unknown in (math.nan, None):
            with self.subTest(unknown=unknown):
                stats = {"singleton": {"mean": 50., "se": unknown, "n": 1},
                         "known": {"mean": 80., "se": 2., "n": 10}}
                self.assertTrue(math.isnan(scoring.weighted_aggregate(stats, {"singleton": 1})["se"]))
                mixed = scoring.weighted_aggregate(stats, {"singleton": 1, "known": 1})
                self.assertEqual(mixed["mean"], 65.)
                self.assertTrue(math.isnan(mixed["se"]))
                self.assertEqual(scoring.weighted_aggregate(stats, {"singleton": 0, "known": 1})["se"], 2.)

    def test_unknown_se_serializes_as_null_and_is_explained(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            synthetic_report(out, response())
            report = common.read_json(out / "yardstick.json")
            self.assertTrue(report["complete"])
            self.assertEqual(report["composite"], 100.)
            self.assertIsNone(report["composite_se"])
            self.assertIn("Composite SE is unknown", (out / "summary.md").read_text())
