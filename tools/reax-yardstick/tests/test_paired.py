"""Offline regression checks for matched Yardstick runs and margin estimates."""

import contextlib
import copy
import io
import json
from pathlib import Path
from statistics import mean
import tempfile
import unittest

from reax_yardstick import items, paired
from reax_yardstick.__main__ import main
from reax_yardstick.common import atomic_write_json


FIXTURE = Path(__file__).parent / "fixtures/direction-refs.json"


def bundle(model, scores):
    support = {family: "a" * 64 for family in scores}
    return {
        "model": model,
        "revision": "b" * 40,
        "items_manifest_sha256": items.manifest()["manifest_sha256"],
        "weights_declared": dict(items.WEIGHTS),
        "loader": {family: {"indexed": len(rows), "loaded": len(rows)} for family, rows in scores.items()},
        "families": {family: {"n": len(rows), "mean": 100 * mean(rows.values())} for family, rows in scores.items()},
        "provenance": {"item_set_hashes": {"families": support, "scored_families": dict(support)}},
    }


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.candidate_scores = {"PV-W2C": {"one": 1.0, "two": 1.0}}
        self.parent_scores = {"PV-W2C": {"one": 0.0, "two": 1.0}}
        self.candidate = bundle("org/candidate", self.candidate_scores)
        self.parent = bundle("org/parent", self.parent_scores)

    def report(self, margin=50):
        return paired.comparison(self.candidate, self.candidate_scores, self.parent, self.parent_scores, margin)

    def test_strict_margin_and_fixed_seed(self):
        report = self.report()
        self.assertEqual(report, self.report())
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["delta_pp"], 50)
        self.assertEqual([report["ci95_low_pp"], report["ci95_high_pp"]], [0, 100])
        # Each replicate samples two values from {0, 1}. Only {1, 1} strictly clears 50.
        self.assertAlmostEqual(report["probability_clears_margin"], 0.25, delta=0.04)
        self.assertAlmostEqual(self.report(49.99)["probability_clears_margin"], 0.75, delta=0.04)
        self.assertEqual(report["paired_groups"], 2)

    def test_onet_documents_and_renormalized_weights(self):
        self.candidate_scores["PV-ONET"] = {"onet/doc::one": 1, "onet/doc::two": 0.5, "onet/other::one": 0}
        self.parent_scores["PV-ONET"] = {key: 0 for key in self.candidate_scores["PV-ONET"]}
        self.candidate = bundle("org/candidate", self.candidate_scores)
        self.parent = bundle("org/parent", self.parent_scores)
        report = self.report()
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["delta_pp"], 50)
        self.assertEqual(report["paired_items"], 5)
        self.assertEqual(report["paired_groups"], 4)

    def test_incomplete_or_different_support(self):
        self.parent["loader"]["PV-W2C"]["indexed"] += 1
        report = self.report()
        self.assertEqual(report["status"], "unavailable")
        self.assertIn("incomplete", report["reason"])
        self.assertIsNone(report["probability_clears_margin"])
        self.parent["loader"]["PV-W2C"]["indexed"] -= 1
        self.parent["provenance"]["item_set_hashes"]["families"]["PV-W2C"] = "b" * 64
        self.parent["provenance"]["item_set_hashes"]["scored_families"]["PV-W2C"] = "b" * 64
        self.assertIn("differ between", self.report()["reason"])
        self.parent.pop("provenance")
        self.assertIn("lacks verified", self.report()["reason"])

    def test_no_fake_certainty_when_all_paired_differences_equal(self):
        self.parent_scores = copy.deepcopy(self.candidate_scores)
        self.parent = bundle("org/parent", self.parent_scores)
        report = self.report()
        self.assertIsNone(report["ci95_low_pp"])
        self.assertIsNone(report["probability_clears_margin"])
        self.assertEqual(report["delta_pp"], 0)
        self.assertIn("no resampling variation", report["reason"])

    def test_direction_cli_preserves_ordinary_output_and_writes_pair(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()) as stdout:
            candidate = Path(work) / "candidate"
            parent = Path(work) / "parent"
            for path, run, scores in ((candidate, self.candidate, self.candidate_scores),
                                      (parent, self.parent, self.parent_scores)):
                path.mkdir()
                atomic_write_json(path / "yardstick.json", run)
                atomic_write_json(path / "yardstick.items.json", scores)
            command = ["direction", "--out", str(candidate), "--refs", str(FIXTURE), "--json"]
            self.assertEqual(main(command), 0)
            ordinary = json.loads(stdout.getvalue())
            self.assertNotIn("paired_comparison", ordinary)
            stdout.seek(0)
            stdout.truncate()
            self.assertEqual(main([*command, "--parent", str(parent), "--margin", "50"]), 0)
            report = json.loads(stdout.getvalue())
            self.assertEqual(report.pop("paired_comparison"), self.report())
            self.assertEqual(report.pop("paired_parent")["model"], "org/parent")
            self.assertNotIn("paired_direction", ordinary["near_top_relative_order"])
            self.assertEqual(report["near_top_relative_order"].pop("paired_direction")["status"], "unavailable")
            self.assertEqual(report, ordinary)
            saved = (candidate / "direction.md").read_text()
            self.assertIn("Probability that this clears the margin of +50.00 points", saved)
            self.assertIn("Official serving setup parity is unverified for both runs.", saved)
            self.assertEqual(self.report()["official_setup_parity"], {
                "candidate": "unverified", "parent": "unverified",
            })

            # A matching subset cannot hide an entire family already measured by the parent.
            parent_recorded = {**self.parent_scores, "PV-HLE": {"extra": 1.0}}
            atomic_write_json(parent / "yardstick.json", bundle("org/parent", parent_recorded))
            stdout.seek(0)
            stdout.truncate()
            self.assertEqual(main([*command, "--parent", str(parent), "--margin", "50"]), 0)
            incomplete = json.loads(stdout.getvalue())["paired_comparison"]
            self.assertEqual(incomplete["status"], "unavailable")
            self.assertIn("parent PV-HLE score count differs", incomplete["reason"])
            self.assertIsNone(incomplete["probability_clears_margin"])
            with self.assertRaisesRegex(SystemExit, "requires --parent and --margin together"):
                main([*command, "--margin", "0.5"])

    def test_self_reported_setup_does_not_establish_official_parity(self):
        self.candidate["provenance"]["engine"] = {"name": "vLLM"}
        self.parent["provenance"]["engine"] = {"name": "REAX Engine"}
        self.parent["provenance"]["setup_fidelity"] = "verified"
        report = self.report()
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["official_setup_parity"], {
            "candidate": "unverified", "parent": "unverified",
        })
