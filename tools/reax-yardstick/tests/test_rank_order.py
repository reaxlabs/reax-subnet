"""Near-top relative-order field: Eval Ship rank_signal parity, refusals and unchanged existing output."""
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from reax_yardstick import direction
from reax_yardstick.__main__ import main
from reax_yardstick.common import atomic_write_json

FIXTURE = Path(__file__).parent / "fixtures/direction-refs.json"
IDS = ["20", "21", "23", "25", "28", "29", "30", "32", "43", "44", "45", "50", "56", "57", "58", "61", "62", "64"]
# Values printed by Eval Ship's rank_signal.score on rank-calibration.json b607539e (#130865).
PARITY = {"all-70": 58.15477184830902, "ramp": 64.36743436486118}


def rows_for(skills):
    return {i: {"public": v} for i, v in skills.items()}


def write_run(out, drop=(), worse=None):
    scores = {}
    ids = {}
    for n, bid in enumerate(IDS):
        if bid in drop:
            continue
        for k in range(40):
            key = f"hf-{bid}-{k}"
            ids[key] = bid
            scores[key] = float(k >= (worse or {}).get(bid, 0) and (k + n) % 5 != 0)
    run = {"model": "example/fake", "items_manifest_sha256": "synthetic",
           "loader": {"PV-HF": {"benchmark_ids": ids}},
           "families": {"PV-HF": {"mean": 100 * sum(scores.values()) / len(scores), "se": 1., "n": len(scores)}}}
    atomic_write_json(out / "yardstick.json", run)
    atomic_write_json(out / "yardstick.items.json", {"PV-HF": scores})


def strip_rank(report):
    return {k: v for k, v in report.items() if k != "near_top_relative_order"}


class RankOrderTests(unittest.TestCase):
    def setUp(self):
        self.cal = direction.load_rank_calibration()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def cli(self, out, *extra):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), patch("urllib.request.OpenerDirector.open", side_effect=AssertionError):
            code = main(["direction", "--out", str(out), "--refs", str(FIXTURE), "--json", *extra])
        return code, json.loads(stdout.getvalue()), (out / "direction.md").read_text()

    def test_shipped_calibration_matches_full_feature_ids(self):
        self.assertEqual(list(self.cal["weights"]), IDS)
        full = json.loads((direction.refs.REFS_DIR / "hf-calibration.json").read_text())["full"]["weights"]
        self.assertEqual(list(full), IDS)

    def test_exact_parity_with_rank_signal_and_verify_semantics(self):
        flat = {i: 70.0 for i in IDS}
        ramp = {i: 40.0 + 3 * n for n, i in enumerate(IDS)}
        self.assertEqual(direction.near_top_order(rows_for(flat))["rank_score"], PARITY["all-70"])
        self.assertEqual(direction.near_top_order(rows_for(ramp))["rank_score"], PARITY["ramp"])
        same = direction.near_top_order(rows_for(flat), rows_for(flat))
        self.assertEqual(same["parent"], {"available": True, "delta": 0.0, "direction": "tie"})
        for i in IDS:
            up = dict(flat, **{i: flat[i] + 1})
            self.assertGreaterEqual(direction.rank_score(up, self.cal), direction.rank_score(flat, self.cal) - 1e-12)
            self.assertGreaterEqual(direction.near_top_order(rows_for(up), rows_for(flat))["parent"]["delta"], -1e-12)
        bad = copy.deepcopy(self.cal)
        bad["weights"]["20"] = -0.01
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            direction.rank_score(flat, bad)
        with self.assertRaisesRegex(ValueError, "exactly the 18"):
            direction.rank_score({**flat, "extra": 1.}, self.cal)

    def test_missing_and_nonfinite_features_refuse_only_the_rank_field(self):
        flat = {i: 70.0 for i in IDS}
        missing = rows_for(flat)
        missing["57"]["public"] = None
        del missing["64"]
        result = direction.near_top_order(missing)
        self.assertFalse(result["available"])
        self.assertIn("missing public skills for benchmark IDs 57, 64", result["reason"])
        self.assertNotIn("rank_score", result)
        for value in (math.nan, math.inf, -math.inf, True):
            result = direction.near_top_order(rows_for(dict(flat, **{"30": value})))
            self.assertFalse(result["available"])
            self.assertIn("finite numbers", result["reason"])
        parent = direction.near_top_order(rows_for(flat), missing)
        self.assertTrue(parent["available"])
        self.assertFalse(parent["parent"]["available"])
        self.assertIn("57, 64", parent["parent"]["reason"])

    def test_calibration_digest_mismatch_refuses(self):
        tampered = self.root / "rank-calibration.json"
        tampered.write_text(json.dumps(dict(self.cal, intercept_centered=0.0), indent=2) + "\n")
        result = direction.near_top_order(rows_for({i: 70.0 for i in IDS}), calibration_path=tampered)
        self.assertEqual(result["reason"], "not computed: rank calibration digest mismatch")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            direction.load_rank_calibration(tampered)
        out = self.root / "run"
        out.mkdir()
        write_run(out)
        _, good, _ = self.cli(out)
        with patch.object(direction, "RANK_CALIBRATION_PATH", tampered):
            code, result, markdown = self.cli(out)
        self.assertEqual(code, 0)
        self.assertEqual(strip_rank(result), strip_rank(good))
        self.assertIn("rank calibration digest mismatch", markdown)

    def test_cli_complete_missing_and_parent(self):
        out, parent = self.root / "run", self.root / "parent"
        out.mkdir(), parent.mkdir()
        write_run(out)
        code, result, markdown = self.cli(out)
        self.assertEqual(code, 0)
        rank = result["near_top_relative_order"]
        self.assertTrue(rank["available"] and result["positions"]["HF DI Full"]["available"])
        skills = {i: result["benchmarks"][i]["public"] for i in IDS}
        self.assertEqual(rank["rank_score"], direction.rank_score(skills, self.cal))
        self.assertEqual(rank["calibration_sha256"], direction.RANK_CALIBRATION_SHA256)
        self.assertIn("top-band ordering signal only", rank["label"])
        self.assertIn("44/55", rank["label"])
        self.assertIn("236/300", rank["label"])
        self.assertIn("51–100", rank["label"])
        line = [s for s in markdown.splitlines() if s.startswith(direction.RANK_TITLE)]
        self.assertEqual(len(line), 1)
        self.assertIn(f"rank score {rank['rank_score']:.2f}", line[0])
        # The calibrated point estimate and interval are reported unchanged and separately.
        full = result["positions"]["HF DI Full"]
        self.assertEqual(full, direction.hf_prediction(result["benchmarks"], json.loads(
            (direction.refs.REFS_DIR / "hf-calibration.json").read_text())["full"]) | {
            k: full[k] for k in ("rank_range", "leader", "gap_to_leader")})

        write_run(parent, worse={"57": 10})
        code, paired, markdown = self.cli(out, "--parent", str(parent), "--margin", "0.5")
        self.assertEqual(code, 0)
        self.assertEqual(paired["near_top_relative_order"]["rank_score"], rank["rank_score"])
        versus = paired["near_top_relative_order"]["parent"]
        self.assertEqual(versus["direction"], "peer_above")
        self.assertGreater(versus["delta"], 0)
        self.assertIn(f"above the parent by {versus['delta']:+.2f}", markdown)

        write_run(out, drop=("57",))
        code, missing, markdown = self.cli(out)
        self.assertEqual(code, 0)
        self.assertFalse(missing["near_top_relative_order"]["available"])
        self.assertIn("benchmark IDs 57", missing["near_top_relative_order"]["reason"])
        self.assertIn(f"{direction.RANK_TITLE} (top-band ordering signal only): not computed: missing", markdown)
        self.assertFalse(missing["positions"]["HF DI Full"]["available"])


if __name__ == "__main__":
    unittest.main()
