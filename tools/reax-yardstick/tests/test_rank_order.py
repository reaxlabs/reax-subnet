"""Near-top relative-order field: Eval Ship rank_signal parity, refusals and unchanged existing output."""
import contextlib
import copy
import hashlib
import io
import json
import math
from pathlib import Path
from random import Random
from statistics import mean
import tempfile
import unittest
from unittest.mock import patch

from reax_yardstick import direction, items
from reax_yardstick.__main__ import main
from reax_yardstick.common import atomic_write_json

FIXTURE = Path(__file__).parent / "fixtures/direction-refs.json"
IDS = ["20", "21", "23", "25", "28", "29", "30", "32", "43", "44", "45", "50", "56", "57", "58", "61", "62", "64"]
# Values printed by Eval Ship's rank_signal.score on rank-calibration.json b607539e (#130865).
PARITY = {"all-70": 58.15477184830902, "ramp": 64.36743436486118}


def rows_for(skills):
    return {i: {"public": v} for i, v in skills.items()}


def write_run(out, drop=(), worse=None, manifest=None, content="a" * 64, rename=None):
    """Finished run on the shipped manifest with verified, fully scored PV-HF support (the paired preconditions)."""
    scores = {}
    ids = {}
    for n, bid in enumerate(IDS):
        if bid in drop:
            continue
        for k in range(40):
            key = f"hf-{bid}-{k}"
            key = (rename or {}).get(key, key)
            ids[key] = bid
            scores[key] = float(k >= (worse or {}).get(bid, 0) and (k + n) % 5 != 0)
    support = {"PV-HF": content}
    run = {"model": "example/fake", "revision": "b" * 40,
           "items_manifest_sha256": manifest or items.manifest()["manifest_sha256"],
           "weights_declared": dict(items.WEIGHTS),
           "loader": {"PV-HF": {"benchmark_ids": ids, "indexed": len(scores), "loaded": len(scores),
                                "source": "expanded public TUNE roster"}},
           "families": {"PV-HF": {"mean": 100 * sum(scores.values()) / len(scores), "se": 1., "n": len(scores)}},
           "provenance": {"item_set_hashes": {"families": support, "scored_families": dict(support)}}}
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
        self.assertNotIn("paired_direction", rank)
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
        self.assertEqual(paired["paired_comparison"]["status"], "ok")
        self.assertIn(f"above the parent by {versus['delta']:.2f}.", markdown)
        self.assertNotIn("parent by +", markdown)

        write_run(out, drop=("57",))
        code, missing, markdown = self.cli(out)
        self.assertEqual(code, 0)
        self.assertFalse(missing["near_top_relative_order"]["available"])
        self.assertIn("benchmark IDs 57", missing["near_top_relative_order"]["reason"])
        self.assertIn(f"{direction.RANK_TITLE} (top-band ordering signal only): not computed: missing", markdown)
        self.assertFalse(missing["positions"]["HF DI Full"]["available"])

    def test_paired_sampling_direction_is_reported_next_to_point_estimate(self):
        out, parent = self.root / "run", self.root / "parent"
        out.mkdir(), parent.mkdir()
        write_run(out)
        write_run(parent, worse={"57": 10})
        cases = {
            "above": ((1, 2), "above zero"),
            "below": ((-2, -1), "below zero"),
            "crosses": ((-1, 2), "includes zero"),
            "touches_low": ((0, 2), "includes zero"),
            "touches_high": ((-2, 0), "includes zero"),
            "tied": ((0, 0), "includes zero"),
        }
        for case, (bounds, text) in cases.items():
            with self.subTest(case):
                interval = {"available": True, "bounds": bounds, "indicative_only": True,
                            "constant_resamples": bounds[0] == bounds[1]}
                with patch.object(direction, "paired_rank_interval", return_value=interval):
                    code, report, markdown = self.cli(out, "--parent", str(parent), "--margin", "0.5")
                self.assertEqual(code, 0)
                rank = report["near_top_relative_order"]
                expected = case if case in {"above", "below"} else "unresolved"
                self.assertEqual(rank["paired_direction"], {
                    "status": expected, "unit": "yardstick_rank_score_points",
                    "basis": "paired_public_case_sampling_interval", "comparison": "run_minus_parent",
                })
                self.assertEqual(rank["parent"]["direction"], "peer_above")
                self.assertEqual(rank["sampling_resolution"]["paired_interval"]["bounds"], list(bounds))
                summary = next(line for line in markdown.splitlines() if line.startswith(direction.RANK_TITLE))
                self.assertIn(text, summary)
                if expected == "unresolved":
                    delta = rank["parent"]["delta"]
                    verdict = direction.PAIRED_RANK_DIRECTION_TEXT[expected]
                    self.assertIn(f"estimated delta versus parent {delta:+.2f} rank-score points. {verdict}", summary)
                    self.assertEqual(summary.count(verdict), 1)
                    self.assertNotIn("above the parent by", summary)
                self.assertIn("Indicative only.", markdown)
                self.assertEqual("constant across these resamples" in markdown, bounds[0] == bounds[1])

    def test_cli_parent_requires_paired_pv_hf_support(self):
        """#130961: complete 18-feature runs on different support must not get a parent rank comparison."""
        out, parent = self.root / "run", self.root / "parent"
        out.mkdir(), parent.mkdir()
        write_run(out)
        _, alone, _ = self.cli(out)
        score = alone["near_top_relative_order"]["rank_score"]

        def compare(**kwargs):
            write_run(parent, worse={"57": 10}, **kwargs)
            code, result, markdown = self.cli(out, "--parent", str(parent), "--margin", "0.5")
            self.assertEqual(code, 0)
            rank = result["near_top_relative_order"]
            self.assertTrue(rank["available"])
            self.assertEqual(rank["rank_score"], score)  # the standalone 18-feature score is retained
            return result, rank, markdown

        cases = {
            "manifest": ({"manifest": "c" * 64}, "same shipped item manifest"),
            "scored IDs": ({"rename": {"hf-57-3": "hf-57-other"}}, "PV-HF item content or selected IDs differ"),
            "content": ({"content": "d" * 64}, "PV-HF item content or selected IDs differ"),
        }
        for name, (kwargs, reason) in cases.items():
            with self.subTest(name):
                result, rank, markdown = compare(**kwargs)
                self.assertEqual(result["paired_comparison"]["status"], "unavailable")
                self.assertEqual(rank["parent"]["available"], False)
                self.assertEqual(rank["paired_direction"]["status"], "unavailable")
                self.assertNotIn("delta", rank["parent"])
                self.assertIn(reason, rank["parent"]["reason"])
                self.assertIn(reason, result["paired_comparison"]["reason"])
                line = [s for s in markdown.splitlines() if s.startswith(direction.RANK_TITLE)][0]
                self.assertIn(f"rank score {score:.2f}, parent not compared:", line)
                self.assertNotIn("the parent by", line)
                self.assertIn("Yardstick rank-score delta is unavailable", line)

        # #130972: malformed or self-inconsistent parents remove only the optional parent comparison.
        def corrupt(edit):
            write_run(parent, worse={"57": 10})
            run, scores = (json.loads((parent / f).read_text()) for f in ("yardstick.json", "yardstick.items.json"))
            edit(run, scores)
            atomic_write_json(parent / "yardstick.json", run)
            atomic_write_json(parent / "yardstick.items.json", scores)
            code, result, markdown = self.cli(out, "--parent", str(parent), "--margin", "0.5")
            self.assertEqual(code, 0)
            self.assertEqual(strip_rank(result)["positions"], alone["positions"])
            rank = result["near_top_relative_order"]
            self.assertEqual(rank["rank_score"], score)
            self.assertFalse(rank["parent"]["available"])
            self.assertNotIn("the parent by", markdown)
            return rank["parent"]["reason"]

        def null_metrics(run, scores):
            run["hf_sample_metrics"] = None

        def array_scores(run, scores):
            scores["PV-HF"] = list(scores["PV-HF"].values())

        def count_mismatch(run, scores):
            scores["PV-HF"].pop("hf-57-3")
            run["families"]["PV-HF"]["n"] = len(scores["PV-HF"]) + 1

        self.assertIn("malformed (AttributeError)", corrupt(null_metrics))
        self.assertIn("not scored in both runs", corrupt(array_scores))
        self.assertIn("PV-HF item content or selected IDs differ", corrupt(count_mismatch))

        # #130980: equal bytes, IDs and per-benchmark counts, but two items swap benchmark (or track) labels.
        a, b = IDS[0], IDS[1]

        def swap_benchmarks(run, scores):
            ids = run["loader"]["PV-HF"]["benchmark_ids"]
            ids[f"hf-{a}-1"], ids[f"hf-{b}-1"] = b, a

        def swap_tracks(run, scores):
            run["loader"]["PV-HF"]["tracks"] = {rid: ("A" if rid == f"hf-{a}-2" else None)
                                                for rid in scores["PV-HF"]}

        # #130992: a zero parent metric denominator must not abort the run's own report.
        def zero_metric(run, scores):
            run["hf_sample_metrics"] = {a: {"score": 0., "se": None, "n": 0, "eligible_n": 0}}

        self.assertIn("benchmark or track assignments differ", corrupt(swap_benchmarks))
        self.assertIn("benchmark or track assignments differ", corrupt(swap_tracks))
        self.assertIn(f"metric count for benchmark {a} is not a positive integer", corrupt(zero_metric))

        # Matched support: unchanged comparison, unsigned magnitude in prose, signed delta in JSON.
        result, rank, markdown = compare()
        self.assertEqual(result["paired_comparison"]["status"], "ok")
        self.assertEqual(rank["parent"]["direction"], "peer_above")
        self.assertGreater(rank["parent"]["delta"], 0)
        self.assertIn(f"above the parent by {rank['parent']['delta']:.2f}.", markdown)
        write_run(parent)
        _, tie, markdown = self.cli(out, "--parent", str(parent), "--margin", "0.5")
        self.assertEqual(tie["near_top_relative_order"]["parent"]["direction"], "tie")
        self.assertIn(f"rank score {score:.2f}, tied with the parent.", markdown)
        write_run(parent)
        write_run(out, worse={"57": 10})
        _, below, markdown = self.cli(out, "--parent", str(parent), "--margin", "0.5")
        versus = below["near_top_relative_order"]["parent"]
        self.assertEqual(versus["direction"], "peer_below")
        self.assertLess(versus["delta"], 0)
        self.assertIn(f"below the parent by {-versus['delta']:.2f}.", markdown)


class RankSamplingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.roster = self.root / "tune.csv"

    def write_pair(self, *, groups=16, variants=True, missing=False, source="expanded public TUNE roster"):
        ids, tracks, a, b = {}, {}, {}, {}
        roster = ["run_id,catalog_id,track,group_id"]
        for bid in IDS:
            if missing and bid == "30":
                continue
            for group in range(groups):
                for variant in range(2 if variants and bid == "28" and group == 0 else 1):
                    rid = f"example-{bid}-{group}-{variant}"
                    ids[rid], tracks[rid] = bid, "example"
                    roster.append(f"{rid},{bid},example,case-{group:02}")
                    a[rid] = float(bid != "28" or group < 8)
                    b[rid] = float(bid != "28" or group >= 8)
        self.roster.write_text("\n".join(roster) + "\n")
        for name, scores in (("peer", a), ("parent", b), ("identical", a)):
            out = self.root / name
            out.mkdir(exist_ok=True)
            support = {"PV-HF": "a" * 64}
            run = {"model": f"example/{name}", "items_manifest_sha256": items.manifest()["manifest_sha256"],
                   "weights_declared": dict(items.WEIGHTS), "provenance": {
                       "item_set_hashes": {"families": support, "scored_families": support}},
                   "families": {"PV-HF": {"n": len(scores), "mean": 100 * mean(scores.values())}},
                   "loader": {"PV-HF": {"source": source, "benchmark_ids": ids, "tracks": tracks,
                                        "indexed": len(scores), "loaded": len(scores)}}}
            atomic_write_json(out / "yardstick.json", run)
            atomic_write_json(out / "yardstick.items.json", {"PV-HF": scores})

    def cli(self, name="peer", parent=None, *, pin=None):
        out = self.root / name
        args = ["direction", "--out", str(out), "--refs", str(FIXTURE), "--json"]
        if parent:
            args += ["--parent", str(self.root / parent), "--margin", "0.5"]
        stdout = io.StringIO()
        pin = pin or hashlib.sha256(self.roster.read_bytes()).hexdigest()
        with contextlib.redirect_stdout(stdout), patch.object(items, "TUNE_ROSTER", self.roster), \
                patch.object(direction, "RANK_ROSTER_SHA256", pin), \
                patch("urllib.request.OpenerDirector.open", side_effect=AssertionError):
            self.assertEqual(main(args), 0)
        parsed = json.loads(stdout.getvalue())
        self.assertEqual(parsed, json.loads((out / "direction.json").read_text()))
        return parsed["near_top_relative_order"], (out / "direction.md").read_text()

    def test_paired_interval_is_grouped_clipped_deterministic_and_swap_symmetric(self):
        self.write_pair()
        rank, md = self.cli(parent="parent")
        self.assertGreater(rank["parent"]["delta"], 0)
        self.assertEqual(rank, self.cli(parent="parent")[0])
        resolution = rank["sampling_resolution"]
        self.assertEqual(resolution["benchmarks"]["28"], {
            "scored_rows": 17, "case_groups": 16, "effective_case_groups": 17**2 / 19})
        interval = resolution["paired_interval"]
        self.assertIn("95% paired public-case resampling interval for the delta", md)
        self.assertTrue(interval["indicative_only"])

        # Benchmark 28 flips at 50% chance. The other skills are identical in both runs.
        # One case has two rows and both must travel together. Compute the endpoints
        # directly from the sampled integer row counts.
        rng = Random("reax-yardstick-rank-cases-v1")
        weight = direction.load_rank_calibration()["weights"]["28"]
        others_before = IDS.index("28")
        oracle = []
        for _ in range(2000):
            for _ in range(others_before):
                rng.choices(range(16), k=16)
            sample = rng.choices(range(16), k=16)
            left = sum((2 if i == 0 else 1) for i in sample if i < 8)
            n = 16 + sample.count(0)
            oracle.append(weight * 100 * (2 * left / n - 1))
            for _ in IDS[others_before + 1:]:
                rng.choices(range(16), k=16)
        expected = sorted(oracle)
        lo, hi = interval["bounds"]
        self.assertAlmostEqual(lo, expected[50], places=12)
        self.assertAlmostEqual(hi, expected[-51], places=12)
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)
        swapped = self.cli("parent", "peer")[0]
        self.assertEqual(swapped["parent"]["delta"], -rank["parent"]["delta"])
        self.assertEqual(swapped["sampling_resolution"]["paired_interval"]["bounds"], [-hi, -lo])

        identical, md = self.cli(parent="identical")
        self.assertEqual(identical["parent"]["direction"], "tie")
        interval = identical["sampling_resolution"]["paired_interval"]
        self.assertEqual(interval["bounds"], [0, 0])
        self.assertTrue(interval["constant_resamples"])
        self.assertIn("constant across these resamples", md)

    def test_support_only_and_interval_refusals(self):
        self.write_pair(groups=15)
        alone, md = self.cli()
        self.assertNotIn("paired_interval", alone["sampling_resolution"])
        self.assertIn("PV-HF rank support covers 18/18 benchmarks (15–16 scored rows per benchmark)", md)
        paired, md = self.cli(parent="parent")
        self.assertTrue(paired["parent"]["available"])
        interval = paired["sampling_resolution"]["paired_interval"]
        # Fifteen groups with one doubled variant have fewer than 15 effective groups.
        self.assertFalse(interval["available"])
        self.assertIn("28 (14.2)", interval["reason"])
        self.assertIn("Paired sampling interval unavailable", md)
        bad_pin = self.cli(parent="parent", pin="b" * 64)[0]
        self.assertIn("digest mismatch", bad_pin["sampling_resolution"]["paired_interval"]["reason"])

        self.write_pair()
        self.roster.write_text(self.roster.read_text().replace("example-28-0-1,28,example,case-00\n", ""))
        incomplete = self.cli(parent="parent")[0]
        self.assertTrue(incomplete["parent"]["available"])
        self.assertIn("absent from the pinned TUNE case roster",
                      incomplete["sampling_resolution"]["paired_interval"]["reason"])

        self.write_pair(source="frozen")
        frozen = self.cli(parent="parent")[0]
        self.assertTrue(frozen["parent"]["available"])
        self.assertIn("no verified within-benchmark case groups",
                      frozen["sampling_resolution"]["paired_interval"]["reason"])

        self.write_pair(missing=True)
        missing, md = self.cli(parent="parent")
        self.assertFalse(missing["available"])
        self.assertIn("benchmark IDs 30", missing["reason"])
        self.assertIn("PV-HF rank support covers 17/18 benchmarks", md)
        self.assertNotIn("paired_interval", missing["sampling_resolution"])

        self.write_pair()
        path = self.root / "parent" / "yardstick.json"
        parent = json.loads(path.read_text())
        parent["loader"]["PV-HF"]["tracks"]["example-20-0-0"] = "different"
        atomic_write_json(path, parent)
        mismatch = self.cli(parent="parent")[0]
        self.assertFalse(mismatch["parent"]["available"])
        self.assertIn("track assignments differ", mismatch["parent"]["reason"])
        self.assertNotIn("paired_interval", mismatch["sampling_resolution"])

    def test_equal_aggregate_scores_can_have_paired_sampling_variation(self):
        # Eight winning and eight losing groups have the same total at equal group sizes.
        self.write_pair(variants=False)
        rank, _ = self.cli(parent="parent")
        self.assertEqual(rank["parent"]["direction"], "tie")
        interval = rank["sampling_resolution"]["paired_interval"]
        self.assertFalse(interval["constant_resamples"])
        lo, hi = interval["bounds"]
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)


if __name__ == "__main__":
    unittest.main()
