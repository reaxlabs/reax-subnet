"""Synthetic, offline regression tests for direction, sampling and acquisition metadata."""
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from calibration import published_example
from reax_yardstick import direction, direction_refs, hf_metrics, items, provenance, run
from reax_yardstick.__main__ import main
from reax_yardstick.common import atomic_write_json

FIXTURE = Path(__file__).parent / "fixtures/direction-refs.json"
VALIDATION = {"n": 20, "providers": 10, "top_n": 5, "top_cut": 75., "nested_lopo_rmse": 1.,
              "rmse_bootstrap95": [.5, 2.], "top_kendall_b": .4, "top_kendall_bootstrap95": [0., .9],
              "abs_error_q95": 2.}
CAL = {"index_sha256": "synthetic", "full": {"intercept": 50., "weights": {"25": .25, "28": .2},
                                              "validation": VALIDATION}, "benchmarks": {}}
CAL["public_level_features"] = ["25", "28"]
CAL["public"] = CAL["full"]
for bid, weight in [("25", .2), ("28", .1)]:
    CAL["benchmarks"][bid] = {"name": "Benchmark "+bid, "chance": .25, "metric": "accuracy",
                               "public_profile":{"slope":1., "intercept":0., "residual_sd":4.},
                               "full_weight":weight, "twin":{"slope":.1, "intercept":30., "residual_sd":2.}}


class TestDirection(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        atomic_write_json(self.out/"hf-calibration.json", CAL)
        self.patch = patch.object(direction_refs, "REFS_DIR", self.out)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        scores = {str(i):float(i%5 != 0) for i in range(31)}
        self.scores = {"PV-HF":scores}
        self.run = {"model":"example/fake", "items_manifest_sha256":"synthetic",
                    "loader":{"PV-HF":{"benchmark_ids":{k:"25" if k=="0" else "28" for k in scores}}},
                    "families":{"PV-HF":{"mean":100*sum(scores.values())/len(scores),"se":5., "n":31}}}
        atomic_write_json(self.out/"yardstick.json",self.run)
        atomic_write_json(self.out/"yardstick.items.json",self.scores)

    def test_cli_writes_both_formats_and_ranks_weighted_gaps(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), patch("urllib.request.OpenerDirector.open", side_effect=AssertionError):
            self.assertEqual(main(["direction","--out",str(self.out),"--refs",str(FIXTURE),"--json"]),0)
        result = json.loads(stdout.getvalue())
        self.assertEqual(result,json.loads((self.out/"direction.json").read_text()))
        markdown = (self.out/"direction.md").read_text()
        self.assertIn("Largest gaps to #1",markdown)
        self.assertIn("not estimated", markdown)
        self.assertEqual(set(result["positions"]), {"HF DI Full", "JevBench"})
        self.assertEqual(result["component_coverage"], direction.AA_COVERAGE)
        for text in (stdout.getvalue(), markdown):
            self.assertEqual(text.count(direction.AA_COVERAGE), 1)
            self.assertNotRegex(text.replace(direction.AA_COVERAGE, ""), r"(?i)\bAA\b|aa_public|artificial analysis")
        box = [line for line in markdown.splitlines() if line.startswith(">")]
        self.assertLessEqual(len(box), 5)
        self.assertIn("Benchmark 28", box[2])
        self.assertIn(direction.PRIVATE_NOTE, box[-1])
        self.assertLess(markdown.index("What to work on"), markdown.index("Progress toward #1 on all three"))
        self.assertIn("synthetic public-only fixture",markdown)

        self.assertEqual(["25","28"],result["largest_gaps"])
        a,b = (result["benchmarks"][key] for key in ("25","28"))
        self.assertEqual(a["expected_combined"], a["expected_private"])
        self.assertIn("Expected combined [interval]", markdown)
        self.assertIn("90.00 / 81.00 / 95.00", markdown)
        self.assertEqual(13.,a["impact"]["estimate"])
        self.assertEqual(a["references"]["reax-1.4"]["public"],85.)
        self.assertIsNone(a["se"])
        self.assertTrue(a["indicative_only"])
        self.assertFalse(b["indicative_only"])
        self.assertIsNone(a["public_score_warning"])
        self.assertIn(direction.PUBLIC_WARNING,markdown)
        self.assertEqual(b["public_score_warning"],direction.PUBLIC_WARNING)
        for obj in [a["impact"], b["expected_private"], result["positions"]["HF DI Full"],
                    result["positions"]["HF DI Full"]["gap_to_leader"]]:
            self.assertLess(obj["interval"][0],obj["estimate"])
            self.assertGreater(obj["interval"][1],obj["estimate"])
        self.assertEqual(result["positions"]["HF DI Full"]["rank_range"],[1,3])
        self.assertTrue(all(f["kind"]=="public-test" for f in result["families"].values()))
        self.assertEqual(b["kind"],"public-test")
        self.assertEqual(result["provenance"]["engine"]["version"],"unknown")

    def test_cli_writes_versioned_forecast_for_matching_revision(self):
        self.run["revision"] = "1" * 40
        atomic_write_json(self.out / "yardstick.json", self.run)
        forecast_path = self.out / "forecast.json"
        forecast = {
            "schema": "hfdi-forecast/1",
            "kind": "estimated_hfdi_full",
            "evaluation_version": "hfdi-full-forecast-v4-sv3-d1-2c771ebe",
            "source_kind": "archive_replay",
            "repo": self.run["model"],
            "revision": self.run["revision"],
            "base_family": "gemma4-31b",
            "score": 72.89916888645458,
            "support": {"cells": 166, "requests": 6720, "projection_sha256": direction.HFDI_FORECAST_PROJECTION},
            "evidence": dict(direction.HFDI_FORECAST_PINS, native_unit_receipt_sha256="a" * 64,
                             native_pools_sha256="b" * 64, native_archive_index_sha256="c" * 64),
        }

        def write_forecast():
            raw = json.dumps(forecast, sort_keys=True, separators=(",", ":")).encode()
            atomic_write_json(forecast_path, dict(forecast, content_sha256=hashlib.sha256(raw).hexdigest()))

        write_forecast()
        argv = ["direction", "--out", str(self.out), "--refs", str(FIXTURE),
                "--hfdi-forecast", str(forecast_path), "--json"]
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(main(argv), 0)
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["hfdi_forecast"]["score"], forecast["score"])
        self.assertEqual(set(result["positions"]), {"HF DI Full", "JevBench"})
        self.assertIn("forecast v4 (historical archive): 72.90", (self.out / "direction.md").read_text())

        atomic_write_json(forecast_path, dict(forecast, content_sha256="0" * 64))
        with self.assertRaisesRegex(SystemExit, "content digest mismatch"):
            main(argv)
        forecast["support"]["projection_sha256"] = "d" * 64
        write_forecast()
        with self.assertRaisesRegex(SystemExit, "missing its frozen D1 support"):
            main(argv)
        forecast["support"]["projection_sha256"] = direction.HFDI_FORECAST_PROJECTION
        forecast["evidence"]["scorer_sha256"] = "d" * 64
        write_forecast()
        with self.assertRaisesRegex(SystemExit, "provenance does not match"):
            main(argv)
        forecast["evidence"]["scorer_sha256"] = direction.HFDI_FORECAST_PINS["scorer_sha256"]
        forecast["base_family"] = 123
        write_forecast()
        with self.assertRaisesRegex(SystemExit, "no resolved base family"):
            main(argv)
        forecast["base_family"] = "gemma4-31b"
        forecast["evidence"]["native_archive_index_sha256"] = int("3" * 64)
        write_forecast()
        with self.assertRaisesRegex(SystemExit, "provenance does not match"):
            main(argv)
        forecast["evidence"]["native_archive_index_sha256"] = "c" * 64
        forecast["revision"] = "2" * 40
        write_forecast()
        with self.assertRaisesRegex(SystemExit, "model or revision differs"):
            main(argv)

    def test_public_check_excludes_target_and_respects_sampling_margin(self):
        def check(scores, noise=0.):
            rows = {i: {"public": score, "sample_noise": noise} for i, score in scores.items()}
            direction.compare(rows, CAL, [{"id": "leader"}])
            return rows["28"]["public_upper_line"], rows["28"]["public_score_warning"]

        self.assertEqual(check({"25": 86., "28": 87.}), (96., None))  # typical top model
        self.assertEqual(check({"25": 70., "28": 90.}, 4.), (80., direction.PUBLIC_WARNING))
        self.assertEqual(check({"25": 70., "28": 90.}, 5.), (80., None))  # exactly on the line
        self.assertEqual(check({"25": 70., "28": 80.}), (80., None))
        self.assertEqual(check({"25": None, "28": 100.}), (None, None))
        self.assertEqual(check({"28": 100.}), (None, None))

    def test_incomplete_sample_shows_measured_score_and_withholds_estimate(self):
        self.run["loader"]["PV-HF"]["benchmark_ids"]["failed"] = "25"
        atomic_write_json(self.out/"yardstick.json",self.run)
        out = direction.write_direction(self.out,FIXTURE)
        self.assertEqual(out["benchmarks"]["25"]["score"],0)
        self.assertIsNone(out["benchmarks"]["25"]["public"])
        self.assertFalse(out["positions"]["HF DI Full"]["available"])

    def test_legacy_mapping_and_unavailable_families(self):
        self.run["loader"] = {}
        self.run["items_manifest_sha256"] = "fake-manifest"
        with patch.object(items,"load_index",return_value=[{"id":k,"catalog_id":25} for k in self.scores["PV-HF"]]), \
                patch.object(items,"manifest",return_value={"manifest_sha256":"fake-manifest"}):
            rows = direction.aggregate_run(self.run,self.scores["PV-HF"],CAL)
        self.assertEqual(rows["25"]["n"],31)
        self.assertIsNotNone(rows["25"]["public"])
        self.assertEqual(direction.aggregate_run({"model":"fake"}, {},CAL),{})

    def test_jevbench_gates_and_propagates_uncertainty(self):
        path = self.out / "crossindex.json"
        spec = {"cohort": "jevbench_open_dense25to32_pub65", "target": "jevbench_capability",
                "features": ["full"], "coefficients": {"full": -2.}, "intercept": 125.,
                "error": {"residual_quantiles": {"p025": -3., "p975": 3.}},
                "source_status": "synthetic", "rank_board": "test", "rank_reference_scores": [50.,35.,21.,9.],
                "feature_training_min": {"full": 46.}, "feature_training_max": {"full": 60.}}
        atomic_write_json(path, {"schema_version": 2, "models": {"jevbench": spec}})
        hf = {"available": True, "estimate": 50., "interval": [45.,55.]}
        public = {"available": True, "estimate": 70., "interval": [65.,75.]}
        for size in (25, 32):
            pos = direction.jev_position(hf, public, size, "dense", path)
            self.assertTrue(pos["extrapolated_interval"])
            self.assertFalse(pos["extrapolated_point"])
            self.assertEqual(pos["estimate"], 25.)
            self.assertEqual(pos["interval"], [12.,38.])
            self.assertEqual(pos["rank_range"], [2,4])
            self.assertEqual(pos["gap_to_leader"]["interval"], [12.,38.])
        for size, arch in [(24.99,"dense"), (32.01,"dense"), (31,"moe")]:
            self.assertEqual(direction.jev_position(hf, public, size, arch, path)["reason"], direction.OUTSIDE)
        for size, arch in [(None,"dense"), (31,None)]:
            self.assertFalse(direction.jev_position(hf, public, size, arch, path)["available"])
        for point, low in [(64.,60.), (68.,64.)]:
            status = direction.jev_position(hf, dict(public, estimate=point, interval=[low,74.]), 30, "dense", path)
            self.assertFalse(status["available"])
            self.assertNotIn("estimate", status)
        self.assertFalse(direction.jev_position(hf, {"available":False}, 30, "dense", path)["available"])
        clipped = direction.jev_position(dict(hf, interval=[0.,100.]), public, 31, "dense", path)
        self.assertEqual(clipped["interval"], [0.,100.])
        self.assertEqual(direction.jev_position(dict(hf, estimate=0., interval=[0.,5.]), public, 31, "dense", path)["estimate"], 100.)
        self.assertEqual(direction.jev_position(dict(hf, estimate=99., interval=[90.,100.]), public, 31, "dense", path)["estimate"], 0.)

    def test_crossindex_rejects_other_index_even_without_an_eligible_model(self):
        path = self.out / "crossindex.json"
        atomic_write_json(path, {"schema_version": 2, "models": {"jevbench": {}, "other": {}}})
        with self.assertRaisesRegex(ValueError, "only the jevbench index key"):
            direction.write_direction(self.out, FIXTURE)

    def test_corrupt_snapshot_rejected_before_use_or_cache(self):
        payload = b'{"value":3}'
        sha = hashlib.sha256(payload).hexdigest()
        url = "https://example.invalid/fixture"
        with patch.object(direction_refs,"urlopen",return_value=io.BytesIO(b"{}")):
            with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
                direction_refs.pinned_json(url,sha,self.out)
        self.assertFalse((self.out/"reax-yardstick").exists())
        with patch.object(direction_refs,"urlopen",return_value=io.BytesIO(payload)):
            self.assertEqual(direction_refs.pinned_json(url,sha,self.out),{"value":3})
        (self.out/"reax-yardstick"/(sha+".json")).write_bytes(b"{}")
        with patch.object(direction_refs,"urlopen",side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
                direction_refs.pinned_json(url,sha,self.out)

    def test_pinned_board_extraction_additional_engine_and_no_double_conversion(self):
        index = {"models":[{"engine":"a", "name":"A", "v03":{"v":75.},
                            "benchmarks":{"25":{"skill":.89, "combined":1.001, "private_eq":.768}}}],
                 "jev":{"engine":"b", "name":"B", "v03":{"v":65.},
                        "benchmarks":{"25":{"skill":0., "combined":.42}}}}
        atomic_write_json(self.out/"options.json",{"schema_version":1,"hf_index":"board.json","hf_engines":["b"]})
        with patch.object(direction_refs,"pinned_json",return_value=index):
            _, refs, notes = direction_refs.load_references(self.out/"options.json")
        self.assertAlmostEqual(refs[0]["benchmarks"]["25"]["private"],100.1)
        self.assertAlmostEqual(refs[0]["benchmarks"]["25"]["private_test"],76.8)
        self.assertEqual(refs[1]["benchmarks"]["25"],{"public":0.,"private":42.})
        self.assertTrue(notes)

    def test_reax_leader_is_also_the_default_reax_reference(self):
        index = {
            "models": [{"engine": "reax-1.4", "name": "REAX 1.4", "v03": {"v": 74.78},
                        "benchmarks": {"25": {"skill": .75, "combined": .7, "private_eq": .65}}}],
            "jev": {"engine": "jev", "name": "Jev", "v03": {"v": 60}, "benchmarks": {}},
        }
        historical = {"benchmarks": {"25": {"skill": .8}}}
        with patch.object(direction_refs, "pinned_json", side_effect=[index, historical]) as load:
            _, references, notes = direction_refs.load_references()
        load.assert_called_once()
        self.assertEqual([reference["id"] for reference in references], ["reax-1.4"])
        self.assertEqual(references[0]["benchmarks"]["25"]["private_test"], 65.)
        self.assertEqual(notes, [])

        options = self.out / "options.json"
        atomic_write_json(options, {"schema_version": 1, "reax_index": "reax.json"})
        with patch.object(direction_refs, "pinned_json", side_effect=[index, historical]):
            _, references, notes = direction_refs.load_references(options)
        self.assertEqual([reference["id"] for reference in references], ["reax-1.4", "reax-1.4-public-0.3"])
        self.assertEqual(notes, [])

    def test_custom_reax_reference_survives_reax_leader_promotion(self):
        index = {
            "models": [{"engine": "reax-1.4", "name": "REAX 1.4", "v03": {"v": 74.78},
                        "benchmarks": {"25": {"skill": .75, "combined": .7, "private_eq": .65}}},
                       {"engine": "karpo", "name": "Karpo", "v03": {"v": 73.86}, "benchmarks": {}}],
            "jev": {"engine": "jev", "name": "Jev", "v03": {"v": 60}, "benchmarks": {}},
        }
        custom = {"id": "reax-1.4", "name": "REAX 1.4", "source": "https://example.invalid/my-run",
                  "benchmarks": {"25": {"public": 80.}}}
        options = self.out / "options.json"
        atomic_write_json(options, {"schema_version": 1, "references": [custom]})
        with patch.object(direction_refs, "pinned_json", return_value=index) as load:
            _, references, notes = direction_refs.load_references(options)
        load.assert_called_once()
        self.assertEqual([r["id"] for r in references], ["reax-1.4", "reax-1.4-custom"])
        self.assertEqual(references[1]["supplied_id"], "reax-1.4")
        self.assertEqual(references[1]["source"], custom["source"])
        self.assertEqual(references[1]["name"], "REAX 1.4 (custom reference)")
        self.assertNotEqual(references[0]["name"], references[1]["name"])
        self.assertEqual(references[1]["benchmarks"], custom["benchmarks"])
        self.assertEqual(len(notes), 1)
        self.assertIn("reax-1.4-custom", notes[0])
        # With a different leader the supplied ID is kept as before.
        index["models"][0]["v03"]["v"] = 70.
        with patch.object(direction_refs, "pinned_json", return_value=index):
            _, references, notes = direction_refs.load_references(options)
        self.assertEqual([r["id"] for r in references], ["karpo", "reax-1.4"])
        self.assertEqual(notes, [])

    def test_custom_alias_picks_unused_id_and_true_duplicates_still_fail(self):
        index = {
            "models": [{"engine": "reax-1.4", "name": "REAX 1.4", "v03": {"v": 74.78}, "benchmarks": {}},
                       {"engine": "karpo", "name": "Karpo", "v03": {"v": 73.86}, "benchmarks": {}}],
            "jev": {"engine": "jev", "name": "Jev", "v03": {"v": 60}, "benchmarks": {}},
        }
        refs = [{"id": "reax-1.4", "name": "REAX 1.4", "source": "https://example.invalid/a", "benchmarks": {}},
                {"id": "reax-1.4-custom", "name": "Mine", "source": "https://example.invalid/b", "benchmarks": {}}]
        options = self.out / "options.json"
        atomic_write_json(options, {"schema_version": 1, "references": refs})
        with patch.object(direction_refs, "pinned_json", return_value=index):
            _, references, notes = direction_refs.load_references(options)
        self.assertEqual([r["id"] for r in references], ["reax-1.4", "reax-1.4-custom-2", "reax-1.4-custom"])
        self.assertEqual(references[1]["supplied_id"], "reax-1.4")
        self.assertEqual(references[1]["source"], "https://example.invalid/a")
        self.assertIn("reax-1.4-custom-2", notes[0])
        atomic_write_json(options, {"schema_version": 1, "references": [refs[0], dict(refs[0])]})
        with patch.object(direction_refs, "pinned_json", return_value=index):
            with self.assertRaisesRegex(ValueError, "unique"):
                direction_refs.load_references(options)

    def test_explicit_historical_comparator_keeps_supplied_ids(self):
        index = {
            "models": [{"engine": "reax-1.4", "name": "REAX 1.4", "v03": {"v": 74.78}, "benchmarks": {}}],
            "jev": {"engine": "jev", "name": "Jev", "v03": {"v": 60}, "benchmarks": {}},
        }
        supplied = [{"id": ref_id, "name": "My comparison", "source": "https://example.invalid/run",
                     "benchmarks": {}} for ref_id in ("reax-1.4-public-0.3", "reax-1.4-public-0.3-2")]
        options = self.out / "options.json"
        atomic_write_json(options, {"schema_version": 1, "references": supplied, "reax_index": "reax.json"})
        with patch.object(direction_refs, "pinned_json", side_effect=[index, {"benchmarks": {}}]):
            _, references, _ = direction_refs.load_references(options)
        self.assertEqual(references[0]["id"], "reax-1.4")
        self.assertEqual(references[1:3], supplied)
        self.assertEqual(references[3]["id"], "reax-1.4-public-0.3-3")
        self.assertEqual(references[3]["name"], "REAX 1.4 Public (0.3)")

    def test_published_example_reports_unknown_model(self):
        args = ["published_example.py", "--model", "missing", "--index", "hf.json", "--reax-index", "reax.json",
                "--out", str(self.out)]
        index = {"models": [{"engine": "karpo-decision-31b"}], "jev": {"engine": "jev"}}
        errors = io.StringIO()
        with patch("sys.argv", args), contextlib.redirect_stderr(errors), \
             patch.object(direction_refs, "pinned_hf_index", return_value=(index, {"date": "2026-12-04"})):
            with self.assertRaises(SystemExit) as result:
                published_example.main()
        self.assertEqual(result.exception.code, 2)
        self.assertIn("unknown model 'missing' in the 2026-12-04 HF snapshot", errors.getvalue())
        self.assertFalse((self.out / "direction.json").exists())

    def test_pinned_hf_index_accepts_exact_previous_snapshot_only(self):
        previous, current, corrupt = (self.out / name for name in ("previous.json", "current.json", "corrupt.json"))
        previous.write_bytes(b'{"edition":"previous"}')
        current.write_bytes(b'{"edition":"current"}')
        corrupt.write_bytes(b'{"edition":"previous" }')
        sha = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (previous, current)}
        snapshots = {sha[current]: {"revision": "c"*40, "date": "2026-12-04", "url": "u-current", "sha256": sha[current]},
                     sha[previous]: {"revision": "p"*40, "date": "2026-11-21", "url": "u-previous", "sha256": sha[previous]}}
        with patch.multiple(direction_refs, HF_SNAPSHOTS=snapshots, HF_SHA256=sha[current]):
            self.assertEqual(direction_refs.pinned_hf_index(previous),
                             ({"edition": "previous"}, snapshots[sha[previous]]))
            self.assertEqual(direction_refs.pinned_hf_index(current)[1]["date"], "2026-12-04")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                direction_refs.pinned_hf_index(corrupt)

    def test_report_names_snapshot_and_explains_wide_rank(self):
        report = {"board": {"revision": "979dc721e2d52a5f7005739304116c199c5c7b73", "snapshot_date": "2026-12-04",
                            "sha256": "2d369db9"},
                  "references": [{"id": "reax-1.4", "name": "REAX 1.4", "full": 74.78}],
                  "positions": {"HF DI Full": {"available": True, "rank_range": [1, 56]},
                                "JevBench": {"available": True, "rank_range": [2, 4]}}}
        text = "\n".join(direction.snapshot_lines(report))
        self.assertIn("score snapshot 2026-12-04, Space revision 979dc721", text)
        self.assertIn("REAX 1.4 at 74.78 Full", text)
        self.assertIn("HF DI Full rank range 1–56 spans 56 places", text)
        self.assertNotIn("JevBench rank range", text)
        self.assertIn("does not resolve an exact rank", text)
        report["positions"]["HF DI Full"]["rank_range"] = [90, 101]
        text = "\n".join(direction.snapshot_lines(report))
        self.assertIn("rank range 90–101 spans 12 places. The fit does not resolve an exact rank", text)
        self.assertNotIn("top group", text)
        report["board"] = {"source": "offline"}
        report["positions"]["HF DI Full"]["rank_range"] = [1, 3]
        self.assertEqual(direction.snapshot_lines(report), [])

    def test_provenance_in_both_reports_and_resumes(self):
        request = {"state":"synthetic","questions":{"q":{"type":"choice"}},"_evaluation":{"run_id":"s"}}
        gold = {"id":"s","answers":{"q":"a"}}
        loaded = {"PV-HF":[(request,gold)]}
        planned = {"PV-HF":{"indexed":1,"benchmark_ids":{"s":"25"},"missing":[],"hash_mismatch":[]}}
        journals = self.out/"PV-HF"
        journals.mkdir()
        (journals/"results.jsonl").write_text(json.dumps({"run_id":"s","status":"ok","response":{"answers":{"q":{"choice":"a"}}}})+"\n")
        with patch.object(provenance,"_engine_get",side_effect=[{"version":"mock-v"},{"data":[{"id":"fake","max_model_len":99}]}]), \
                patch.object(provenance,"_command",return_value="GPU, test-uuid, 100"), \
                patch.object(provenance,"kit_commit",return_value="fake-commit"):
            captured = provenance.collect_engine("http://localhost:8000","fake","","","bfloat16",None,False)
        run.build_report(loaded,self.out,"fake",None,{},planned,"manifest",captured)
        result = direction.write_direction(self.out,FIXTURE)
        prov = result["provenance"]
        self.assertEqual(prov,json.loads((self.out/"yardstick.json").read_text())["provenance"])
        self.assertEqual((prov["engine"]["version"],prov["max_model_len"],prov["dtype"]),("mock-v",99,"bfloat16"))
        self.assertEqual(prov["gpus"],[{"name":"GPU","uuid":"test-uuid","driver":"100"}])
        self.assertEqual(prov["kit_commit"],"fake-commit")
        self.assertTrue(prov["python_version"])
        self.assertEqual(len(prov["item_set_hashes"]["families"]["PV-HF"]),64)
        self.assertEqual(provenance.merge_capture(captured,{**captured,"dtype":"fp8"})["dtype"],"mixed")

    def test_deterministic_sample_and_content_hash_check(self):
        rows = []
        suite = self.out/"selected-rows.jsonl"
        with suite.open("w") as f:
            for i in range(12):
                rid = str(i)
                row = {"_evaluation":{"run_id":rid,"payload_sha256":"fake"}, "state":"synthetic",
                       "questions":{}, "expected":{}}
                raw = json.dumps(row)
                f.write(raw+"\n")
                rows.append(dict(catalog_id=str(i//6),group_id=str(i//2),run_id=rid,upstream_file=suite.name,
                                 upstream_row_sha256=hashlib.sha256(raw.encode()).hexdigest(),payload_sha256="fake",
                                 track="synthetic"))
        roster = self.out/"roster.csv"
        def write(entries):
            with roster.open("w",newline="") as f:
                w = csv.DictWriter(f,fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(entries)
        write(rows)
        sample = items.hf_benchmark_sample(2,roster)
        write(reversed(rows))
        self.assertEqual(sample,items.hf_benchmark_sample(2,roster))
        self.assertEqual(len(sample),4)
        self.assertEqual(len({r["group_id"] for r in sample.values()}),4)
        pairs, rep = items.load_di_sample(sample,[suite])
        self.assertEqual(len(pairs),4)
        self.assertEqual(rep["hash_mismatch"],[])
        rid = next(iter(sample))
        sample[rid]["upstream_row_sha256"] = "wrong"
        _, rep = items.load_di_sample(sample,[suite])
        self.assertEqual(rep["hash_mismatch"],[rid])

    def test_run_and_score_with_expanded_roster(self):
        suite = self.out / "selected-rows.jsonl"
        rid = "example"
        raw = json.dumps({"_evaluation": {"run_id": rid, "payload_sha256": "p"}, "state": "test",
                          "questions": {"q": {"type": "choice"}}, "expected": {"q": "a"}})
        suite.write_text(raw + "\n")
        sample = {rid: {"run_id": rid, "catalog_id": "25", "track": "fake", "upstream_file": suite.name,
                        "payload_sha256": "p", "upstream_row_sha256": hashlib.sha256(raw.encode()).hexdigest()}}
        folder = self.out / "run"
        args = ["run", "--engine-url", "http://example.invalid", "--families", "PV-HF",
                "--di-suite", str(suite), "--hf-per-benchmark", "10", "--model", "org/fake",
                "--engine-version", "fixture", "--dtype", "bf16", "--max-model-len", "8192", "--out", str(folder)]
        reply = {"answers": {"q": {"choice": "a"}}}
        with patch.object(items, "hf_benchmark_sample", return_value=sample), \
                patch("reax_yardstick.run.answer_row", return_value=reply) as answer, \
                patch.object(provenance, "_engine_get", side_effect=AssertionError), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(args), 3)  # Only the explicitly selected HF family ran.
            self.assertEqual(main(args), 3)
            self.assertEqual(main(["score", "--out", str(folder), "--di-suite", str(suite)]), 0)
            self.assertEqual(answer.call_count, 1)
        body = json.loads((folder/"yardstick.json").read_text())
        self.assertIn("TUNE", body["note"])
        self.assertEqual(body["provenance"]["engine"]["version"], "fixture")
        self.assertEqual(body["provenance"]["item_set_hashes"]["scored_families"],
                         body["provenance"]["item_set_hashes"]["families"])
        out = direction.write_direction(folder, FIXTURE)
        self.assertEqual(out["benchmarks"]["25"]["public"], 100.)
        self.assertEqual(out["provenance"]["max_model_len"], 8192)

    def test_positive_class_f1_uses_designated_track(self):
        pairs, journals, tracks, ids = [], [], {}, {}
        for i, track in enumerate(["iSarcasmEval-A-En", "iSarcasmEval-A-En", "iSarcasmEval-C-En"]):
            rid = str(i)
            pairs.append(({"questions": {"x": {"type": "noul"}}}, {"id": rid, "answers": {"x": True}}))
            journals.append({"run_id": rid, "status": "ok", "response": {"answers": {"x": {"noul": int(i == 0)}}}})
            ids[rid] = "40"
            tracks[rid] = track
        metric = hf_metrics.f1_metrics(pairs, journals, ids, tracks)["40"]
        self.assertEqual(metric["eligible_n"], 2)
        self.assertAlmostEqual(metric["score"], 100 * 2/3)

    def test_macro_f1_uses_confusion_counts(self):
        pairs, journal, mapping = [],[],{}
        for i,(target,guess) in enumerate([("a","a"),("a","a"),("b","a")]):
            rid = str(i)
            pairs.append(({"questions":{"q":{"type":"choice"}}},{"id":rid,"answers":{"q":target}}))
            journal.append({"run_id":rid,"status":"ok","response":{"answers":{"q":{"choice":guess}}}})
            mapping[rid] = "41"
        metric = hf_metrics.f1_metrics(pairs,journal,mapping,{})["41"]
        self.assertAlmostEqual(metric["score"],40.)
        self.assertEqual(metric["n"],3)
        self.assertGreater(metric["se"],0.)
