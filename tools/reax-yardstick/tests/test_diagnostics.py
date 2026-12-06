"""Offline diagnostic fixtures with byte pins for scoring and direction output."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from reax_yardstick.__main__ import main
from reax_yardstick.common import read_json

REFS = Path(__file__).parent / "fixtures/direction-refs.json"


def pair(rid, label="A"):
    q = {"type": "choice", "instructions": "Pick one", "criteria": {"A": "red", "B": "blue"}}
    return ({"state": "sample", "questions": {"q": q}, "_evaluation": {"run_id": rid}},
            {"id": rid, "answers": {"q": label}})


def response(choice="A", p=.75):
    return {"answers": {"q": {"type": "choice", "choice": choice, "probabilities": {"A": p, "B": 1-p}}}}


def exercise_cli(out, probe):
    pairs = [pair("first"), pair("second", "B")]
    loaders = {"PV-HF": {"indexed": 2, "loaded": 2, "missing": [], "hash_mismatch": [],
                         "benchmark_ids": {"first": "25", "second": "25"}}}
    execution = {"kit_commit": "fixture", "engine": {"name": "vLLM", "version": "fixture", "served_model": "synthetic"},
                 "dtype": "bf16", "max_model_len": 2, "gpus": [], "gpu_scope": "fixture", "python_version": "fixture",
                 "capture": "fixture"}
    args = ["run", "--model", "synthetic/model", "--engine-url", "http://example.invalid", "--families", "PV-HF",
            "--concurrency", "1", "--out", str(out)]
    calls = []

    def transport(request, timeout):
        data = json.loads(request.data)
        if "messages" in data:
            calls.append(data["messages"][-1]["content"])
            result = {"tokens": [10, 11, 12]}
        elif "logprob_token_ids" in data:
            result = {"choices": [{"finish_reason": "length",
                                   "logprobs": {"top_logprobs": [{"token_id:1": 0., "token_id:2": -1.}]}}]}
        else:
            result = {"tokens": [{"A": 1, "B": 2}[data["prompt"]]]}
        return io.BytesIO(json.dumps(result).encode())

    with ExitStack() as stack:
        for ctx in (redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()),
                    patch("reax_yardstick.run.load_all", return_value=({"PV-HF": pairs}, loaders)),
                    patch("reax_yardstick.provenance.collect_engine", return_value=execution),
                    patch("reax_yardstick.run.utc_now", return_value="fixture-time"),
                    patch("urllib.request.urlopen", side_effect=transport)):
            stack.enter_context(ctx)
        assert main(args) == 3
        assert len(calls) == 2
        if probe:
            assert main(args + ["--symmetry", "2"]) == 3
            assert len(calls) == 4
            assert main(args + ["--symmetry", "2"]) == 3
            assert len(calls) == 4
            before = read_json(out / "yardstick.json")
            assert main(["score", "--out", str(out)]) == 0
            assert read_json(out / "yardstick.json")["diagnostics"] == before["diagnostics"]
            assert main(args) == 3  # restore run-mode metadata for the base byte comparison
        assert main(["direction", "--out", str(out), "--refs", str(REFS)]) == 0
    return calls


def legacy_hashes(out):
    hashes = {}
    for name in ("summary.md", "yardstick.items.json", "yardstick.json", "direction.json", "direction.md"):
        raw = (out / name).read_bytes()
        if name in {"yardstick.json", "direction.json"}:
            fields = json.loads(raw)
            fields.pop("diagnostics", None)
            fields.pop("near_top_relative_order", None)  # the added rank field; everything else stays byte-identical
            raw = (json.dumps(fields, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
        elif name == "direction.md":
            raw = re.sub(rb"\n\nNear-top relative-order comparison[^\n]*", b"", raw.split(b"\n## Diagnostics\n")[0])
            raw = re.sub(rb"\n\nPV-HF rank support covers [^\n]*", b"", raw, count=1)
        hashes[name] = sha256(raw).hexdigest()
    return hashes


class DiagnosticsTests(unittest.TestCase):
    def test_acquisition_rescore_direction_and_base_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            calls = exercise_cli(out, True)
            self.assertNotEqual(calls[0], calls[2])
            diag = read_json(out / "yardstick.json")["diagnostics"]
            self.assertEqual(diag, read_json(out / "direction.json")["diagnostics"])
            fam = diag["families"]["PV-HF"]
            self.assertEqual(fam["coverage"]["full_denominator_accuracy"], .5)
            self.assertEqual(fam["coverage"]["tokenized_prompts"], 2)
            self.assertTrue(fam["coverage"]["context_limit_below_longest"])
            self.assertEqual(fam["symmetry"]["flip_share"], 1.)
            self.assertEqual(fam["symmetry"]["flip_se"], 0.)
            self.assertEqual(fam["symmetry"]["paired_questions"], 2)
            self.assertAlmostEqual(fam["symmetry"]["mean_tv"], .4621171572600098)
            self.assertIn("Served context limit is below", (out / "direction.md").read_text())
            self.assertEqual(legacy_hashes(out), BASE_HASHES)

    def test_ece_brier_signed_gap_binary_and_ordinal(self):
        from reax_yardstick.diagnostics import calibration, correct_and_observations
        req, gold = pair("x")
        req["questions"].update(y={"type": "noul"}, z={"type": "score"})
        gold["answers"].update(y=False, z=2)
        res = response(p=.8)
        res["answers"].update(y={"noul": .8}, z={"score": "2", "probabilities": {"1": 0., "2": 1.}})
        credit, obs = correct_and_observations(req, gold, res, False)
        self.assertAlmostEqual(credit, 2/3)
        c = calibration(obs)
        self.assertAlmostEqual(c["ece_15"], .2)  # .8 confidence vs .5 accuracy in same bin
        self.assertAlmostEqual(c["confidence_minus_accuracy"], .2)
        self.assertAlmostEqual(c["brier"], (.08 + 1.28) / 3)
        self.assertEqual(c["mean_top_probability_wrong"], .8)
        self.assertIsNone(calibration(obs[:1])["mean_top_probability_wrong"])
        self.assertLess(calibration(obs[:1])["confidence_minus_accuracy"], 0)
        self.assertIsNone(calibration([])["ece_15"])

    def test_error_counts_denominators_telemetry_and_legacy(self):
        from reax_yardstick.diagnostics import family_report
        from reax_yardstick.readout import Client
        client = Client("http://example.invalid", "synthetic")
        client.observe("/tokenize", {"messages": []}, {"tokens": [1, 2], "num_truncated_tokens": 1})
        self.assertEqual(client.failure_kind, "truncated")
        client.observe("/v1/completions", {}, {"choices": [{"finish_reason": "content_filter"}]})
        self.assertEqual(client.failure_kind, "refused")
        pairs = [pair(str(i)) for i in range(7)]
        pairs[-1][0]["questions"]["q"]["criteria"] = {str(i): str(i) for i in range(51)}
        rows = {"0": {"status": "ok", "response": response()},  # legacy, no lengths
                "1": {"status": "ok", "failure_kind": "truncated", "response": response(), "prompt_token_lengths": [81]},
                "2": {"status": "error", "error": "HTTP 400: option count unsupported"},
                "3": {"status": "error", "error": "refused by model"},
                "4": {"status": "error", "error": "connection refused"},
                "5": {"status": "error", "error": "maximum context length exceeded"}}
        result = family_report("PV-HF", pairs, 8, rows, {}, 0, 80)
        c = result["coverage"]
        for key in ("truncated", "unsupported", "refused", "errored", "context_exceeded", "missing", "not_loaded", "answered"):
            self.assertEqual(c[key], 1, key)
        self.assertEqual(c["full_denominator_accuracy"], 1/8)
        self.assertEqual(c["max_options"], 51)
        self.assertEqual(c["share_over_50_options"], 1/7)
        self.assertEqual(c["tokenized_prompts"], 1)
        self.assertTrue(c["context_limit_below_longest"])
        self.assertEqual(result["calibration"]["questions"], 1)
        self.assertIsNone(result["symmetry"]["flip_share"])

    def test_semantic_keys_binary_scores_and_clustered_se(self):
        from reax_yardstick import symmetry
        req, gold = pair("sample")
        req["questions"]["q"]["criteria"] = {"positive": "good", "negative": "bad"}
        req["questions"].update(binary={"type": "noul"}, level={"type": "score", "criteria": ["bad", "good"]})
        changed, maps = symmetry.permute(req, gold, "hf")
        for key in ("q", "binary", "level"):
            self.assertTrue(all(k == v for k, v in maps[key].items()))
        positional, pos_gold = pair("pos")
        positional["questions"]["q"]["criteria"]["B"] = "all of the above"
        pos_req, pos_maps = symmetry.permute(positional, pos_gold, "hf")
        self.assertEqual(positional, pos_req)
        self.assertEqual(pos_maps, {})
        self.assertEqual(list(changed["questions"]["binary"]["criteria"]), ["true", "false"])
        self.assertEqual(list(changed["questions"]["level"]["criteria"]), ["1", "0"])
        original = {"answers": {"q": {"choice": "positive", "probabilities": {"positive": .8, "negative": .2}}}}
        flipped = {"answers": {"q": {"choice": "negative", "probabilities": {"negative": .7, "positive": .3}}}}
        f, d = symmetry.compare(original, flipped, maps, False)
        self.assertEqual(f, [1])
        self.assertAlmostEqual(d[0], .5)
        self.assertEqual(symmetry.compare(original, original, maps, False), ([False], [0.]))
        avg, se = symmetry.paired_stats([[1], [0, 0]])
        self.assertAlmostEqual(avg, 1/3)
        self.assertAlmostEqual(se, 4/9)
        self.assertIsNone(symmetry.paired_stats([[1, 1]])[1])
        self.assertEqual(symmetry.sample([pair("b"), pair("a")], 1), symmetry.sample([pair("a"), pair("b")], 1))

    def test_quantization_and_mixed_captures(self):
        from reax_yardstick import diagnostics as d, provenance
        for quant in ("NVFP4", "INT4", "AWQ 4-bit"):
            self.assertIn(d.FORMAT_WARNING, d.serving_warnings({"dtype": "BF16", "weight_quantization": quant})[0])
        self.assertEqual(d.serving_warnings({"dtype": "bf16", "weight_quantization": "fp8"}), [])
        self.assertEqual(d.serving_warnings({}), [])
        captures = [{"dtype": "torch.bfloat16"}, {"dtype": "fp8", "engine": {"served_model": "example/fake-INT4"}}]
        self.assertEqual(len(d.serving_warnings({"captures": captures})), 2)
        with patch.object(provenance, "_engine_get", return_value={"data": [{"id": "test", "dtype": "bf16",
                    "max_model_len": 512, "quantization_config": {"config_groups": {"g": {"weights": {"num_bits": 4}}}}}]}):
            observed = provenance.collect_engine("http://example.invalid", "test", "", "1", None, None, False)
            self.assertIn(d.FORMAT_WARNING, d.serving_warnings(observed)[0])
        self.assertEqual(provenance.weight_format({"quantization_config": {"quant_method": "awq", "bits": 4}}), "awq 4-bit")

    def test_public_dev_renderer_preserves_semantics_and_idk(self):
        from reax_yardstick import own, symmetry
        try:
            v5 = own.reference_scorer()
        except ValueError:
            self.skipTest("PV-OWN optional dependency unavailable")
        question = {"instructions": "Choose one", "criteria": {"red": "red option", "blue": "blue option"}, "expected": "red"}
        item = {"id": "test", "state": "synthetic", "idk": True, "questions": [question]}
        original = v5.render_question(item["state"], question, True)
        req = {"state": item["state"], "questions": [vars(original)]}
        changed, maps = symmetry.permute(req, {"id": "test", "item": item}, "own")
        q = changed["questions"][0]
        self.assertNotEqual(q["keys"], original.keys)
        self.assertEqual(set(q["keys"]), set(original.keys))
        for code, key in zip(q["codes"], q["keys"]):
            self.assertIn(f"{code}: {question['criteria'].get(key, v5.IDK_TEXT)}", q["user"])
        p = {"probs": {"red": .8, "blue": .1, "idk": .1}}
        self.assertEqual(symmetry.compare(p, p, maps, True), ([False], [0.]))

# direction.* golden hashes moved with the top-weighted `full` calibration f55bfba2 (4 Dec 2026); only the validation line changes.
BASE_HASHES = {
    "summary.md": "a65d94fb1c6e732dc9c6748dab35c59ced7e7b98d6918a9ecc65ef73fcabbb57",
    "yardstick.items.json": "708b6243c198059fd52c890595384fec6514c47706d44727c4852286d8409f67",
    "yardstick.json": "26db4a753c7bfb4c8d34f9877550558ff7f8d984de4a3ac3d87f44bf973a3d5f",
    "direction.json": "7f7f6ff0c2b36fc3275dff13b196b8235eee7c95a6a92538335703a673401f32",
    "direction.md": "7ce53ca69bd97ad9d1eca1d12b15e63fcd18055a2f3fd15261f7252ed41684e3",
}
