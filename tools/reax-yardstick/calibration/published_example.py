"""Render a model's published public skills directly; no fabricated items or denominators."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reax_yardstick import direction, direction_refs, provenance
from reax_yardstick.common import atomic_write_json, atomic_write_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="sieve-31b-v3")
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--reax-index", required=True, type=Path)
    parser.add_argument("--crossindex", type=Path, default=direction_refs.REFS_DIR/"crossindex.json")
    parser.add_argument("--architecture", choices=["dense", "moe"], help="architecture of the selected model")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    idx, snapshot = direction_refs.pinned_hf_index(args.index)
    entrant = next((row for row in [*idx["models"], idx["jev"]] if row["engine"] == args.model), None)
    if entrant is None:
        parser.error(f"unknown model {args.model!r} in the {snapshot['date']} HF snapshot. "
                     "Use --model with a model ID from that snapshot.")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"refs.json"
        atomic_write_json(path, {"schema_version":1,"hf_index":str(args.index.resolve()),
                                 "reax_index":str(args.reax_index.resolve())})
        board, refs, notes = direction_refs.load_references(path)
    notes.insert(0, "Published-score example. Inputs are HF's published public skills, with no kit or model execution. "
                    "Item counts, kit scores and sampling SEs are unavailable. The estimated position uses the "
                    "other entries on the pinned HF board. The JevBench reference distribution has no model IDs. This illustration uses the fitted coefficients and is in-sample.")
    board["entries"] = [r for r in board["entries"] if r["id"] != args.model]
    rows = {i:{"score":None, "n":None, "se":None, "public":v["public"], "public_se":None,
               "sample_noise":0., "indicative_only":False, "kind":"public-test", "metric_basis":"published HF public skill"}
            for i,v in direction_refs.benchmark_scores(entrant["benchmarks"]).items() if v["public"] is not None}
    cal = json.loads((direction_refs.REFS_DIR/"hf-calibration.json").read_text())
    run = {"model":args.model,"provenance":{**provenance.unknown_run(None),
                                            "capture":"published aggregate illustration; no local model run"}}
    params = entrant["meta"].get("served_params")
    report = direction.make_report(run, rows, cal, board, refs, notes, args.crossindex,
                                   params / 1e9 if params else None, args.architecture, entrant["v03"]["pub"])
    args.out.mkdir(parents=True,exist_ok=True)
    atomic_write_json(args.out/"direction.json",report)
    atomic_write_text(args.out/"direction.md",direction.md(report))
    print(f"{len(rows)} public benchmarks, {len(report['largest_gaps'])} weighted private twins")


if __name__ == "__main__":
    main()
