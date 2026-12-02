"""Describe public measurements and their estimated distance from published references."""
from collections import defaultdict
import math
from pathlib import Path
from statistics import mean, stdev

from . import direction_refs as refs
from . import items, provenance
from .common import atomic_write_json, atomic_write_text, read_json

MEMORISATION = "public score above the private trend: possible memorisation; it will not carry to HF DI"
TOP_WARNING = ("Public-item estimates at the top are weak. On 96 open models the published HF Public "
               "and Full scores had Kendall τ = 0.48. Full includes private new-domain decisions.")
SAMPLE_HINT = ("For more items, rerun with --hf-per-benchmark 100 --di-suite <suite> in a new --out directory. "
               "Each benchmark is limited by the number of pinned public case groups.")


def bounded(x):
    return min(100., max(0., x))


def interval(x, radius):
    return [bounded(x-radius), bounded(x+radius)]


def summary(values):
    return {"score": mean(values) if values else None, "n": len(values),
            "se": stdev(values)/math.sqrt(len(values)) if len(values)>1 else None}


def aggregate_run(run, scores, calibration):
    loader = run.get("loader", {}).get("PV-HF", {})
    ids = loader.get("benchmark_ids")
    if ids is None:  # Older runs contain item scores but no per-run lookup.
        ids = {r["id"]: str(r["catalog_id"]) for r in items.load_index("PV-HF")}
        if run.get("items_manifest_sha256") != items.manifest()["manifest_sha256"] and scores:
            raise ValueError("legacy run needs its matching item manifest")
    grouped = defaultdict(list)
    for rid,value in scores.items():
        if rid not in ids or not isinstance(value, (int,float)) or not 0 <= value <= 1:
            raise ValueError("unrecognised PV-HF item or invalid item score")
        grouped[str(ids[rid])].append(100*value)
    planned = defaultdict(int)
    # Legacy reports record missing IDs but do not distinguish every failed item by id.
    if loader.get("benchmark_ids") is not None:
        for i in ids.values():
            planned[str(i)] += 1
    result = {}
    for i in sorted(set(grouped) | set(planned), key=int):
        values = grouped[i]
        row = summary(values)
        row.update(n_selected=planned.get(i), indicative_only=len(values)<30, kind="public-test",
                   public=None, public_se=None, public_interval=None, sample_noise=None, metric_basis="unavailable")
        result[i] = row
        if not values:
            continue
        bench = calibration["benchmarks"].get(i, {})
        metric = bench.get("metric")
        chance = bench.get("chance")
        native = run.get("hf_sample_metrics", {}).get(i)
        if metric == "accuracy":
            native = row
        elif metric == "case exact accuracy":
            native = summary([100. if v == 100. else 0. for v in values])
        if not native or native["n"] != native.get("eligible_n", len(values)) or chance is None or chance >= 1:
            row["metric_basis"] = "HF metric unavailable from scored items"
            continue
        if planned.get(i, len(values)) != len(values):
            row["metric_basis"] = "incomplete sample; HF counts unanswered items"
            continue
        if loader.get("benchmark_ids") is None:
            quality = run.get("quality", {}).get("PV-HF", {})
            if any(quality.get(k) for k in ("n_error", "n_unscorable", "n_missing")) or any(
                    loader.get(k) for k in ("missing","hash_mismatch")):
                row["metric_basis"] = "incomplete legacy sample; per-benchmark coverage unavailable"
                continue
        metric_n = native["n"]
        row["metric_n"] = metric_n
        row["indicative_only"] = metric_n < 30
        row["metric_basis"] = f"{metric} on {metric_n} public items"
        row["public"] = bounded((native["score"]-100*chance)/(1-chance))
        row["public_se"] = native["se"]/(1-chance) if native["se"] is not None else None
        # Endpoint observations and singletons must not give perfectly precise predictions.
        row["sample_noise"] = max(row["public_se"] or 0., 50/math.sqrt(metric_n)/(1-chance))
        row["public_interval"] = interval(row["public"], 1.96 * row["sample_noise"])
    return result


def compare(rows, calibration, references):
    gaps = []
    top = references[0]
    for i, row in rows.items():
        bench = calibration["benchmarks"].get(i, {})
        row.update(name=bench.get("name",i), hf_metric=bench.get("metric"), expected_private=None,
                   impact=None, memorisation_warning=None,
                   references={ref["id"]:ref.get("benchmarks", {}).get(i, {}) for ref in references})
        public, twin = row["public"], bench.get("twin")
        if public is None or twin is None:
            continue
        predicted = twin["intercept"] + twin["slope"]*public
        sd = twin["residual_sd"]
        radius = 1.96 * math.hypot(sd, twin["slope"]*row["sample_noise"])
        bounds = [predicted-radius, predicted+radius]
        row["expected_private"] = {"estimate":predicted, "interval":bounds}
        if public-predicted > 2*sd:
            row["memorisation_warning"] = MEMORISATION
        leader = row["references"][top["id"]].get("private")
        w = bench.get("full_weight",0.)
        if leader is not None and w > 0:
            row["impact"] = {"estimate":w*(leader-predicted), "full_weight":w,
                             "interval":[w*(leader-bounds[1]),w*(leader-bounds[0])]}
            gaps.append(i)
    return sorted(gaps, key=lambda i: (-rows[i]["impact"]["estimate"], int(i)))


def rank_range(bounds, scores):
    # Ordinal insertion; equal scores get the favourable boundary on the upper end.
    return [1+sum(s>bounds[1] for s in scores), 1+sum(s>=bounds[0] for s in scores)]


def position(estimate, bounds, board_scores, leader=None):
    leader = max(board_scores) if leader is None else leader
    return {"estimate":estimate, "interval":bounds, "rank_range":rank_range(bounds, board_scores),
            "leader":leader, "gap_to_leader": {"estimate":leader-estimate,
                                               "interval":[leader-bounds[1],leader-bounds[0]]}}


def hf_position(rows, full, board):
    weights = full["weights"]
    absent = [i for i in weights if i not in rows or rows[i]["public"] is None]
    if absent:
        return {"available":False, "reason":"missing public skills for benchmark IDs "+", ".join(absent)}
    point = full["intercept"]+sum(w*rows[i]["public"] for i,w in weights.items())
    # Add empirical out-of-provider error to an independent-benchmark sampling margin.
    se = math.sqrt(sum((w*rows[i]["sample_noise"])**2 for i,w in weights.items()))
    radius = full["validation"]["abs_error_q95"] + 1.96*se
    scores = [r["full"] for r in board["entries"]]
    return {"available":True, **position(bounded(point), interval(point,radius),scores)}


def cross_positions(hf, path):
    config = read_json(path, {"schema_version": 1, "models": {}})
    if config.get("schema_version") != 1:
        raise ValueError("crossindex.json needs schema_version 1")
    out = {}
    maps = {"AA DI": "aa_historical/hf_full", "JevBench": "jevbench_open_broad/hf_full"}
    for name, map_name in maps.items():
        spec = config["models"].get(map_name)
        if not spec or not hf["available"]:
            out[name] = {"available": False}
            continue
        if spec["features"] != ["full"] or not spec.get("source_status") or not spec.get("rank_board"):
            raise ValueError(f"{name} needs a sourced, single-feature HF Full map")
        offset = spec["intercept"]
        slope = spec["coefficients"]["full"]
        scores = spec["rank_reference_scores"]
        q = spec["error"]["residual_quantiles"]
        lower, upper = q["p025"], q["p975"]  # Signed residuals: actual minus predicted.
        training = [spec["feature_training_min"]["full"], spec["feature_training_max"]["full"]]
        if (not scores or not all(math.isfinite(x) for x in [slope, offset, lower, upper, *training, *scores])
                or lower > upper or training[0] > training[1]):
            raise ValueError(f"invalid {name} coefficients, error terms or board")
        low, high = sorted(offset + slope*x for x in hf["interval"])
        estimate_at_hf = offset + slope*hf["estimate"]
        bounds = [low + lower, high + upper]
        out[name] = {
            "available": True, **position(estimate_at_hf, bounds, scores),
            "map": map_name, "source": f"{spec['source_status']} · {spec['rank_board']}",
            "source_status": spec["source_status"], "rank_board": spec["rank_board"],
            "rank_note": spec["rank_note"], "validation": spec["error"],
            "training_full_range": training,
            "extrapolated_point": not training[0] <= hf["estimate"] <= training[1],
            "extrapolated_interval": hf["interval"][0] < training[0] or hf["interval"][1] > training[1],
            "board_n": len(scores),
        }
    return out


def make_report(run, rows, calibration, board, references, notes, cross_path):
    gaps = compare(rows, calibration, references)
    hf = hf_position(rows,calibration["full"],board)
    return {"schema_version":1, "model":run["model"], "revision":run.get("revision"),
            "provenance":run.get("provenance") or provenance.unknown_run(run.get("items_manifest_sha256")),
            "families":{f:{"kind":"public-test", **run.get("families", {}).get(f,{})} for f in items.FAMILIES},
            "benchmarks":rows, "largest_gaps":gaps, "validation":calibration["full"]["validation"],
            "positions":{"HF DI Full":hf, **cross_positions(hf,cross_path)},
            "references":[{k:v for k,v in r.items() if k != "benchmarks"} for r in references],
            "board":{k:v for k,v in board.items() if k not in ("entries","top_benchmarks")},
            "calibration_index_sha256":calibration["index_sha256"],
            "notes":[TOP_WARNING, SAMPLE_HINT, *notes]}


def fmt(x):
    return "—" if x is None else f"{x:.2f}"


def span(bounds):
    return f"[{fmt(bounds[0])}, {fmt(bounds[1])}]"


def estimate(value):
    return f"{fmt(value['estimate'])} {span(value['interval'])}" if value else "—"


def md(report):
    lines = [f"# Direction report · {report['model']}", "", *[s+"\n" for s in report["notes"]],
             "## Estimated position", "", "| Index | Score [interval] | Ordinal rank range | Gap to #1 [interval] |",
             "|---|---:|---:|---:|"]
    for name, pos in report["positions"].items():
        if pos["available"]:
            lo,hi = pos["rank_range"]
            label = name
            if pos.get("source_status"):
                edition = pos["source_status"].replace("historical_staged_", "historical ").replace("public_", "")
                label = f"{name} ({edition})"
            lines.append(f"| {label} | {estimate(pos)} | {lo}–{hi} | {estimate(pos['gap_to_leader'])} |")

        else:
            lines.append(f"| {name} | not available | — | {pos.get('reason','—')} |")
    for name, pos in report["positions"].items():
        if pos.get("source"):
            qualifier = (" The point extrapolates beyond the HF Full training range." if pos["extrapolated_point"]
                         else " Part of the interval extrapolates beyond the HF Full training range."
                         if pos["extrapolated_interval"] else "")
            restriction = ("Historical AA decision-model snapshot with unverified default filters." if name == "AA DI"
                           else "The comparison covers eligible open models and assumes the cost and latency caps are met.")
            training = pos["validation"]
            fit_size = (f" Fit on {training['n_models']} models from {training['n_providers']} providers."
                        if "n_models" in training and "n_providers" in training else "")
            lines.extend(["", f"{name} uses {pos['board_n']} reference scores. {restriction}{fit_size}{qualifier} "
                          f"HF Full training range {span(pos['training_full_range'])}.",
                          "Cross-index ranges are unbounded linear scenarios."])
    v = report["validation"]
    lines.extend(["", f"Provider-held-out validation on {v['n']} published entries ({v['providers']} publishers): "
                  f"RMSE {fmt(v['nested_lopo_rmse'])} {span(v['rmse_bootstrap95'])} Full points. "
                  f"Top-band Kendall τ-b {fmt(v['top_kendall_b'])} {span(v['top_kendall_bootstrap95'])} "
                  f"on {v['top_n']} entries at Full ≥ {v['top_cut']:.2f}. Brackets here are 95% publisher-bootstrap intervals.",
                  "", "Score ranges combine published-score validation error and estimated item sampling uncertainty. "
                  "Coverage on kit runs is unvalidated. Ordinal places count individual board entries. "
                  "HF also groups scores within 0.9 points of each group leader.",
                  "", "## Largest gaps to #1", "", "Positive values estimate recoverable Full points from one same-skill twin, "
                  "holding other benchmarks and new domains fixed. A range crossing zero leaves the direction uncertain.",
                  "", practice_direction(report), "", "| Benchmark | Expected Full-point gap [interval] | Evidence |", "|---|---:|---|"])
    rows = report["benchmarks"]
    for i in report["largest_gaps"]:
        row = rows[i]
        lines.append(f"| {row['name']} ({i}) | {estimate(row['impact'])} | {quality(row)} |")
    if not report["largest_gaps"]:
        lines.append("| No comparable private twins | — | — |")
    lines.extend(["", "## PV-HF benchmark breakdown", "",
                  "Kit score is mean item correctness (0–100). Public skill applies HF chance correction to the available "
                  "sample metric. Reference columns give published public skill / private twin (0–100). "
                  "A dash means unavailable. Private estimates use an approximate 95% prediction interval.",
                  "", "| Benchmark | Source | Kit score | n | SE | Sample public skill [interval] | Expected private [interval] | "
                  + " | ".join(r["name"] for r in report["references"])+" | Evidence |",
                  "|---|---|---:|---:|---:|---:|---:|"+"---:|"*len(report["references"])+"---|"])
    for i,row in sorted(rows.items(), key=lambda p:int(p[0])):
        ref_text = []
        for ref in report["references"]:
            vals = row["references"][ref["id"]]
            ref_text.append(f"{fmt(vals.get('public'))} / {fmt(vals.get('private'))}")
        evidence = quality(row)+" · "+row["metric_basis"]
        public_text = fmt(row["public"])
        if row.get("public_interval"):
            public_text += " " + span(row["public_interval"])
        if row.get("memorisation_warning"):
            evidence += " · "+row["memorisation_warning"]
        lines.append(f"| {row['name']} ({i}) | public-test | {fmt(row['score'])} | {row['n'] if row['n'] is not None else '—'} "
                     f"| {fmt(row['se'])} | {public_text} | {estimate(row['expected_private'])} | "
                     +" | ".join(ref_text)+f" | {evidence} |")
    lines.extend(["", "The public/private trend warning is a screening heuristic. Only HF measures the actual private twin.",
                  "", "## Families", ""])
    for name,row in report["families"].items():
        score = f"{fmt(row['mean'])} ± {fmt(row.get('se'))} SE, n={row.get('n')}" if row.get("mean") is not None else "no item scores"
        lines.append(f"- {name} · {row['kind']} · {score}")
    lines.extend(["", "## Reference sources", ""])
    lines.extend(f"- {r['name']} · {r['source']}" for r in report["references"])
    lines.extend(f"- {name} · {pos['source']}" for name,pos in report["positions"].items() if pos.get("source"))
    return "\n".join(lines)+"\n"


def practice_direction(report):
    rows = report["benchmarks"]
    for i in report["largest_gaps"]:
        row = rows[i]
        if row["impact"]["interval"][0] > 0 and not row["indicative_only"]:
            return (f"Start with {row['name']} ({i}). Its estimated deficit stays positive across the interval. "
                    "Check the decisions your model misses on independently sourced examples of that skill.")
    if report["largest_gaps"]:
        first = rows[report["largest_gaps"][0]]
        if first["impact"]["estimate"] > 0:
            return (f"Measure {first['name']} again on more independent examples before prioritising it. "
                    "The current sample size or interval leaves the largest apparent deficit uncertain.")
    return "There is no resolved positive deficit among the available private-twin comparisons."


def quality(row):
    if row["n"] is None:
        return "published aggregate"
    return "indicative only" if row["indicative_only"] else "sample"


def write_direction(out, refs_path=None):
    out = Path(out)
    run = read_json(out/"yardstick.json")
    scores = read_json(out/"yardstick.items.json")
    if not run or not isinstance(scores,dict):
        raise ValueError("direction requires yardstick.json and yardstick.items.json from a finished run")
    for fam in items.FAMILIES:
        if len(scores.get(fam,{})) != run.get("families",{}).get(fam,{}).get("n",0):
            raise ValueError(f"{fam} score count differs between finished run files")
    calibration = read_json(refs.REFS_DIR/"hf-calibration.json")
    board, references, notes = refs.load_references(refs_path)
    rows = aggregate_run(run,scores.get("PV-HF",{}),calibration)
    report = make_report(run,rows,calibration,board,references,notes,refs.REFS_DIR/"crossindex.json")
    atomic_write_json(out/"direction.json", report)
    atomic_write_text(out/"direction.md", md(report))
    return report
