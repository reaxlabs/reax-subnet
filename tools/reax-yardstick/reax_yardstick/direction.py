"""Describe public measurements and their estimated distance from published references."""
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from random import Random
import re
from statistics import mean, stdev

from . import direction_refs as refs
from . import diagnostics, items, paired, provenance
from .common import AA_COVERAGE, atomic_write_json, atomic_write_text, read_json
from .public_profile import overall_level, unusually_high, upper_line

PUBLIC_WARNING = ("unusually high public score for your overall level; if it comes from training on this public "
                  "test set, it will not carry to HF DI (HF scores a private twin)")
TOP_WARNING = ("Public-item estimates at the top are weak. On 96 open models the published HF Public "
               "and Full scores had Kendall τ = 0.48. Full includes private new-domain decisions.")
SAMPLE_HINT = ("For more items, rerun with --hf-per-benchmark 100 --di-suite <suite> in a new --out directory. "
               "Each benchmark is limited by the number of pinned public case groups.")

PRIVATE_NOTE = ("About 40 % of HF DI Full comes from private new-domain decisions that public items "
                "cannot measure; our own analysis finds this is where most models differ at the top.")
OUTSIDE = "not estimated: outside the calibrated cohort"
HFDI_FORECAST_PROJECTION = "493bfd9669aa48b3c6e10a8a46319f5d67f4914928dfd0da17900a82c1e57db9"
HFDI_FORECAST_PINS = {
    "scorer_sha256": "02c41a41af6536da20881f846d964a7c5103bb62e3d15fcb8e3def78301694f3",
    "transform_sha256": "2c771ebe457d906d4d183d19dc8f8eb817835899051eb9fb0b9c9ad424e8dfbf",
    "d1_manifest_sha256": "85914f4e6ebca53f7389e53e0a58054d27cf7fcff1a2259d50b642258cb7f268",
}
HFDI_FORECAST_SOURCE_PINS = {"native_run": "native_runtime_sha256", "archive_replay": "native_archive_index_sha256"}
# Separate rank-only signal on the same 18 public skills as the Full estimate; never an input to that estimate.
RANK_CALIBRATION_PATH = refs.REFS_DIR / "rank-calibration.json"
RANK_CALIBRATION_SHA256 = "b607539e835ca9aa6efdca36af40a5443cc03a33f4f57b7d2dbce2b0f0af0c50"
RANK_ROSTER_SHA256 = "c9cedd9168f84f9094a0df111ba4b18b8d6e2a197ef988b710396e18e9d88baa"
RANK_MIN_GROUPS = 15
RANK_REPLICATES = 2_000
RANK_TITLE = "Near-top relative-order comparison"
RANK_LABEL = ("top-band ordering signal only; not an HF DI Full score, interval or rank, and it does not replace the "
              "calibrated Full estimate. On published 4 Dec 2026 HF aggregate skills (not native Kit runs) it ordered "
              "44/55 top-11 and 236/300 top-25 pairs correctly, against 33/55 and 219/300 for the calibrated Full "
              "estimate. It orders ranks 51–100 worse and has larger point error. Compare it only with another run "
              "measured on the same 18 public skills.")


def bounded(x):
    return min(100., max(0., x))


def public_skill(score, chance):
    return bounded((score-100*chance)/(1-chance))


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
        row["public"] = public_skill(native["score"], chance)
        row["public_se"] = native["se"]/(1-chance) if native["se"] is not None else None
        # Endpoint observations and singletons must not give perfectly precise predictions.
        row["sample_noise"] = max(row["public_se"] or 0., 50/math.sqrt(metric_n)/(1-chance))
        row["public_interval"] = interval(row["public"], 1.96 * row["sample_noise"])
    return result


def pv_hf_assignments(run, scored_ids):
    """Effective benchmark and track per scored PV-HF request, with aggregate_run's lookup and legacy fallback."""
    loader = run.get("loader", {}).get("PV-HF", {})
    ids, tracks = loader.get("benchmark_ids"), loader.get("tracks")
    if ids is None or tracks is None:
        index = items.load_index("PV-HF")
        if ids is None:
            ids = {r["id"]: str(r["catalog_id"]) for r in index}
        if tracks is None:
            tracks = {r["id"]: r.get("track") for r in index}
    if any(rid not in ids for rid in scored_ids):
        raise ValueError("PV-HF benchmark assignment cannot be resolved for every scored item")
    return {rid: (str(ids[rid]), tracks.get(rid)) for rid in scored_ids}


def parent_rank_support(run, scores, parent, parent_scores):
    """The optional parent rank comparison needs equal effective PV-HF assignments on the scored IDs and a positive
    metric denominator for every benchmark the parent scored (#130980, #130992)."""
    a, b = scores["PV-HF"], parent_scores["PV-HF"]
    assigned = pv_hf_assignments(parent, b)
    if pv_hf_assignments(run, a) != assigned:
        raise ValueError("PV-HF benchmark or track assignments differ between runs")
    metrics = parent.get("hf_sample_metrics") or {}
    for bench in {bench for bench, _ in assigned.values()}:
        native = metrics.get(bench)
        if native is None:
            continue
        n = native["n"]
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError(f"parent metric count for benchmark {bench} is not a positive integer")


def compare(rows, calibration, references):
    gaps = []
    scores = {i: row["public"] for i, row in rows.items()}
    top = references[0]
    for i, row in rows.items():
        bench = calibration["benchmarks"].get(i, {})
        row.update(name=bench.get("name",i), hf_metric=bench.get("metric"),
                   expected_combined=None, expected_private=None,
                   impact=None, public_upper_line=None, public_score_warning=None,
                   references={ref["id"]:ref.get("benchmarks", {}).get(i, {}) for ref in references})
        public, twin = row["public"], bench.get("twin")
        level = overall_level(scores, calibration["public_level_features"], i)
        if public is not None and level is not None and bench.get("public_profile") and row["sample_noise"] is not None:
            line = upper_line(bench["public_profile"], level)
            row["public_upper_line"] = line
            if unusually_high(public, row["sample_noise"], line):
                row["public_score_warning"] = PUBLIC_WARNING
        if public is None or twin is None:
            continue
        predicted = twin["intercept"] + twin["slope"]*public
        sd = twin["residual_sd"]
        radius = 1.96 * math.hypot(sd, twin["slope"]*row["sample_noise"])
        bounds = [predicted-radius, predicted+radius]
        row["expected_combined"] = {"estimate":predicted, "interval":bounds}
        row["expected_private"] = row["expected_combined"]  # Legacy JSON field.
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


def hf_prediction(rows, model):
    weights = model["weights"]
    absent = [i for i in weights if i not in rows or rows[i]["public"] is None]
    if absent:
        return {"available":False, "reason":"missing public skills for benchmark IDs "+", ".join(absent)}
    point = model["intercept"]+sum(w*rows[i]["public"] for i,w in weights.items())
    # Add empirical out-of-provider error to an independent-benchmark sampling margin.
    se = math.sqrt(sum((w*rows[i]["sample_noise"])**2 for i,w in weights.items()))
    radius = model["validation"]["abs_error_q95"] + 1.96*se
    return {"available": True, "estimate": bounded(point), "interval": interval(point, radius)}


def load_rank_calibration(path=None):
    raw = Path(path or RANK_CALIBRATION_PATH).read_bytes()
    if hashlib.sha256(raw).hexdigest() != RANK_CALIBRATION_SHA256:
        raise ValueError("rank calibration digest mismatch")
    return json.loads(raw)


def rank_score(skills, calibration):
    """Eval Ship rank_signal.score (#130865): exactly the 18 finite skills, nonnegative weights, no imputation."""
    weights = calibration["weights"]
    if len(weights) != 18 or any(not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0
                                 for w in weights.values()):
        raise ValueError("invalid nonnegative calibration weights")
    if set(skills) != set(weights):
        raise ValueError("exactly the 18 measured skills are required")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in skills.values()):
        raise ValueError("skills must be finite numbers")
    return calibration["center"] + calibration["intercept_centered"] + sum(
        weights[k]*(skills[k]-calibration["center"]) for k in weights)


def rank_skills(rows, ids):
    absent = [i for i in ids if i not in rows or rows[i]["public"] is None]
    if absent:
        raise ValueError("missing public skills for benchmark IDs " + ", ".join(absent))
    return {i: rows[i]["public"] for i in ids}


def near_top_order(rows, parent_rows=None, calibration_path=None):
    """Rank field for this run. parent_rows (rows, or the ValueError from checking or reading them) adds a parent
    comparison; callers pass rows only after paired.family_support has matched the PV-HF support of both runs."""
    result = {"available": False, "label": RANK_LABEL}
    try:
        calibration = load_rank_calibration(calibration_path)
        score = rank_score(rank_skills(rows, list(calibration["weights"])), calibration)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return dict(result, reason=f"not computed: {exc}")
    result.update(available=True, rank_score=score, calibration_sha256=RANK_CALIBRATION_SHA256,
                  basis="rank-only; the 18 public skills of the calibrated Full estimate")
    if parent_rows is not None:
        try:
            if isinstance(parent_rows, ValueError):
                raise parent_rows
            parent = rank_score(rank_skills(parent_rows, list(calibration["weights"])), calibration)
        except ValueError as exc:
            result["parent"] = {"available": False, "reason": f"parent not compared: {exc}"}
        else:
            result["parent"] = {"available": True, "delta": score-parent,
                                "direction": "peer_above" if score > parent else "peer_below" if score < parent else "tie"}
    return result


def rank_case_groups(run, a, b, support):
    loader = run["loader"]["PV-HF"]
    if loader.get("source") != "expanded public TUNE roster":
        raise ValueError("this PV-HF sample has no verified within-benchmark case groups")
    try:
        raw = items.TUNE_ROSTER.read_bytes()
    except OSError as exc:
        raise ValueError("pinned TUNE case roster cannot be read") from exc
    if hashlib.sha256(raw).hexdigest() != RANK_ROSTER_SHA256:
        raise ValueError("pinned TUNE case roster digest mismatch")
    assignments = pv_hf_assignments(run, a)
    needed = {rid for rid, (bid, _) in assignments.items() if bid in support}
    grouped = {bid: defaultdict(list) for bid in support}
    seen = set()
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        rid, bid, track, group = (row[k] for k in ("run_id", "catalog_id", "track", "group_id"))
        if rid not in needed:
            continue
        if rid in seen or assignments[rid] != (bid, track) or not group:
            raise ValueError("scored PV-HF rows disagree with pinned TUNE case assignments")
        grouped[bid][group].append((100 * a[rid], 100 * b[rid]))
        seen.add(rid)
    if needed != seen:
        raise ValueError("some scored PV-HF rows are absent from the pinned TUNE case roster")
    # Keep both runs together and preserve the original row weighting when group sizes vary.
    totals = {}
    for bid, groups in grouped.items():
        totals[bid] = []
        for _, pairs in sorted(groups.items()):
            x, y = zip(*pairs)
            totals[bid].append((math.fsum(x), math.fsum(y), len(pairs)))
    return totals


def paired_rank_interval(run, a, b, hf_calibration, support):
    """Sampling only, conditional on the matched public case groups and fixed rank fit."""
    calibration = load_rank_calibration()
    chances = {}
    for bid in calibration["weights"]:
        bench = hf_calibration["benchmarks"][bid]
        if bench["metric"] != "accuracy" or not 0 <= bench["chance"] < 1:
            raise ValueError(f"benchmark {bid} has no supported row accuracy and chance correction")
        chances[bid] = bench["chance"]
    grouped = rank_case_groups(run, a, b, support)
    sparse = []
    for bid, groups in grouped.items():
        sizes = [n for _, _, n in groups]
        n = sum(sizes)
        if n != support[bid]["scored_rows"] or not n:
            raise ValueError(f"case groups do not account for the scored rows of benchmark {bid}")
        effective = n**2 / sum(size**2 for size in sizes)
        support[bid].update(case_groups=len(groups), effective_case_groups=effective)
        if effective < RANK_MIN_GROUPS:
            sparse.append(f"{bid} ({effective:.1f})")
    if sparse:
        raise ValueError(f"need at least {RANK_MIN_GROUPS} effective paired case groups per benchmark. "
                         f"Benchmarks below the minimum are {', '.join(sparse)}")

    rng = Random("reax-yardstick-rank-cases-v1")
    draws = []
    for _ in range(RANK_REPLICATES):
        left, right = {}, {}
        for bid, groups in grouped.items():
            x, y, sizes = zip(*rng.choices(groups, k=len(groups)))
            n = sum(sizes)
            left[bid] = public_skill(math.fsum(x) / n, chances[bid])
            right[bid] = public_skill(math.fsum(y) / n, chances[bid])
        draws.append(rank_score(left, calibration) - rank_score(right, calibration))
    draws.sort()
    # Drop an equal number from each tail so swapping runs negates and reverses the endpoints.
    tail = RANK_REPLICATES // 40
    bounds = [draws[tail], draws[-tail-1]]
    return {"available": True, "bounds": bounds, "level": 0.95, "replicates": RANK_REPLICATES,
            "method": "paired_case_bootstrap_within_benchmark", "constant_resamples": draws[0] == draws[-1],
            "indicative_only": any(row["effective_case_groups"] < 30 for row in support.values())}


def rank_resolution_lines(resolution):
    counts = [row["scored_rows"] for row in resolution["benchmarks"].values()]
    lo, hi = min(counts), max(counts)
    counts_text = str(lo) if lo == hi else f"{lo}–{hi}"
    covered = sum(n > 0 for n in counts)
    lines = [f"PV-HF rank support covers {covered}/{len(counts)} benchmarks "
             f"({counts_text} scored rows per benchmark)."]
    if pair := resolution.get("paired_interval"):
        if not pair["available"]:
            return lines + [f"Paired sampling interval unavailable. {pair['reason'].rstrip('.')}."]
        low, high = pair["bounds"]
        lines.append(f"The 95% paired public-case resampling interval for the delta is [{low:+.2f}, {high:+.2f}] "
                     "rank-score points. It reflects the observed public cases under the recorded setups.")
        if pair["indicative_only"]:
            lines.append("Indicative only. At least one benchmark has fewer than 30 effective case groups.")
        if pair["constant_resamples"]:
            lines.append("The delta was constant across these resamples. This records the resolution of this sample.")
    return lines


def paired_rank_direction(resolution):
    interval = resolution.get("paired_interval", {})
    if not interval.get("available"):
        status = "unavailable"
    else:
        low, high = interval["bounds"]
        if low > 0:
            status = "above"
        elif high < 0:
            status = "below"
        else:
            status = "unresolved"
    return {"status": status, "unit": "yardstick_rank_score_points",
            "basis": "paired_public_case_sampling_interval", "comparison": "run_minus_parent"}


PAIRED_RANK_DIRECTION_TEXT = {
    "above": "The paired public-case interval puts the Yardstick rank-score delta above zero.",
    "below": "The paired public-case interval puts the Yardstick rank-score delta below zero.",
    "unresolved": "The paired public-case interval includes zero, leaving the Yardstick rank-score direction uncertain.",
    "unavailable": "A paired public-case interval for the Yardstick rank-score delta is unavailable.",
}


def rank_line(rank):
    status = (rank.get("paired_direction") or {}).get("status")
    verdict = " " + PAIRED_RANK_DIRECTION_TEXT[status] if status else ""
    if not rank["available"]:
        return f"{RANK_TITLE} (top-band ordering signal only): {rank['reason']}.{verdict}"
    line = f"{RANK_TITLE}: rank score {rank['rank_score']:.2f}"
    if parent := rank.get("parent"):
        if not parent["available"]:
            line += f", {parent['reason']}"
        elif status == "unresolved":
            return (f"{RANK_TITLE}: estimated delta versus parent {parent['delta']:+.2f} rank-score points."
                    f"{verdict} Rank score {rank['rank_score']:.2f}. This is a {rank['label']}")
        elif parent["direction"] == "tie":
            line += ", tied with the parent"
        else:
            side = "above" if parent["direction"] == "peer_above" else "below"
            line += f", {side} the parent by {abs(parent['delta']):.2f}"
    return f"{line}. This is a {rank['label']}{verdict}"


def jev_position(hf, public, params_b, architecture, path):
    config = read_json(path, {"schema_version": 2, "models": {}})
    if not isinstance(config, dict) or set(config) != {"schema_version", "models"} or config["schema_version"] != 2:
        raise ValueError("crossindex.json requires schema_version 2 and a models object with only the jevbench key")
    models = config["models"]
    if not isinstance(models, dict) or set(models) - {"jevbench"}:
        raise ValueError("crossindex.json accepts only the jevbench index key")
    if params_b is not None and (not math.isfinite(params_b) or params_b <= 0):
        raise ValueError("--params-b must be a positive finite total parameter count in billions")
    if (params_b is not None and not 25 <= params_b <= 32 or architecture == "moe"
            or public["available"] and public["estimate"] < 65):
        return {"available": False, "reason": OUTSIDE}
    if params_b is None or architecture != "dense":
        return {"available": False, "reason": "not estimated: supply --params-b and --architecture to establish the cohort"}
    if not public["available"] or public["interval"][0] < 65:
        return {"available": False, "reason": "not estimated: HF public eligibility is uncertain"}
    if not hf["available"] or "jevbench" not in models:
        return {"available": False, "reason": "not estimated: HF Full or JevBench calibration unavailable"}
    spec = models["jevbench"]
    if (spec.get("cohort") != "jevbench_open_dense25to32_pub65" or spec.get("features") != ["full"]
            or spec.get("target") != "jevbench_capability"):
        raise ValueError("jevbench requires the dense 25–32B, public ≥65 HF Full capability fit")
    slope = spec["coefficients"]["full"]
    offset = spec["intercept"]
    scores = spec["rank_reference_scores"]
    q = spec["error"]["residual_quantiles"]
    lower, upper = q["p025"], q["p975"]
    training = [spec["feature_training_min"]["full"], spec["feature_training_max"]["full"]]
    if (not scores or not all(math.isfinite(x) for x in [slope, offset, lower, upper, *training, *scores])
            or training[0] > training[1] or not lower <= 0 <= upper or any(not 0 <= x <= 100 for x in scores)):
        raise ValueError("invalid JevBench coefficients, residuals or board scores")
    low, high = sorted(offset + slope*x for x in hf["interval"])
    point = bounded(offset + slope*hf["estimate"])
    bounds = [bounded(low + lower), bounded(high + upper)]
    return {"available": True, **position(point, bounds, scores), "validation": spec["error"],
            "board_n": len(scores), "source": f"{spec['source_status']} · {spec['rank_board']}",
            "training_full_range": training,
            "extrapolated_point": not training[0] <= hf["estimate"] <= training[1],
            "extrapolated_interval": hf["interval"][0] < training[0] or hf["interval"][1] > training[1]}


def make_report(run, rows, calibration, board, references, notes, cross_path, params_b=None,
                architecture=None, published_public=None):
    gaps = compare(rows, calibration, references)
    hf = hf_prediction(rows, calibration["full"])
    if hf["available"]:
        hf.update(position(hf["estimate"], hf["interval"], [r["full"] for r in board["entries"]],
                           leader=references[0]["full"]))
    public = hf_prediction(rows, calibration["public"]) if published_public is None else {
        "available": True, "estimate": published_public, "interval": [published_public, published_public]}
    public["basis"] = "estimated from public skills" if published_public is None else "published HF aggregate"
    jev = jev_position(hf, public, params_b, architecture, cross_path)
    return {"schema_version":1, "model":run["model"], "revision":run.get("revision"),
            "provenance":run.get("provenance") or provenance.unknown_run(run.get("items_manifest_sha256")),
            **({"diagnostics":run["diagnostics"]} if "diagnostics" in run else {}),
            **({"private_style":run["private_style"]} if "private_style" in run else {}),
            "families":{f:{"kind":"public-test", **run.get("families", {}).get(f,{})} for f in items.FAMILIES},
            "benchmarks":rows, "largest_gaps":gaps, "validation":calibration["full"]["validation"],
            "positions":{"HF DI Full":hf, "JevBench":jev}, "component_coverage":AA_COVERAGE,
            "cohort":{"params_b":params_b, "architecture":architecture, "hf_public":public},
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
    rows = report["benchmarks"]
    resolved = [rows[i] for i in report["largest_gaps"] if rows[i]["impact"]["interval"][0] > 0][:3]
    priorities = ", ".join(f"{r['name']} {estimate(r['impact'])}" for r in resolved)
    flagged = [rows[i]["name"] for i in sorted(rows, key=int) if rows[i].get("public_score_warning")]
    checked = sum(row.get("public_upper_line") is not None for row in rows.values())
    flag_summary = ", ".join(flagged) if flagged else ("none" if checked else "unavailable")
    lines = [f"# Direction report · {report['model']}", "", "> **What to work on**  ",
             "> " + ("Largest resolved gaps in Full points: " + priorities if priorities
                     else "No measured gap stays above zero across its interval.") + "  ",
             f"> Unusually high public scores for your overall level: {flag_summary} ({checked} benchmarks checked).  ",
             "> " + PRIVATE_NOTE, "", "## Progress toward #1 on all three", "",
             "| Index | Score [interval] | Ordinal rank range | Gap to #1 [interval] |",
             "|---|---:|---:|---:|"]
    for name in ("HF DI Full", "JevBench"):
        pos = report["positions"][name]
        if pos["available"]:
            lo, hi = pos["rank_range"]
            lines.append(f"| {name} | {estimate(pos)} | {lo}–{hi} | {estimate(pos['gap_to_leader'])} |")
        else:
            lines.append(f"| {name} | — | — | {pos['reason']} |")
    lines.extend(snapshot_lines(report))
    if forecast := report.get("hfdi_forecast"):
        source = "historical archive" if forecast["source_kind"] == "archive_replay" else "native D1 run"
        lines.extend(["", f"HF DI Full forecast v4 ({source}): {forecast['score']:.2f} on "
                      f"{forecast['support']['requests']:,} D1 requests."])
    if rank := report.get("near_top_relative_order"):
        lines.extend(["", rank_line(rank)])
        if resolution := rank.get("sampling_resolution"):
            lines.extend(["", *rank_resolution_lines(resolution)])
    lines.extend(["", report["component_coverage"], "", "Placements are estimates, not results.", "",
                  *[s+"\n" for s in report["notes"]]])
    if "paired_comparison" in report:
        lines.extend(paired.markdown(report["paired_comparison"], report["paired_parent"]))
    public = report["cohort"]["hf_public"]
    if public["available"]:
        lines.extend(["", f"HF Public ({public['basis']}): {estimate(public)}."])
    jev = report["positions"]["JevBench"]
    if jev["available"]:
        err = jev["validation"]
        extrapolation = (" The HF Full point is outside the fit range." if jev["extrapolated_point"] else
                         " Part of the HF Full interval is outside the fit range." if jev["extrapolated_interval"] else "")
        lines.extend(["", f"JevBench fit on {err['n_models']} models from {err['n_providers']} providers. "
                      f"Provider-held-out RMSE {fmt(err['nested_rmse'])} {span(err['rmse_provider_bootstrap95'])}. "
                      f"HF Full training range {span(jev['training_full_range'])}. Ranges include HF Full input "
                      f"uncertainty and held-provider residuals. Ordinal placement uses {jev['board_n']} eligible open "
                      "models and assumes the cost and latency caps are met." + extrapolation])
    v = report["validation"]
    lines.extend(["", f"Provider-held-out validation on {v['n']} published entries ({v['providers']} publishers): "
                  f"RMSE {fmt(v['nested_lopo_rmse'])} {span(v['rmse_bootstrap95'])} Full points. "
                  f"Top-band Kendall τ-b {fmt(v['top_kendall_b'])} {span(v['top_kendall_bootstrap95'])} "
                  f"on {v['top_n']} entries at Full ≥ {v['top_cut']:.2f}. Brackets here are 95% publisher-bootstrap intervals.",
                  "", "Score ranges combine published-score validation error and estimated item sampling uncertainty. "
                  "Coverage on kit runs is unvalidated. Ordinal places count individual board entries. "
                  "HF also groups scores within 0.9 points of each group leader.",
                  "", "## Largest gaps to #1", "", "Positive values estimate recoverable Full points from one combined same-skill component, "
                  "holding other benchmarks and new domains fixed. A range crossing zero leaves the direction uncertain.",
                  "", practice_direction(report), "", "| Benchmark | Expected Full-point gap [interval] | Evidence |", "|---|---:|---|"])
    rows = report["benchmarks"]
    for i in report["largest_gaps"]:
        row = rows[i]
        lines.append(f"| {row['name']} ({i}) | {estimate(row['impact'])} | {quality(row)} |")
    if not report["largest_gaps"]:
        lines.append("| No comparable same-skill components | — | — |")
    lines.extend(["", "## PV-HF benchmark breakdown", "",
                  "Kit score is mean item correctness (0–100). Public skill applies HF chance correction to the available "
                  "sample metric. Reference columns give published public skill / private test / combined component. "
                  "The private test is the score in HF’s All benchmarks table. The combined component blends public "
                  "and private scores for the index. A dash means unavailable. Combined estimates use an approximate 95% prediction interval.",
                  "", "| Benchmark | Source | Kit score | n | SE | Sample public skill [interval] | Expected combined [interval] | "
                  + " | ".join(r["name"] for r in report["references"])+" | Evidence |",
                  "|---|---|---:|---:|---:|---:|---:|"+"---:|"*len(report["references"])+"---|"])
    for i,row in sorted(rows.items(), key=lambda p:int(p[0])):
        ref_text = []
        for ref in report["references"]:
            vals = row["references"][ref["id"]]
            ref_text.append(" / ".join(fmt(vals.get(key)) for key in ("public", "private_test", "private")))
        evidence = quality(row)+" · "+row["metric_basis"]
        public_text = fmt(row["public"])
        if row.get("public_interval"):
            public_text += " " + span(row["public_interval"])
        if row.get("public_score_warning"):
            evidence += " · "+row["public_score_warning"]
        lines.append(f"| {row['name']} ({i}) | public-test | {fmt(row['score'])} | {row['n'] if row['n'] is not None else '—'} "
                     f"| {fmt(row['se'])} | {public_text} | {estimate(row['expected_combined'])} | "
                     +" | ".join(ref_text)+f" | {evidence} |")
    lines.extend(["", "The public-score check compares each benchmark with the level measured on the other public benchmarks. Only HF measures the actual private twin.",
                  "", "## Families", ""])
    for name,row in report["families"].items():
        score = f"{fmt(row['mean'])} ± {fmt(row.get('se'))} SE, n={row.get('n')}" if row.get("mean") is not None else "no item scores"
        lines.append(f"- {name} · {row['kind']} · {score}")
    own = report.get("private_style")
    if own:
        lines.extend(["", f"## PV-OWN · {own['kind']}", "",
                      "Composite weight 0. Of 300 public dev items, 99 carry the source freshness flag."])
        for part, result in own["parts"].items():
            lines.append(f"- {part}: {fmt(result['score'])} ± {fmt(result['se'])} SE, n={result['n']}")
        if own.get("reason"):
            lines.append(f"{own['answered']}/{own['selected']} answered. {own['reason']}")
    lines.extend(["", "## Reference sources", ""])
    board = report.get("board", {})
    if board.get("revision"):
        lines.append(f"- HF DI board · score snapshot {board.get('snapshot_date') or 'date unknown'} · Space revision "
                     f"{board['revision']} · SHA-256 {board.get('sha256')}")
    lines.extend(f"- {r['name']} · {r['source']}" for r in report["references"])
    lines.extend(f"- {name} · {pos['source']}" for name,pos in report["positions"].items() if pos.get("source"))
    if "diagnostics" in report:
        lines.extend(diagnostics.markdown(report["diagnostics"]))
    return "\n".join(lines)+"\n"


WIDE_RANK = 10


def snapshot_lines(report):
    board, lines = report.get("board", {}), []
    if board.get("revision"):
        leader = report["references"][0]
        lines.extend(["", f"HF DI board: score snapshot {board.get('snapshot_date') or 'date unknown'}, Space revision "
                      f"{board['revision'][:8]}. #1 on that snapshot: {leader['name']} at {fmt(leader.get('full'))} Full."])
    for name, pos in report["positions"].items():
        if pos.get("available"):
            lo, hi = pos["rank_range"]
            if hi - lo + 1 > WIDE_RANK:
                lines.extend(["", f"{name} rank range {lo}–{hi} spans {hi-lo+1} places. The fit does not resolve an "
                              "exact rank; read it as a range, not a rank."])
    return lines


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


def load_hfdi_forecast(path, run):
    forecast = read_json(path)
    if not isinstance(forecast, dict):
        raise ValueError("HF DI forecast must be a JSON object")
    body = {key: value for key, value in forecast.items() if key != "content_sha256"}
    raw = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(raw).hexdigest() != forecast.get("content_sha256"):
        raise ValueError("HF DI forecast content digest mismatch")
    if (forecast.get("schema") != "hfdi-forecast/1" or forecast.get("kind") != "estimated_hfdi_full"
            or forecast.get("evaluation_version") != "hfdi-full-forecast-v4-sv3-d1-2c771ebe"
            or forecast.get("source_kind") not in HFDI_FORECAST_SOURCE_PINS):
        raise ValueError("Unsupported HF DI forecast recipe or source")
    if (not run.get("revision") or (forecast.get("repo"), forecast.get("revision"))
            != (run.get("model"), run.get("revision"))):
        raise ValueError("HF DI forecast model or revision differs from this run")
    support = forecast.get("support")
    if (not isinstance(support, dict) or (support.get("cells"), support.get("requests")) != (166, 6720)
            or support.get("projection_sha256") != HFDI_FORECAST_PROJECTION):
        raise ValueError("HF DI forecast is missing its frozen D1 support")
    evidence = forecast.get("evidence")
    source_pin = HFDI_FORECAST_SOURCE_PINS[forecast["source_kind"]]
    digest_fields = ("native_unit_receipt_sha256", "native_pools_sha256", source_pin)
    if (not isinstance(evidence, dict) or any(evidence.get(key) != value for key, value in HFDI_FORECAST_PINS.items())
            or any(not isinstance(evidence.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", evidence[key])
                   for key in digest_fields)):
        raise ValueError("HF DI forecast provenance does not match the pinned recipe")
    base_family = forecast.get("base_family")
    if not isinstance(base_family, str) or not re.fullmatch(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", base_family):
        raise ValueError("HF DI forecast has no resolved base family")
    score = forecast.get("score")
    if type(score) not in (int, float) or not math.isfinite(score):
        raise ValueError("HF DI forecast estimate must be finite")
    return forecast


def write_direction(out, refs_path=None, params_b=None, architecture=None, *, parent=None, margin=None,
                    hfdi_forecast=None):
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
    report = make_report(run,rows,calibration,board,references,notes,refs.REFS_DIR/"crossindex.json",
                         params_b, architecture)
    if hfdi_forecast is not None:
        report["hfdi_forecast"] = load_hfdi_forecast(hfdi_forecast, run)
    parent_rows = None
    if parent is not None:
        parent_run = read_json(parent/"yardstick.json")
        parent_scores = read_json(parent/"yardstick.items.json")
        if not parent_run or not isinstance(parent_scores, dict):
            raise ValueError("--parent requires yardstick.json and yardstick.items.json from a finished run")
        report["paired_parent"] = {key: parent_run.get(key) for key in ("model", "revision", "provenance")}
        report["paired_comparison"] = paired.comparison(run, scores, parent_run, parent_scores, margin)
        try:
            # Same paired checks as paired_comparison, limited to the PV-HF family the rank score reads.
            paired.family_support(run, scores, parent_run, parent_scores, "PV-HF")
            parent_rank_support(run, scores, parent_run, parent_scores)
            parent_rows = aggregate_run(parent_run, parent_scores.get("PV-HF", {}), calibration)
        except ValueError as exc:
            parent_rows = exc
        except (AttributeError, KeyError, TypeError, ArithmeticError) as exc:
            # A malformed parent may only remove this optional comparison, never the run's own report.
            parent_rows = ValueError(f"parent run data is malformed ({type(exc).__name__})")
    rank = near_top_order(rows, parent_rows)
    support = {bid: {"scored_rows": rows.get(bid, {}).get("n", 0)} for bid in calibration["full"]["weights"]}
    if any(row["scored_rows"] for row in support.values()):
        resolution = {"benchmarks": support}
        if rank.get("parent", {}).get("available"):
            try:
                resolution["paired_interval"] = paired_rank_interval(
                    run, scores["PV-HF"], parent_scores["PV-HF"], calibration, support)
            except OSError:
                resolution["paired_interval"] = {"available": False, "reason": "rank calibration cannot be read"}
            except ValueError as exc:
                resolution["paired_interval"] = {"available": False, "reason": str(exc)}
        rank["sampling_resolution"] = resolution
    if parent is not None:
        rank["paired_direction"] = paired_rank_direction(rank.get("sampling_resolution", {}))
    report["near_top_relative_order"] = rank
    atomic_write_json(out/"direction.json", report)
    atomic_write_text(out/"direction.md", md(report))
    return report
