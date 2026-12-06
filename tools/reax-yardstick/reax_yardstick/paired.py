"""Paired uncertainty for the Yardstick composite on identical local public support."""

from collections import defaultdict
import math
from random import Random
import re
from statistics import mean

from . import items


REPLICATES = 2_000
METHOD = "stratified_paired_bootstrap"


def finite_margin(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("margin must be finite")
    return value


def content_support(run, fam):
    hashes = run.get("provenance", {}).get("item_set_hashes", {})
    loaded = hashes.get("families", {}).get(fam, "")
    scored = hashes.get("scored_families", {}).get(fam)
    if not isinstance(loaded, str) or not re.fullmatch(r"[a-f0-9]{64}", loaded) or scored != loaded:
        raise ValueError(f"{fam} lacks verified, fully scored item support")
    return loaded


def check_family_scores(run, fam, scores):
    row = run.get("families", {}).get(fam, {})
    loader = run.get("loader", {}).get(fam, {})
    if not (len(scores) == row.get("n") == loader.get("indexed") == loader.get("loaded")):
        raise ValueError(f"{fam} is incomplete or its score count differs from the run report")
    if any(type(score) not in (int, float) or not 0 <= score <= 1 for score in scores.values()):
        raise ValueError(f"{fam} contains an invalid item score")
    recorded = row.get("mean")
    if not isinstance(recorded, (float, int)) or not math.isclose(100 * mean(scores.values()), recorded):
        raise ValueError(f"{fam} item scores differ from the run report")


def groups_for(fam, ids, run, parent):
    if fam == "PV-ONET":
        if not all("::" in rid for rid in ids):
            raise ValueError("PV-ONET verified document grouping is unavailable")
        return {rid: rid.rsplit("::", 1)[0] for rid in ids}
    if fam == "PV-HF":
        source = run["loader"][fam].get("source")
        if source != parent["loader"][fam].get("source"):
            raise ValueError("PV-HF uses different sampling protocols")
        if source != "expanded public TUNE roster":
            # Use a benchmark as the cluster when the legacy frozen roster has no case-group metadata.
            catalog = {row["id"]: row["catalog_id"] for row in items.load_index(fam)}
            if not all(rid in catalog for rid in ids):
                raise ValueError("PV-HF verified benchmark grouping is unavailable")
            return {rid: catalog[rid] for rid in ids}
    # TUNE samples one request per source case group. HLE and When2Call use request IDs.
    return {rid: rid for rid in ids}


def same_manifest(run, parent):
    if (run.get("items_manifest_sha256") != parent.get("items_manifest_sha256")
            or run.get("items_manifest_sha256") != items.manifest()["manifest_sha256"]):
        raise ValueError("runs must use the same shipped item manifest")


def matched_family(run, parent, fam, a, b):
    if a.keys() != b.keys() or content_support(run, fam) != content_support(parent, fam):
        raise ValueError(f"{fam} item content or selected IDs differ between runs")
    check_family_scores(run, fam, a)
    check_family_scores(parent, fam, b)


def family_support(run, scores, parent, parent_scores, fam):
    """The paired checks for one family alone: shipped manifest, exact scored IDs, content identity, sampling."""
    same_manifest(run, parent)
    a, b = scores.get(fam), parent_scores.get(fam)
    if not isinstance(a, dict) or not isinstance(b, dict) or not a or not b:
        raise ValueError(f"{fam} is not scored in both runs")
    matched_family(run, parent, fam, a, b)
    if run.get("loader", {}).get(fam, {}).get("source") != parent.get("loader", {}).get(fam, {}).get("source"):
        raise ValueError(f"{fam} uses different sampling protocols")


def clusters(run, scores, parent, parent_scores):
    same_manifest(run, parent)
    for side, record, item_scores in (("candidate", run, scores), ("parent", parent, parent_scores)):
        for fam in items.WEIGHTS:
            family_scores = item_scores.get(fam, {})
            reported_count = record.get("families", {}).get(fam, {}).get("n", 0)
            if not isinstance(family_scores, dict) or len(family_scores) != reported_count:
                raise ValueError(f"{side} {fam} score count differs from the finished run report")
    families = {fam for fam in items.WEIGHTS if scores.get(fam)}
    if not families or families != {fam for fam in items.WEIGHTS if parent_scores.get(fam)}:
        raise ValueError("runs must have the same nonempty public preview families")
    if any(record.get("weights_declared") != items.WEIGHTS for record in (run, parent)):
        raise ValueError("runs must use the same Yardstick composite weights")
    data = {}
    for fam in items.WEIGHTS:
        if fam not in families:
            continue
        a, b = scores[fam], parent_scores[fam]
        matched_family(run, parent, fam, a, b)
        by_group = defaultdict(list)
        for rid, group in groups_for(fam, sorted(a), run, parent).items():
            by_group[group].append(a[rid] - b[rid])
        data[fam] = [(math.fsum(values), len(values)) for values in by_group.values()]
    return data


def comparison(run, scores, parent, parent_scores, margin):
    report = {
        "status": "unavailable", "reason": None,
        "official_setup_parity": {"candidate": "unverified", "parent": "unverified"},
        "delta_pp": None, "ci95_low_pp": None, "ci95_high_pp": None, "margin_pp": finite_margin(margin),
        "probability_clears_margin": None, "paired_items": None, "paired_groups": None,
        "method": METHOD, "replicates": 0,
    }
    try:
        by_family = clusters(run, scores, parent, parent_scores)
    except ValueError as exc:
        return {**report, "reason": str(exc)}
    weights = {fam: items.WEIGHTS[fam] for fam in by_family}
    total = sum(weights.values())
    grouped = [(weights[fam] / total, groups) for fam, groups in by_family.items()]
    report.update(
        paired_groups=sum(len(groups) for _, groups in grouped),
        paired_items=sum(n for _, groups in grouped for _, n in groups),
        delta_pp=100 * math.fsum(
            w * math.fsum(delta for delta, _ in groups) / sum(n for _, n in groups)
            for w, groups in grouped
        ),
    )
    if any(len(groups) < 2 for _, groups in grouped):
        return {**report, "reason": "each measured family needs at least two paired groups for uncertainty"}

    rng = Random("reax-yardstick-paired-v1")
    draws = []
    for _ in range(REPLICATES):
        contributions = []
        for weight, groups in grouped:
            sampled = rng.choices(groups, k=len(groups))
            contributions.append(weight * math.fsum(delta for delta, _ in sampled) / sum(n for _, n in sampled))
        draws.append(100 * math.fsum(contributions))
    draws.sort()
    if math.isclose(draws[0], draws[-1], rel_tol=0, abs_tol=1e-12):
        return {**report, "reason": "the matched groups show no resampling variation"}
    # Exact mathematical ties can differ by a few floating-point ulps.
    margin = report["margin_pp"]
    clears = sum(draw > margin and not math.isclose(draw, margin, rel_tol=0, abs_tol=1e-12) for draw in draws)
    return {
        **report, "status": "ok",
        "ci95_low_pp": draws[math.ceil(0.025 * REPLICATES) - 1],
        "ci95_high_pp": draws[math.ceil(0.975 * REPLICATES) - 1],
        "probability_clears_margin": clears / REPLICATES, "replicates": REPLICATES,
    }


def markdown(report, parent):
    score = report["delta_pp"]
    parent_spec = f"{parent['model']}@{parent['revision']}" if parent.get("revision") else parent["model"]
    lines = [
        "", "## Paired public-kit comparison", "", f"The declared parent is {parent_spec}.",
        "Official serving setup parity is unverified for both runs.",
    ]
    if score is not None:
        lines.append(f"The candidate scores **{score:+.2f} points** relative to the parent. "
                     f"Matched {report['paired_items']} items in {report['paired_groups']} groups.")
    if report["status"] != "ok":
        return lines + [f"Probability that this clears the margin is unavailable ({report['reason']})."]
    return lines + [
        f"The 95% paired interval is [{report['ci95_low_pp']:+.2f}, {report['ci95_high_pp']:+.2f}] points.",
        f"Probability that this clears the margin of {report['margin_pp']:+.2f} points is "
        f"{report['probability_clears_margin']:.1%} across paired resamples.",
        "The interval applies to this public kit measurement under the recorded setups.",
    ]
