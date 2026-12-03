"""Rebuild refs/hf-calibration.json from published aggregate scores. Python 3.10+, stdlib."""
import argparse
import csv
import hashlib
import json
import math
import random
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

KIT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KIT))
from reax_yardstick.public_profile import overall_level, unusually_high, upper_line

PIN = "f13d6558d413513be70926104220784c1b7e753f105062b806cee5b8cecf0699"
AREAS = {
    "knowledge": (.2585, [25, 30, 31, 32, 33, 43, 44, 45, 57, 58, 28]),
    "language": (.2585, [11, 12, 29, 38, 39, 40, 41, 42, 59]),
    "retrieval": (.2002, [4, 5, 36, 37, 56, 61]),
    "tools": (.1828, [1, 2, 3, 9, 62]),
    "arts": (.10, [20, 21, 22, 23, 50, 64]),
}
GOLD = {57, 58, 25, 45, 12, 28, 29, 4, 5, 36, 1, 3}
FORMS = ("simple", "ridge")


def provider(row):
    # A model publisher can differ from its base model's publisher.
    for field in ("published_model_url", "published_weights_repo", "published_code_url"):
        value = row[field].strip().lower()
        if value:
            path = urlparse(value).path.strip("/").split("/")
            if len(path) >= 2:
                return path[0]
    return {"jev": "jev", "jev-1.13.0": "jev", "drex-max-v1": "nace-ai",
            "pplx-decider-flash-v1.3": "perplexity-ai", "pplx-decider-v1.3": "perplexity-ai"}[row["engine"]]


def solve(matrix, target):
    """Gaussian elimination with pivoting on the positive-definite ridge system."""
    a = [row[:] + [y] for row, y in zip(matrix, target)]
    for i in range(len(a)):
        pivot = max(range(i, len(a)), key=lambda j: abs(a[j][i]))
        a[i], a[pivot] = a[pivot], a[i]
        a[i] = [v / a[i][i] for v in a[i]]
        for j in range(len(a)):
            if j != i:
                factor = a[j][i]
                a[j] = [v - factor*w for v, w in zip(a[j], a[i])]
    return [r[-1] for r in a]


def outer_product_sum(rows):
    cols = list(zip(*rows))
    return [[sum(a*b for a, b in zip(x, y)) for y in cols] for x in cols]


def subtract(total, part):
    return [[a-b for a, b in zip(x, y)] for x, y in zip(total, part)]


def fit(moment, form):
    # Columns: constant 1, benchmark skills (0..100), Full (0..100).
    n = moment[0][0]
    means = [v/n for v in moment[0][1:]]
    covariance = [[v/n - x*y for v, y in zip(row[1:], means)] for row, x in zip(moment[1:], means)]
    cov = [row[:-1] for row in covariance[:-1]]
    xy = covariance[-1][:-1]
    if form == "simple":
        # Affine regression on the unweighted mean of the same benchmark vector.
        slopes = [sum(xy)/sum(map(sum, cov))] * len(xy)
    else:
        for i, row in enumerate(cov):
            row[i] += .1 * max(row[i], 1e-8)  # fixed ridge penalty on standardised features
        slopes = solve(cov, xy)
    return [means[-1] - sum(a*b for a, b in zip(means, slopes)), *slopes]


def predict(coef, row):
    return sum(a*b for a, b in zip(coef, row))


def rmse(errors):
    return math.sqrt(stats.mean(e*e for e in errors))


def tau(pairs):
    concordance = x_pairs = y_pairs = 0
    for i, (x, y) in enumerate(pairs):
        for u, v in pairs[:i]:
            x_pairs += x != u
            y_pairs += y != v
            concordance += ((x > u) - (x < u))*((y > v) - (y < v))
    return concordance/math.sqrt(x_pairs*y_pairs) if x_pairs and y_pairs else None


def quantile(values, q):
    ordered = sorted(values)
    return ordered[math.ceil(q*len(ordered))-1]


def calibrate(rows, features, target):
    groups = defaultdict(list)
    for r in rows:
        groups[provider(r)].append([1., *(100*float(r["pub_"+i]) for i in features), float(r[target])])
    all_rows = [r for g in groups.values() for r in g]
    top_cut = max(r[-1] for r in all_rows) - 3.
    total = outer_product_sum(all_rows)
    moments = {g: outer_product_sum(x) for g, x in groups.items()}
    # Outer leave-one-provider-out. Within each outer training set select the form
    # by five deterministic publisher-disjoint folds, with all scaling train-only.
    folds = [sorted(groups)[i::5] for i in range(5)]
    fold_moments = [outer_product_sum([r for g in fold for r in groups[g]]) for fold in folds]
    nested, errors = [], {form: [] for form in FORMS}
    for g, held in groups.items():
        train = subtract(total, moments[g])
        inner = {form: [] for form in FORMS}
        for fold, fold_sum in zip(folds, fold_moments):
            validation = [r for h in fold if h != g for r in groups[h]]
            training = subtract(train, subtract(fold_sum, moments[g]) if g in fold else fold_sum)
            for form in FORMS:
                coef = fit(training, form)
                inner[form].extend(predict(coef, r)-r[-1] for r in validation)
        winner = min(FORMS, key=lambda form: rmse(inner[form]))
        for form in FORMS:
            coef = fit(train, form)
            for r in held:
                yhat = predict(coef, r)
                errors[form].append(yhat-r[-1])
                if form == winner:
                    nested.append((g, yhat, r[-1]))
    winner = min(FORMS, key=lambda form: rmse(errors[form]))
    coef = fit(total, winner)
    err = [p-y for _, p, y in nested]
    top = [(p,y) for _, p,y in nested if y >= top_cut]
    # Resample complete held-out publisher blocks for uncertainty on the diagnostics.
    blocks = defaultdict(list)
    for g, p, y in nested:
        blocks[g].append((p,y))
    rng = random.Random(742)
    rmses, taus = [], []
    for _ in range(500):
        pairs = [row for g in rng.choices(sorted(blocks), k=len(blocks)) for row in blocks[g]]
        rmses.append(rmse([p-y for p,y in pairs]))
        t = tau([(p,y) for p,y in pairs if y >= top_cut])
        if t is not None:
            taus.append(t)
    band = lambda v: [quantile(v, .025), quantile(v, .975)]
    return {"form": winner, "intercept": coef[0], "weights": dict(zip(features,coef[1:])),
            "validation": {"n": len(rows), "providers": len(groups), "top_n": len(top), "top_cut": top_cut,
                           "candidate_lopo_rmse": {f: rmse(e) for f,e in errors.items()},
                           "nested_lopo_rmse": rmse(err), "rmse_bootstrap95": band(rmses),
                           "top_kendall_b": tau(top), "top_kendall_bootstrap95": band(taus),
                           "abs_error_q95": quantile([abs(e) for e in err], .95)}}


def public_fit(points):
    """OLS with intercept. Both axes are public skill points (0–100)."""
    n = len(points)
    mx = stats.fmean(x for x, _ in points)
    my = stats.fmean(y for _, y in points)
    slope = sum((x-mx)*(y-my) for x, y in points) / sum((x-mx)**2 for x, _ in points)
    intercept = my - slope*mx
    residual_sd = math.sqrt(sum((y-intercept-slope*x)**2 for x, y in points)/(n-2))
    return {"slope": slope, "intercept": intercept, "residual_sd": residual_sd, "n": n}


def public_profiles(rows, feature_ids, catalog, audit_dir):
    scores = {r["engine"]: {i: 100*float(r["pub_"+i]) for i in catalog if r.get("pub_"+i)}
              for r in rows}
    checked = defaultdict(list)
    for i, bench in catalog.items():
        engines = [engine for engine, vector in scores.items() if i in vector]
        if len(engines) < 3:
            continue
        points = [(overall_level(scores[e], feature_ids, i), scores[e][i]) for e in engines]
        bench["public_profile"] = public_fit(points)
        if audit_dir:
            for j, (engine, (level, score)) in enumerate(zip(engines, points)):
                # Hold out the model for both the predicted mean and the residual SD.
                fit = public_fit(points[:j] + points[j+1:])
                line = upper_line(fit, level)
                checked[engine].append((i, level, score, line, unusually_high(score, 0., line)))
    if audit_dir:
        write_audit(audit_dir, rows, checked)


def write_audit(folder, rows, checked):
    folder.mkdir(parents=True, exist_ok=True)
    order = [r["engine"] for r in sorted(rows, key=lambda r: (-float(r["full"]), r["engine"]))]
    counts = {e: sum(cell[-1] for cell in checked[e]) for e in order}
    ranked = sorted(order, key=lambda e: (-counts[e], e))
    with (folder/"models.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["flag_count_rank", "engine", "full_rank", "eligible", "flagged", "benchmark_ids_flagged"])
        for e in ranked:
            ids = sorted((int(cell[0]) for cell in checked[e] if cell[-1]))
            writer.writerow([1+sum(v > counts[e] for v in counts.values()), e, order.index(e)+1,
                             len(checked[e]), counts[e], " ".join(map(str, ids))])
    with (folder/"cells.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["engine", "benchmark_id", "overall_level", "public_score", "loo_upper_line", "flagged"])
        for e in order:
            for i, level, score, line, flag in sorted(checked[e], key=lambda c: int(c[0])):
                writer.writerow([e, i, level, score, line, int(flag)])
    with (folder/"rates.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["cohort", "models", "eligible", "flagged", "percent", "bootstrap95_low", "bootstrap95_high"])
        rng = random.Random(742)
        for label, engines in [("overall", order), ("top30_full", order[:30])]:
            # Resample whole models to preserve within-model dependence across benchmarks.
            def rate(sample):
                return 100*sum(counts[e] for e in sample)/sum(len(checked[e]) for e in sample)
            rates = [rate(rng.choices(engines, k=len(engines))) for _ in range(2000)]
            writer.writerow([label, len(engines), sum(len(checked[e]) for e in engines),
                             sum(counts[e] for e in engines), rate(engines),
                             quantile(rates, .025), quantile(rates, .975)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=KIT/"refs/hf-calibration.json")
    parser.add_argument("--audit-dir", type=Path, help="write leave-one-model-out public flag tables")
    args = parser.parse_args()
    if hashlib.sha256(args.index.read_bytes()).hexdigest() != PIN:
        parser.error("index SHA-256 differs from the published calibration pin")
    board = json.loads(args.index.read_bytes())
    with args.table.open(newline="") as f:
        rows = list(csv.DictReader(f))
    lookup = {r["engine"]:r for r in [*board["models"], board["jev"]]}
    if {r["engine"] for r in rows} != lookup.keys() or len(rows) != len(lookup):
        parser.error("table does not match the pinned board")
    for row in rows:
        record = lookup[row["engine"]]
        if float(row["full"]) != record["v03"]["v"] or float(row["pub"]) != record["v03"]["pub"]:
            parser.error("table contains a different aggregate score from the pinned board")
        for i in board["benchmarks"]:
            for prefix, field in (("pub_", "skill"), ("priv_", "combined")):
                value = row.get(prefix+i)
                observed = float(value) if value else None
                if observed != record["benchmarks"].get(i, {}).get(field):
                    parser.error(f"table differs from pinned board for {row['engine']} {prefix}{i}")
    with (KIT/"tune/benchmarks.csv").open(newline="") as f:
        catalog = {r["catalog_id"]:{"name":r["dataset"]} for r in csv.DictReader(f)}
    for i, spec in board["benchmarks"].items():
        bench = catalog.setdefault(i, {})
        bench.update(name=spec["short"], metric=spec["metric"], chance=spec["baseline"]["value"])
        pairs = [(100*float(r["pub_"+i]), 100*float(r["priv_"+i])) for r in rows
                 if r.get("pub_"+i) and r.get("priv_"+i)]
        if len(pairs) > 2:
            x,y = zip(*pairs)
            slope = stats.covariance(x,y)/stats.variance(x)
            intercept = stats.mean(y) - slope*stats.mean(x)
            sd = math.sqrt(sum((b-intercept-slope*a)**2 for a,b in pairs)/(len(x)-2))
            bench["twin"] = {"slope":slope, "intercept":intercept, "residual_sd":sd, "n":len(x)}
    for area,(weight,ids) in AREAS.items():
        present = [i for i in ids if catalog[str(i)].get("twin")]
        denominator = sum(1.2 if i in GOLD else 1. for i in present)
        for i in ids:
            catalog[str(i)].update(area=area, gold=i in GOLD, full_weight=(
                .6069 * weight * (1.2 if i in GOLD else 1.) / denominator if i in present else 0.))
    default = {str(json.loads(s)["catalog_id"]) for s in (KIT/"items/di/index.jsonl").read_text().splitlines()}
    features = [i for i in sorted(default,key=int) if catalog[i].get("metric")=="accuracy"
                and catalog[i].get("area") and all(r.get("pub_"+i) for r in rows)]
    public_profiles(rows, features, catalog, args.audit_dir)
    result = {"public_level_features":features, "schema_version":1, "index_sha256":PIN, "table_sha256":hashlib.sha256(args.table.read_bytes()).hexdigest(),
              "benchmarks":catalog, "full":calibrate(rows,features,"full"),
              "public":calibrate(rows,features,"pub")}
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(json.dumps(result["full"]["validation"], sort_keys=True))


if __name__ == "__main__":
    main()
