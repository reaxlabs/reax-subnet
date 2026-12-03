"""Public PV-HF sample metrics that need the original choices at scoring time."""
import math
from collections import Counter, defaultdict
from statistics import mean

# These tasks have a shared vocabulary within a benchmark. Positive-class F1 tasks
# need an identifiable positive class, and iSarcasm uses just its English A track.
MACRO = {"4", "5", "11", "12", "37", "39", "41", "42"}
POSITIVE_F1 = {"40": {"true", "yes", "sarcastic"}, "59": {"true", "yes", "hallucinated", "hallucination"}}


def public_f1(hist, positive):
    gold, predicted, hits = Counter(), Counter(), Counter()
    for (a, b), count in hist.items():
        gold[a] += count
        predicted[b] += count
        if a == b:
            hits[a] += count
    labels = sorted(k for k in gold.keys() | predicted.keys() if gold[k]+predicted[k])
    if positive:
        return 100 * 2 * hits[True] / max(1, gold[True]+predicted[True])
    return 100 * mean(2 * hits[k] / (gold[k]+predicted[k]) for k in labels)


def f1_metrics(pairs, journal, bench_ids, tracks):
    by_id = {j["run_id"]: j for j in journal if j["status"] == "ok"}
    cases = defaultdict(list)
    for req, gold in pairs:
        rid = gold["id"]
        bid = bench_ids.get(rid)
        if rid not in by_id or (bid not in MACRO and bid not in POSITIVE_F1):
            continue
        if bid == "40" and tracks.get(rid) != "iSarcasmEval-A-En":
            continue
        case = Counter()
        for key, question in req["questions"].items():
            target = gold["answers"].get(key)
            if target is None:
                continue
            answer = by_id[rid]["response"]["answers"].get(key, {})
            label = answer.get("choice", answer.get("score"))
            if isinstance(target, bool) and "noul" in answer:
                label = answer["noul"] >= .5
            if label is None:
                break
            if bid in POSITIVE_F1 and not isinstance(target, bool):
                positive = [str(k) for k in question.get("criteria", {}) if str(k).lower() in POSITIVE_F1[bid]]
                if len(positive) != 1:
                    break
                label, target = str(label) == positive[0], str(target) == positive[0]
            if bid in MACRO:
                target, label = str(target), str(label)
            case[target, label] += 1
        else:
            if case:
                cases[bid].append(case)
    result = {}
    for bid, observations in cases.items():
        counts = Counter()
        for obs in observations:
            counts.update(obs)
        positive = bid in POSITIVE_F1
        score = public_f1(counts, positive)
        n = len(observations)
        se = None
        if n > 1:
            # Jackknife by item, keeping multiple decisions from a case together.
            deletions = []
            for obs in observations:
                counts.subtract(obs)
                deletions.append(public_f1(counts, positive))
                counts.update(obs)
            avg = mean(deletions)
            se = math.sqrt((n-1)/n * sum((v-avg)**2 for v in deletions))
        result[bid] = {"n": n, "score": score, "se": se,
                       "metric": "positive-class F1" if positive else "macro-F1",
                       "eligible_n": sum(1 for rid, i in bench_ids.items() if i == bid and
                                         (bid != "40" or tracks.get(rid) == "iSarcasmEval-A-En"))}
    return result
