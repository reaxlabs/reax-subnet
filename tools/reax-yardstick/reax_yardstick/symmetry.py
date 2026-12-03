"""Deterministic paired option-order probes, compared in the original answer space."""
import math
import random
import re
from statistics import stdev

from .common import sha256_text
from .readout import hf_wire

SEED = "reax-option-order-v1"


def sample(pairs, n):
    if not n:
        return []
    return sorted(pairs, key=lambda pair: sha256_text(SEED + "|" + pair[1]["id"]))[:n]


def refers_to_position(criteria):
    # Moving an option such as "both of the above" would change the question.
    return any(re.search(r"\b(?:all|none|both|either|neither|any) of the (?:above|below|preceding|following)\b",
                         str(description), re.I) for description in criteria.values())


def shuffled(keys, rid, qid):
    keys = list(keys)
    order = keys.copy()
    rng = random.Random(f"{SEED}|{rid}|{qid}")
    rng.shuffle(order)
    if len(keys) > 1 and order == keys:
        order = order[1:] + order[:1]
    return order


def permute(request, gold, style):
    """Return a new request and display-key -> original-key maps for each question."""
    rid = gold["id"]
    questions, maps = {}, {}
    if style == "own":
        from .own import reference_scorer
        v5 = reference_scorer()
        rendered = []
        for i, question in enumerate(gold["item"]["questions"]):
            criteria = dict(question["criteria"])
            if gold["item"]["idk"]:
                criteria.setdefault(v5.IDK_KEY, v5.IDK_TEXT)
            if refers_to_position(criteria):
                rendered.append(request["questions"][i])
                continue
            order = shuffled(criteria, rid, i)
            q = v5.render_question(request["state"], {**question, "criteria": {k: criteria[k] for k in order}})
            rendered.append(vars(q))
            maps[i] = {k: k for k in order}
        return {**request, "questions": rendered}, maps

    for qid, q in hf_wire(request)["questions"].items():
        criteria = q.get("criteria", {}) if q["type"] != "noul" else {"false": "False", "true": "True"}
        if refers_to_position(criteria):
            questions[qid] = q
            continue
        order = shuffled(criteria, rid, qid)
        # Semantic keys and ordinal scores retain their meaning. Reassign opaque letter
        # codes only if the surrounding text does not refer to an existing code.
        keys = list(criteria)
        context = " ".join(map(str, [request["state"], q.get("instructions", ""), *criteria.values()]))
        relabel = (request["questions"][qid]["type"] == "choice" and all(criteria.values())
                   and all(re.fullmatch(r"[A-Z]", k) for k in keys)
                   and not any(re.search(rf"\b{k}\b", context) for k in keys))
        display = keys if relabel else order
        maps[qid] = dict(zip(display, order))
        questions[qid] = {**q, "type": "choice", "criteria": {k: criteria[original] for k, original in maps[qid].items()}}
    return {**request, "questions": questions}, maps


def answers(response, own=False):
    """Map qid to (chosen key, full probability vector). Binary ties follow the kit."""
    if own:
        groups = response.get("probs", [])
        if isinstance(groups, dict):
            groups = [groups]
        return {i: (max(p, key=p.get), p) for i, p in enumerate(groups) if p}
    result = {}
    for qid, a in response.get("answers", {}).items():
        if "noul" in a:
            p = a["noul"]
            result[qid] = ("true" if p >= .5 else "false", {"false": 1-p, "true": p})
        else:
            result[qid] = (a.get("choice", a.get("score")), a.get("probabilities", {}))
    return result


def compare(original, repeated, maps, own):
    before, after = answers(original, own), answers(repeated, own)
    flips, distances = [], []
    for qid, key_map in maps.items():
        if len(key_map) < 2:
            continue
        choice, p = before.get(qid, (None, {}))
        other, q = after.get(qid, (None, {}))
        if choice not in p or other not in q or set(p) != set(key_map.values()) or set(q) != set(key_map):
            continue
        flips.append(choice != key_map[other])
        distances.append(.5 * sum(abs(q[k] - p[original_key]) for k, original_key in key_map.items()))
    return flips, distances


def paired_stats(groups):
    """Question-weighted mean and item-clustered standard error of that mean."""
    n = sum(map(len, groups))
    if not n:
        return None, None
    average = sum(map(sum, groups)) / n
    residuals = [sum(group) - len(group) * average for group in groups]
    se = stdev(residuals) * math.sqrt(len(groups)) / n if len(groups) > 1 else None
    return average, se


def summarize(pairs, baseline, repeats, style, n):
    flips, distances = [], []
    sampled = sample(pairs, n)
    for req, gold in sampled:
        first = baseline.get(gold["id"], {})
        repeat = repeats.get(gold["id"], {})
        if any(r.get("status") != "ok" or r.get("failure_kind") for r in (first, repeat)):
            continue
        _, maps = permute(req, gold, style)
        f, d = compare(first["response"], repeat["response"], maps, style == "own")
        if f:
            flips.append(f)
            distances.append(d)
    flip, flip_se = paired_stats(flips)
    tv, tv_se = paired_stats(distances)
    return {"requested": n, "selected_items": len(sampled), "paired_items": len(flips),
            "paired_questions": sum(map(len, flips)), "flip_share": flip, "flip_se": flip_se,
            "mean_tv": tv, "tv_se": tv_se}
