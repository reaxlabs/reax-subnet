"""Descriptive measurements on original kit requests. Nothing here enters the scorer."""
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from . import items, scoring, symmetry
from .common import read_json, read_jsonl_tolerant

LABEL = "Diagnostic, not part of the score."
HF_RULE = "HF DI counts abstention and unanswered requests as wrong."
JEV_NOTE = ("JevBench Capability averages Intelligence and Calibration. Its public methodology leaves "
            "the normalized Calibration formula to the versioned scorer. ECE and Brier below describe kit items.")
FORMAT_WARNING = "Serving format changes the score; HF evaluates your model in its native setup."
FAILURES = ("truncated", "context_exceeded", "unsupported", "refused", "errored")


def classify_failure(row):
    declared = row.get("failure_kind") or row.get("status")
    if declared in {"abstained", "unanswered", "unscorable"}:
        return "unanswered"
    if declared in FAILURES:
        return declared
    if declared == "ok":
        return None
    message = str(row.get("error", "")).lower()
    if "truncat" in message:
        return "truncated"
    if re.search(r"context[_ ]length|maximum context|context window|prompt (?:is )?too long|maximum model length", message):
        return "context_exceeded"
    if re.search(r"unsupported|not supported|too many (labels|options)|option count .* outside", message):
        return "unsupported"
    if "connection refused" not in message and re.search(r"refus(al|ed)|content[_ ]filter", message):
        return "refused"
    return "errored"


def calibration(observations):
    bins = [0.] * 15
    wrong = []
    brier = gap = 0.
    for p, label, chosen in observations:
        confidence = max(p.values())
        correct = chosen == label
        delta = confidence - correct
        bins[min(14, int(15 * confidence))] += delta
        gap += delta
        brier += sum((value - (k == label)) ** 2 for k, value in p.items())
        if not correct:
            wrong.append(confidence)
    n = len(observations)
    return {"questions": n, "wrong": len(wrong), "ece_15": sum(map(abs, bins)) / n if n else None,
            "brier": brier / n if n else None, "confidence_minus_accuracy": gap / n if n else None,
            "mean_top_probability_wrong": mean(wrong) if wrong else None}


def serving_warnings(execution):
    warnings = []
    for capture in execution.get("captures") or [execution]:
        dtype = str(capture.get("dtype", "unknown")).lower().removeprefix("torch.")
        quant = str(capture.get("weight_quantization", ""))
        name = str(capture.get("engine", {}).get("served_model", ""))
        if dtype not in {"bf16", "bfloat16", "auto", "unknown", "none", ""}:
            warnings.append(f"Reported dtype {dtype}. {FORMAT_WARNING}")
        for value in (quant, name):
            match = re.search(r"(?<![a-z0-9])(?:nvfp4|mxfp4|nf4|(?:u?int|fp)[2-7]|w[2-7]a(?:8|16)|[2-7][- ]?bit)(?![a-z0-9])", value, re.I)
            if match:
                warnings.append(f"{'Weight format' if value == quant else 'Served model name indicates'} {match[0]}. {FORMAT_WARNING}")
                break
    return list(dict.fromkeys(warnings))


def option_counts(req, own):
    if own:
        return [len(q["keys"]) for q in req["questions"]]
    return [2 if q["type"] == "noul" else len(q.get("criteria", [])) for q in req["questions"].values()]


def correct_and_observations(req, gold, response, own, probs=None):
    if probs is None:
        probs = symmetry.answers(response, own)
    if own:
        labels = enumerate(gold["answers"])
    else:
        labels = gold["answers"].items()
    marks, observations = [], []
    for qid, label in labels:
        if label is None:
            continue
        chosen, p = probs.get(qid, (None, {}))
        if own:
            correct = chosen == str(label)
        else:
            qtype = req["questions"][qid]["type"]
            if qtype == "noul" and not isinstance(label, bool):
                continue
            correct = scoring.question_correct(qtype, response.get("answers", {}).get(qid), label)
            if qtype == "noul":
                label = str(label).lower()
        marks.append(bool(correct))
        label = str(label)
        if (chosen in p and label in p and all(isinstance(v, (int, float)) and math.isfinite(v)
                                               and 0 <= v <= 1 for v in p.values())
                and abs(sum(p.values()) - 1) <= .01):
            observations.append((p, label, chosen))
    return (mean(marks) if marks else 0.), observations


def family_report(fam, pairs, selected, rows, repeats, n, max_len):
    own = fam == "PV-OWN"
    style = "own" if own else items.FAMILIES[fam]["style"]
    counts = Counter({k: 0 for k in (*FAILURES, "missing", "answered", "unanswered")})
    observations, options, tokens = [], [], []
    credit = 0.
    for req, gold in pairs:
        options.extend(option_counts(req, own))
        row = rows.get(gold["id"])
        if row is None:
            counts["missing"] += 1
            continue
        tokens.extend(row.get("prompt_token_lengths", []))
        failure = classify_failure(row)
        if failure:
            counts[failure] += 1
            continue
        response = row.get("response") or {}
        choices = symmetry.answers(response, own)
        if not any(chosen is not None for chosen, _ in choices.values()):
            counts["unanswered"] += 1
            continue
        counts["answered"] += 1
        score, obs = correct_and_observations(req, gold, response, own, choices)
        observations.extend(obs)
        credit += score
    longest = max(tokens, default=None)
    coverage = {"selected": selected, "not_loaded": selected-len(pairs), **counts,
                "full_denominator_accuracy": credit / selected if selected else None,
                "questions": len(options), "max_options": max(options, default=None),
                "share_over_50_options": mean(k > 50 for k in options) if options else None,
                "tokenized_prompts": len(tokens), "min_prompt_tokens": min(tokens, default=None),
                "mean_prompt_tokens": mean(tokens) if tokens else None, "max_prompt_tokens": longest,
                "context_limit_below_longest": max_len < longest if longest is not None and isinstance(max_len, int) else None}
    return {"calibration": calibration(observations), "coverage": coverage,
            "symmetry": symmetry.summarize(pairs, rows, repeats, style, n)}


def journal(path):
    return {r["run_id"]: r for r in read_jsonl_tolerant(path)}


def build(loaded, loaders, out, execution, quality):
    out = Path(out)
    sym = out / "symmetry"
    sizes = read_json(sym / "selected.json", {})
    families = {}
    for fam, loader in loaders.items():
        pairs = loaded.get(fam, [])
        families[fam] = family_report(fam, pairs, loader.get("indexed", len(pairs)),
                                      journal(out / fam / "results.jsonl"), journal(sym / fam / "results.jsonl"),
                                      sizes.get(fam, 0), execution.get("max_model_len"))
        if fam in quality:
            families[fam]["coverage"]["unscorable"] = quality[fam]["n_unscorable"]
    return {"label": LABEL, "hf_rule": HF_RULE, "jevbench_method": JEV_NOTE, "families": families,
            "serving_warnings": serving_warnings(execution), "max_model_len": execution.get("max_model_len")}


def fmt(value):
    return "—" if value is None else f"{value:.3f}"


def markdown(report):
    lines = ["", "## Diagnostics", "", LABEL, "", HF_RULE, JEV_NOTE, *report["serving_warnings"]]
    for fam, row in report["families"].items():
        c, v, s = row["calibration"], row["coverage"], row["symmetry"]

        lines.extend(["", f"### {fam}", "",
                      f"- Calibration on {c['questions']} labeled questions. ECE (15 bins) {fmt(c['ece_15'])}, "
                      f"Brier {fmt(c['brier'])}, confidence minus accuracy {fmt(c['confidence_minus_accuracy'])} "
                      f"(positive = overconfident), mean top probability on {c['wrong']} wrong answers "
                      f"{fmt(c['mean_top_probability_wrong'])}.",
                      f"- Of {v['selected']} selected requests, {v['answered']} answered, {v['not_loaded']} unloaded, "
                      f"{v['missing']} missing and {v['unanswered']} unanswered. Full-denominator accuracy {fmt(v['full_denominator_accuracy'])}. "
                      + ", ".join(f"{key.replace('_', ' ')} {v[key]}" for key in FAILURES) + ".",
                      f"- Across {v['questions']} loaded questions, maximum options {v['max_options'] if v['max_options'] is not None else '—'}, "
                      f"share above 50 {fmt(v['share_over_50_options'])}. On {v['tokenized_prompts']} measured prompts, "
                      f"tokens min/mean/max {fmt(v['min_prompt_tokens'])}/{fmt(v['mean_prompt_tokens'])}/"
                      f"{fmt(v['max_prompt_tokens'])}. Served context limit {report['max_model_len']}."])
        if v.get("unscorable"):
            lines.append(f"- {v['unscorable']} unscorable item(s) excluded from the family score.")
        if v["context_limit_below_longest"]:
            lines.append("- **Served context limit is below the longest measured kit prompt.**")
        if s["requested"]:
            lines.append(f"- Option order, {s['paired_items']}/{s['selected_items']} sampled items paired, "
                         f"{s['paired_questions']} questions. Flip share {fmt(s['flip_share'])} ± {fmt(s['flip_se'])} SE, "
                         f"mean total variation {fmt(s['mean_tv'])} ± {fmt(s['tv_se'])} SE.")
        else:
            lines.append("- Option-order symmetry was off.")
    return lines
