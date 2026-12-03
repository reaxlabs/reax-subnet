"""Optional report-only check on the pinned public v5.1 dev set in this checkout."""
import hashlib
import json
from pathlib import Path
from statistics import stdev

from . import items

DEVSET = Path(__file__).resolve().parents[3] / "eval-v5/devset-v1/dev.jsonl"
DEVSET_SHA = "64ef7f8620961c8e4b9d43e275d4261544a20c801371f68889bbed60cf5bb404"
LABEL = "private-style (own fresh items; public, so do not train on them)"


def reference_scorer():
    try:
        from reax_subnet.spec import v5
    except ImportError as exc:
        raise ValueError("PV-OWN needs NumPy and the checkout's src directory on PYTHONPATH") from exc
    return v5


def load(limit):
    data = DEVSET.read_bytes()
    if hashlib.sha256(data).hexdigest() != DEVSET_SHA:
        raise ValueError("PV-OWN public dev set SHA-256 mismatch")
    v5 = reference_scorer()
    rows = [json.loads(line) for line in data.splitlines()]
    selected = set(items.subsample(sorted(row["id"] for row in rows), limit))
    pairs = []
    for row in rows:
        if row["id"] not in selected:
            continue
        questions = []
        gold = []
        for q in row["questions"]:
            rendered = v5.render_question(row.get("state"), q, row["idk"])
            questions.append({"system": rendered.system, "user": rendered.user,
                              "codes": rendered.codes, "keys": rendered.keys})
            gold.append(q["expected"])
        request = {"state": row.get("state"), "questions": questions, "_evaluation": {"run_id": row["id"]}}
        pairs.append((request, {"id": row["id"], "answers": gold, "item": row}))
    return pairs, {"indexed": len(selected), "loaded": len(pairs), "missing": [], "hash_mismatch": [],
                   "source": "public v5.1 dev set", "sha256": DEVSET_SHA}


def assess(pairs, journals):
    """Use v5's raw part scores and bootstrap items within each task type."""
    import numpy as np
    v5 = reference_scorer()
    rows = [gold["item"] for _, gold in pairs]
    probs = {entry["run_id"]: entry["response"]["probs"] for entry in journals if entry["status"] == "ok"}
    scored = {row["id"] for row in rows if row["id"] in probs}
    report = {"kind": LABEL, "weight": 0, "sha256": DEVSET_SHA, "answered": len(scored),
              "selected": len(rows), "parts": {}}
    if len(scored) != 300:
        report["reason"] = "T and N require responses on all 300 pinned dev items."
        return report, scored
    rng = np.random.default_rng(742)
    for part in ("T", "N"):
        part_rows = [r for r in rows if r["part"] == part]
        table = v5.item_table(part_rows, probs)
        meta = v5.type_meta(part_rows)

        def score(weights):
            types = v5.type_scores(table, weights)
            return v5.aggregate_areas(types, meta)[0] if part == "T" else v5.aggregate_tasks(types)

        reps = []
        for _ in range(400):
            weights = np.zeros(len(part_rows))
            for idx in table.idx.values():
                weights[idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)))
            reps.append(score(weights))
        report["parts"][part] = {"score": score(None), "se": stdev(reps), "n": len(part_rows)}
    return report, scored
