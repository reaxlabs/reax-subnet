"""Checker 1.6.3 (28 Nov 2026): the parent fit of a merge is measured from the declared parents' common ancestor (RULES 3.2: "weights of a parent's own ancestors
count as part of that parent, so moving your weights back towards the base is allowed"). World: root -> K (list model with a big change) -> three entries of other holders, each a
fine-tune of K. A task-arithmetic merge E1 + E2 + E3 - 2 x K is in the weights of all three; measured from the root (1.6.2) the non-negative fit cannot use the negative K term and
clamps one parent to 0. Every test here except the linear-merge control fails on checker 1.6.2 (on 1.6.2 the misdeclared control does not confirm even the parents that
are in the weights)."""
import numpy as np
import pytest

from synth import REV, World, combine, delta, finetune, make_base
from test_merge import prec
from test_pipeline import codes, run

ROOT, K = "org/root@" + REV(1), "org/karp@" + REV(2)
E = {n: "%s/e%d@%s" % (h, n, REV(20 + n)) for n, h in ((1, "alice"), (2, "bob"), (3, "carl"))}


@pytest.fixture(scope="module")
def kw(tmp_path_factory):
    w = World(tmp_path_factory.mktemp("kw"))
    root = make_base(1)
    w.add("org/root", root, kind="official", rev=REV(1), public_at="2025-06-01T00:00:00Z")
    k = finetune(root, 61, 1.5)
    w.add("org/karp", k, kind="list", start=ROOT, listed="both", rev=REV(2), public_at="2025-07-01T00:00:00Z")
    t = {"root": root, "K": k}
    for n, scale in ((1, 0.6), (2, 0.35), (3, 0.25)):
        t["E%d" % n] = finetune(k, 70 + n, scale)
        repo = E[n].split("@")[0]
        w.add(repo, t["E%d" % n], kind="entry", start=K, block=500 + n, uid=20 + n, result="PASS", rev=REV(20 + n), public_at="2026-01-02T00:00:00Z")
    w.tensors = t
    w.list_path = w.finish()
    return w


def parents3(shares=(0.34, 0.33, 0.33)):
    return [(E[n], "entry", s, 20 + n) for n, s in zip((1, 2, 3), shares)]


def ta(w, names, own_seed=88):
    """task arithmetic from K: K + sum(model - K) (+ a small own change)"""
    t = w.tensors
    c = combine(t["K"], *[(1.0, delta(t[n], t["K"])) for n in names])
    return finetune(c, own_seed, 0.05)


def test_a_task_arithmetic_merge_moving_back_to_the_common_base_is_confirmed(kw):
    res = run(kw, "dina/ta3", ta(kw, ["E1", "E2", "E3"]), prec("dina/ta3", parents3()))
    assert res["result"] == "PASS", (res["reasons"], [(p["key"], p["measured_weight"]) for p in res.get("parents", [])])
    assert [p["confirmed"] for p in res["parents"]] == [True, True, True]
    for p in res["parents"]:
        assert p["measured_weight"] == pytest.approx(1.0, abs=0.06) and p["measured_lower_bound"] > 0.5
    fit = res["parents_fit"]["A"]
    assert fit["error"] is None


def test_the_fit_from_the_family_root_is_kept_as_information_and_shows_the_1_6_2_clamp(kw):
    """the 1.6.2 result for the same entry (information only): measured from the root at least one parent is clamped to about 0 on every sample - the fault of the dispute"""
    res = run(kw, "dina/ta3b", ta(kw, ["E1", "E2", "E3"], own_seed=89), prec("dina/ta3b", parents3()))
    assert res["result"] == "PASS", res["reasons"]
    assert res["weights"]["fit_reference"] == K and res["weights"]["root"] == ROOT
    for sid in ("A", "B"):
        s = res["weights"]["samples"][sid]
        assert s["parents_fit"]["reference"] == K
        root_fit = s["parents_fit_from_root"]
        assert len(root_fit) == 3 and min(d["weight"] for d in root_fit) < 0.05, root_fit
        assert [round(d["weight"], 1) for d in s["parents"]] == [1.0, 1.0, 1.0]
    assert any("common ancestor org/karp" in n for n in res.get("notes", [])), res.get("notes")


def test_a_declared_parent_that_is_not_in_the_weights_is_still_not_confirmed(kw):
    """control: E1 + E2 - K, but E3 declared too -> E3 not found (measured from K it reads about 0)"""
    res = run(kw, "dina/ta2", ta(kw, ["E1", "E2"]), prec("dina/ta2", parents3()))
    assert res["result"] == "NEEDS_CORRECTION" and codes(res, "N") == ["parents_not_confirmed"], res["reasons"]
    assert [p["confirmed"] for p in res["parents"]] == [True, True, False]
    assert abs(res["parents"][2]["measured_weight"]) < 0.05


def test_a_linear_merge_of_the_same_parents_is_confirmed_at_its_shares(kw):
    t = kw.tensors
    c = finetune(combine(t["K"], *[(s, delta(t[n], t["K"])) for s, n in ((0.5, "E1"), (0.3, "E2"), (0.2, "E3"))]), 90, 0.05)
    res = run(kw, "dina/lin3", c, prec("dina/lin3", parents3((0.5, 0.3, 0.2))))
    assert res["result"] == "PASS", res["reasons"]
    assert [round(p["measured_weight"], 1) for p in res["parents"]] == [0.5, 0.3, 0.2]


def test_merge_base_is_the_single_lowest_common_ancestor_and_never_the_root(kw):
    from reax_lineage.check import Check
    db = kw.db
    assert Check.merge_base(db, [E[1], E[2], E[3]], ROOT) == K
    assert Check.merge_base(db, [E[1], K], ROOT) is None               # a parent that is the base itself: 1.6.2 behaviour
    assert Check.merge_base(db, [E[1], ROOT], ROOT) is None            # the lowest common ancestor is the root: 1.6.2 behaviour
    assert Check.merge_base(db, [E[1], "nobody/x@" + REV(9)], ROOT) is None     # a parent outside the comparison set
    assert Check.merge_base(db, [E[1]], ROOT) is None


@pytest.fixture(scope="module")
def qw(tmp_path_factory):
    """root -> karp (list) -> Q, a still-PRIVATE entry of hank -> two public entries of hank on Q; root -> karp2 (list, no Sample-B fingerprint) -> two public entries."""
    w = World(tmp_path_factory.mktemp("qw"))
    root = make_base(1)
    w.add("org/root", root, kind="official", rev=REV(1), public_at="2025-06-01T00:00:00Z")
    k = finetune(root, 61, 1.5)
    w.add("org/karp", k, kind="list", start=ROOT, listed="both", rev=REV(2), public_at="2025-07-01T00:00:00Z")
    q = finetune(k, 62, 0.8)
    Q = w.add("hank/q", q, kind="entry", start=K, block=490, uid=31, result="PASS", rev=REV(30), private=True)
    t = {"root": root, "K": k, "Q": q}
    for n in (4, 5):
        t["E%d" % n] = finetune(q, 70 + n, 0.4)
        w.add("hank/e%d" % n, t["E%d" % n], kind="entry", start=Q, block=500 + n, uid=31, result="PASS", rev=REV(30 + n), public_at="2026-01-02T00:00:00Z")
    k2 = finetune(root, 63, 1.5)
    K2 = w.add("org/karp2", k2, kind="list", start=ROOT, listed="both", rev=REV(3), public_at="2025-07-01T00:00:00Z", write=False)     # not on the hub
    t["K2"] = k2
    for n in (6, 7):
        t["E%d" % n] = finetune(k2, 70 + n, 0.4)
        w.add("ivy%d/e%d" % (n, n), t["E%d" % n], kind="entry", start=K2, block=500 + n, uid=40 + n, result="PASS", rev=REV(30 + n), public_at="2026-01-02T00:00:00Z")
    del w.db.models[K2]["fp"]["B"]                # the base has no Sample-B fingerprint (and is not on the hub as a repo for B)
    w.tensors = t
    w.list_path = w.finish()
    return w


def _ta_from(w, base, names, own_seed):
    t = w.tensors
    return finetune(combine(t[base], *[(1.0, delta(t[n], t[base])) for n in names]), own_seed, 0.05)


@pytest.mark.parametrize("dry", [False, True])
def test_a_private_common_ancestor_is_never_the_reference_and_never_named(qw, dry):
    from reax_lineage.check import Check
    p = [("hank/e4@" + REV(34), "entry", 0.5, 31), ("hank/e5@" + REV(35), "entry", 0.5, 31)]
    assert Check.merge_base(qw.db, [p[0][0], p[1][0]], ROOT) is None
    res = run(qw, "dina/qta%d" % dry, _ta_from(qw, "Q", ["E4", "E5"], 91), prec("dina/qta%d" % dry, p), dry=dry)
    w = res["weights"]
    assert w["fit_reference"] == ROOT
    assert all(s["parents_fit"]["reference"] == ROOT and "parents_fit_from_root" not in s for s in w["samples"].values())
    # the new keys and texts never name the private entry (the bar list names it with `private` + `public_name`, as since 1.6.0)
    assert "hank/q@" not in json_dump({"ref": w["fit_reference"], "samples": [s["parents_fit"] for s in w["samples"].values()], "notes": res["notes"], "reasons": res["reasons"]})


def test_a_base_without_a_fingerprint_on_one_sample_means_the_root_on_every_sample(qw):
    p = [("ivy6/e6@" + REV(36), "entry", 0.5, 46), ("ivy7/e7@" + REV(37), "entry", 0.5, 47)]
    res = run(qw, "dina/k2ta", _ta_from(qw, "K2", ["E6", "E7"], 92), prec("dina/k2ta", p))
    w = res["weights"]
    assert w["fit_reference"] == ROOT, res.get("notes")
    assert {s["parents_fit"]["reference"] for s in w["samples"].values()} == {ROOT}
    assert any("could not be read" in n for n in res["notes"])


def json_dump(x):
    import json
    return json.dumps(x, default=str)


def test_a_declared_parent_that_is_the_common_ancestor_keeps_the_1_6_2_fit_from_the_root(kw):
    """Found by the replay of every stored result (28 Nov): a record declaring K itself next to a fine-tune of K. Measured from K, K has no change and could never be found; 1.6.3 keeps the
    1.6.2 fit from the root for it, so its result does not change (here a linear 0.8 E1 + 0.2 K merge: both parents found)."""
    t = kw.tensors
    c = finetune(combine(t["K"], (0.8, delta(t["E1"], t["K"]))), 93, 0.05)
    res = run(kw, "dina/kself", c, prec("dina/kself", [(E[1], "entry", 0.8, 21), (K, "list", 0.2)]))
    w = res["weights"]
    assert w["fit_reference"] == ROOT and {s["parents_fit"]["reference"] for s in w["samples"].values()} == {ROOT}
    assert all("parents_fit_from_root" not in s for s in w["samples"].values())
    assert res["result"] == "PASS" and [p["confirmed"] for p in res["parents"]] == [True, True], (res["reasons"], [(p["key"], p["measured_weight"]) for p in res["parents"]])


@pytest.fixture(scope="module")
def aw(tmp_path_factory):
    """root -> karp (list) -> an entry on karp; karp at ANOTHER revision with the same weights, listed with start = the first revision; a near copy (bf16-level change)."""
    w = World(tmp_path_factory.mktemp("aw"))
    root = make_base(1)
    w.add("org/root", root, kind="official", rev=REV(1), public_at="2025-06-01T00:00:00Z")
    k = finetune(root, 61, 1.5)
    w.add("org/karp", k, kind="list", start=ROOT, listed="both", rev=REV(2), public_at="2025-07-01T00:00:00Z")
    e1 = finetune(k, 71, 0.6)
    w.add("alice/e1", e1, kind="entry", start=K, block=501, uid=21, result="PASS", rev=REV(21), public_at="2026-01-02T00:00:00Z")
    w.add("org/karp", k, kind="list", start=K, listed="both", rev=REV(9), public_at="2025-08-01T00:00:00Z")
    near = finetune(k, 64, 0.002)
    w.add("mirror/karp", near, kind="list", start=K, listed="both", rev=REV(10), public_at="2025-08-01T00:00:00Z")
    w.tensors = {"root": root, "K": k, "E1": e1, "near": near}
    w.list_path = w.finish()
    return w


@pytest.mark.parametrize("alias", ["org/karp@" + REV(9), "mirror/karp@" + REV(10)])
def test_a_declared_parent_that_is_a_copy_of_the_base_keeps_the_1_6_2_fit_from_the_root(aw, alias):
    """critic R3-S1: another revision of the base with the same weights, or a near copy, declared next to a fine-tune of the base: measured from the base it could never be
    found, so the fit stays from the root (1.6.2: PASS at 0.8 / 0.2)."""
    t = aw.tensors
    c = finetune(combine(t["K"], (0.8, delta(t["E1"], t["K"]))), 94, 0.05)
    res = run(aw, "dina/alias%d" % len(alias), c, prec("dina/alias%d" % len(alias), [(E[1], "entry", 0.8, 21), (alias, "list", 0.2)]))
    w = res["weights"]
    assert w["fit_reference"] == ROOT, res.get("notes")
    assert any("no change of its own" in n for n in res["notes"]), (res["notes"], res["weights"].get("fit_reference"), res["result"], res["reasons"])
    assert res["result"] == "PASS" and [p["confirmed"] for p in res["parents"]] == [True, True], (res["reasons"], [(p["key"], p["measured_weight"]) for p in res["parents"]])


def _qv_only(base, seed, scale):
    """a LoRA-like fine-tune: only q_proj / v_proj of every layer change"""
    rng = np.random.default_rng(seed)
    out = {k: v.copy() for k, v in base.items()}
    for k, v in base.items():
        if k.endswith("q_proj.weight") or k.endswith("v_proj.weight"):
            out[k] = v + (rng.standard_normal(v.shape) * v.std() * scale).astype(np.float32)
    return out


@pytest.fixture(scope="module")
def lw(tmp_path_factory):
    w = World(tmp_path_factory.mktemp("lw"))
    root = make_base(1)
    w.add("org/root", root, kind="official", rev=REV(1), public_at="2025-06-01T00:00:00Z")
    k = finetune(root, 61, 1.5)
    w.add("org/karp", k, kind="list", start=ROOT, listed="both", rev=REV(2), public_at="2025-07-01T00:00:00Z")
    t = {"root": root, "K": k}
    for n, scale in ((1, 0.6), (2, 0.35)):
        t["E%d" % n] = finetune(k, 70 + n, scale)
        w.add(E[n].split("@")[0], t["E%d" % n], kind="entry", start=K, block=500 + n, uid=20 + n, result="PASS", rev=REV(20 + n), public_at="2026-01-02T00:00:00Z")
    t["L"] = _qv_only(k, 75, 0.6)
    w.add("dan/lora-qv", t["L"], kind="entry", start=K, block=505, uid=25, result="PASS", rev=REV(25), public_at="2026-01-02T00:00:00Z")
    w.tensors = t
    w.list_path = w.finish()
    return w


def test_a_lora_subset_parent_is_not_an_alias_of_the_base(lw):
    """critic r4 MUST-1: a parent that trained only q/v leaves most tensors equal to the base; the pooled ratio (not a median over tensors) keeps the base reference, so the
    task-arithmetic merge E1 + E2 + L - 2 x K is confirmed (r4 with the median: NEEDS_CORRECTION from the root)."""
    from reax_lineage.check import Check
    import numpy as np
    from synth import fp_of
    t = lw.tensors
    B, R, L = (fp_of(t[n], "x/" + n, "r") for n in ("K", "root", "L"))
    assert Check.alias_of_base(B, R, [L]) is None
    c = finetune(combine(t["K"], *[(1.0, delta(t[n], t["K"])) for n in ("E1", "E2", "L")]), 95, 0.05)
    res = run(lw, "dina/lora3", c, prec("dina/lora3", [(E[1], "entry", 0.4, 21), (E[2], "entry", 0.3, 22), ("dan/lora-qv@" + REV(25), "entry", 0.3, 25)]))
    assert not any("no change of its own" in n for n in res["notes"]), res["notes"]
    assert res["weights"]["fit_reference"] == K
    assert res["result"] == "PASS" and [p["confirmed"] for p in res["parents"]] == [True, True, True], (res["reasons"], [(p["key"], p["measured_weight"]) for p in res["parents"]])
