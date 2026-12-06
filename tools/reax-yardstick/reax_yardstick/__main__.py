"""CLI.

  python3 -m reax_yardstick run --model <org/repo>@<revision> (--engine-url URL | --vllm) [options]
  python3 -m reax_yardstick score --out DIR            # rescore an existing run directory
  python3 -m reax_yardstick verify-items [--di-suite PATH ...] [--hle PATH|hub]   # check every item hash, no model
"""
import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import json
import os
import re
import sys
from pathlib import Path

from . import items as itemlib
from . import run as runlib
from . import provenance, symmetry
from .common import atomic_write_json, canonical_json, read_json, sha256_text


def parse_model(spec):
    m = re.fullmatch(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:@([0-9a-f]{7,40}|[A-Za-z0-9_.\-/]+))?", spec)
    if not m:
        raise SystemExit(f"--model must be org/repo@revision: {spec}")
    return m.group(1), m.group(2)


def add_item_args(p):
    p.add_argument("--di-suite", nargs="*", default=[], help="rebuilt Decision Index public suite files or directory (PV-HF)")
    p.add_argument("--hle", default=None, help="cais/hle test split: .parquet, .jsonl export, or 'hub' (PV-HLE)")
    p.add_argument("--families", default=",".join(itemlib.FAMILIES), help="comma list; default four preview families, optional PV-OWN public dev set")
    p.add_argument("--hf-per-benchmark", type=positive_int, help="sample up to N case groups per PV-HF benchmark from the pinned TUNE roster")
    p.add_argument("--limit", type=item_limit, default=0, help="at most N items per family (seeded; -1 or 0 selects all)")


def item_limit(value):
    value = int(value)
    if value < -1:
        raise argparse.ArgumentTypeError("item limit must be -1 or greater")
    return value


def nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return value


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


@contextmanager
def output_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another yardstick command is using {out}") from None
        yield


def cmd_run(a):
    repo, revision = parse_model(a.model)
    if a.concurrency is None:
        a.concurrency = 1 if a.native_setup else 48
    if a.vllm and (not revision or not re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise SystemExit("--vllm needs a pinned revision: --model org/repo@<commit sha>")
    if bool(a.engine_url) == bool(a.vllm):
        raise SystemExit("give exactly one of --engine-url URL or --vllm")
    if a.native_setup:
        if not a.engine_url or not revision or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise SystemExit("--native-setup needs --engine-url and a pinned model revision")
        if not a.served_model_name or not a.engine_version or not a.dtype or not a.readout_dtype or not a.max_model_len:
            raise SystemExit("--native-setup needs the served model name, engine version, model/readout dtype and context limit")
        if "PV-OWN" in a.families.split(","):
            raise SystemExit("PV-OWN uses its own prompt/readout and is unavailable with --native-setup")
        if a.api_key:
            raise SystemExit("for a native server use the S1M_INTERNAL_TOKEN environment variable")
    out = Path(a.out or f"yardstick-runs/{repo.replace('/', '--')}-{(revision or 'unpinned')[:12]}")
    with output_lock(out):
        return run_locked(a, repo, revision, out)


def run_locked(a, repo, revision, out):
    families = [f for f in a.families.split(",") if f]
    served = a.served_model_name or repo
    max_model_len = (a.max_model_len or 16384) if a.vllm else a.max_model_len
    sample = itemlib.hf_benchmark_sample(a.hf_per_benchmark) if a.hf_per_benchmark and "PV-HF" in families else None
    identity = {"model": repo, "revision": revision, "families": families, "limit": a.limit,
                "engine_url": a.engine_url, "vllm": bool(a.vllm), "served_model": served,
                "max_model_len": max_model_len if a.vllm else None,
                "items_manifest_sha256": runlib.items_manifest_sha256()}
    native_runtime = None
    if a.native_setup:
        native_runtime = {
            "setup": a.native_setup, "version": a.engine_version, "dtype": a.dtype,
            "readout_dtype": a.readout_dtype, "max_model_len": max_model_len,
        }
        identity["native_runtime"] = native_runtime
    if "PV-OWN" in families:
        from .own import DEVSET_SHA
        identity["own_devset_sha256"] = DEVSET_SHA
    if sample is not None:
        identity.update(hf_per_benchmark=a.hf_per_benchmark, hf_roster_selection_sha256=sha256_text(canonical_json(sample)))
    meta_path = out / "run.json"
    prior = read_json(meta_path)
    prior = dict(prior) if prior is not None else None
    execution = prior.pop("provenance", None) if prior is not None else None
    has_journals = any(out.glob("*/results.jsonl"))
    if prior != identity and (prior is not None or has_journals):
        raise SystemExit(f"{out} contains results for a different or unverified run; use a new --out directory")
    loaded, reports = runlib.load_all(families, a.di_suite, a.hle, a.limit, hf_sample=sample)
    for fam in families:
        r = reports[fam]
        print(f"{fam}: {r['loaded']}/{r['indexed']} items loaded" + (f" — {r['note']}" if r.get("note") else "")
              + (f"; {len(r['hash_mismatch'])} hash mismatches" if r["hash_mismatch"] else ""), file=sys.stderr)
    if not loaded:
        raise SystemExit("no items loaded")
    engine = {"mode": "engine-url" if a.engine_url else "vllm", "readout": "fast next-token label logprobs", "concurrency": a.concurrency}

    api_key = a.api_key
    if native_runtime:
        engine.update(mode="native-engine-url", readout="/v1/systemone", setup=a.native_setup,
                      setup_fidelity="unknown")
        api_key = os.environ.get("S1M_INTERNAL_TOKEN", "")

    hashes = {"manifest_sha256": identity["items_manifest_sha256"],
              "families": provenance.item_set_hashes(loaded)}
    atomic_write_json(meta_path, {**identity, **({"provenance": execution} if execution else {})})

    def go(base_url, weight_quantization=None):
        nonlocal execution
        # A resume that makes no new model calls must preserve original acquisition details.
        if any(runlib.has_pending(fam, pairs, out, a.retry_errors) for fam, pairs in loaded.items()):
            if native_runtime:
                observed = provenance.collect_native(base_url, served, native_runtime)
            else:
                observed = provenance.collect_engine(base_url, served, a.api_key, a.engine_version,
                                                     "bfloat16" if a.vllm else a.dtype, max_model_len, a.vllm)
            if weight_quantization:
                observed["weight_quantization"] = weight_quantization
            if execution is None and has_journals:
                execution = provenance.unknown_run(identity["items_manifest_sha256"])
            execution = provenance.merge_capture(execution, observed)
        execution = execution or provenance.unknown_run(identity["items_manifest_sha256"])
        execution["item_set_hashes"] = hashes
        atomic_write_json(meta_path, {**identity, "provenance": execution})
        for fam, pairs in loaded.items():
            print(runlib.run_family(fam, pairs, out, base_url, served, a.concurrency, a.timeout, api_key, a.retry_errors,
                                    progress=lambda s: print(s, file=sys.stderr), native=native_runtime is not None),
                  file=sys.stderr)

        if a.symmetry:
            sym = out / "symmetry"
            sizes = read_json(sym / "selected.json", {})
            for fam, pairs in loaded.items():
                style = "own" if fam == "PV-OWN" else itemlib.FAMILIES[fam]["style"]
                probes = [(symmetry.permute(req, gold, style)[0], gold)
                          for req, gold in symmetry.sample(pairs, a.symmetry)]
                runlib.run_family(fam, probes, sym, base_url, served, a.concurrency, a.timeout, api_key, a.retry_errors,
                                  native=native_runtime is not None)
                sizes[fam] = a.symmetry
                atomic_write_json(sym / "selected.json", sizes)

    if a.engine_url:
        go(a.engine_url, a.weight_quantization)
    else:
        from . import serve
        mdir = serve.stage(repo, revision, out / "work", log=lambda s: print(s, file=sys.stderr))
        port = serve.free_port()
        cmd = serve.serve_command(a.vllm_bin, mdir, served, port, max_model_len=max_model_len,
                                  multimodal_arch=serve.is_multimodal_arch(mdir))
        engine.update(vllm_pin_expected=serve.VLLM_PIN, max_model_len=max_model_len)
        with serve.OwnedServer(cmd, out / "server", port) as srv:
            srv.wait_ready(a.load_timeout)
            config = read_json(Path(mdir) / "config.json", {})
            go(f"http://127.0.0.1:{port}", provenance.weight_format(config))
    body = runlib.build_report(loaded, out, repo, revision, engine, reports, runlib.items_manifest_sha256(), execution)
    print((out / "summary.md").read_text())
    print(f"written: {out / 'yardstick.json'}", file=sys.stderr)
    own = body.get("private_style", {})
    return 0 if body["complete"] and own.get("answered") == own.get("selected") else 3


def cmd_score(a):
    out = Path(a.out)
    with output_lock(out):
        meta = read_json(out / "run.json")
        manifest_sha = runlib.items_manifest_sha256()
        if not meta or meta.get("items_manifest_sha256") != manifest_sha:
            raise SystemExit(f"{out} has no run for this item manifest")
        sample = itemlib.hf_benchmark_sample(meta["hf_per_benchmark"]) if "hf_per_benchmark" in meta else None
        if sample is not None and sha256_text(canonical_json(sample)) != meta["hf_roster_selection_sha256"]:
            raise SystemExit("PV-HF roster no longer matches the original run")
        if "PV-OWN" in meta["families"]:
            from .own import DEVSET_SHA
            if meta.get("own_devset_sha256") != DEVSET_SHA:
                raise SystemExit("PV-OWN dev set differs from the original run")
        loaded, reports = runlib.load_all(meta["families"], a.di_suite, a.hle, meta["limit"], hf_sample=sample)
        runlib.build_report(loaded, out, meta["model"], meta.get("revision"), {"mode": "rescore"}, reports, manifest_sha, meta.get("provenance"))
        print((out / "summary.md").read_text())
    return 0


def cmd_direction(a):
    from .direction import write_direction
    from .paired import finite_margin
    out = Path(a.out)
    if not out.is_dir():
        raise SystemExit(f"run directory does not exist: {out}")
    parent = Path(a.parent) if a.parent else None
    if (parent is None) != (a.margin is None):
        raise SystemExit("direction requires --parent and --margin together")
    if parent is not None and (not parent.is_dir() or parent.samefile(out)):
        raise SystemExit("--parent must be a different local run directory")
    try:
        margin = finite_margin(a.margin) if parent is not None else None
        with output_lock(out), (output_lock(parent) if parent is not None else nullcontext()):
            report = write_direction(out, a.refs, a.params_b, a.architecture, parent=parent, margin=margin,
                                     hfdi_forecast=a.hfdi_forecast)
            print(json.dumps(report, indent=2, allow_nan=False) if a.json else (out / "direction.md").read_text(), end="\n" if a.json else "")
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise SystemExit(f"direction: {exc}") from None
    return 0


def cmd_verify(a):
    sample = itemlib.hf_benchmark_sample(a.hf_per_benchmark) if a.hf_per_benchmark else None
    loaded, reports = runlib.load_all([f for f in a.families.split(",") if f], a.di_suite, a.hle, a.limit, hf_sample=sample)
    print(json.dumps({f: {k: (len(v) if isinstance(v, list) else v) for k, v in r.items()} for f, r in reports.items()}, indent=2))
    optional_unsupplied = {"PV-HF": not a.di_suite, "PV-HLE": not a.hle}
    bad = any(r["hash_mismatch"] or (r["missing"] and not optional_unsupplied.get(fam))
              for fam, r in reports.items())
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python3 -m reax_yardstick")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="measure one model")
    r.add_argument("--model", required=True, help="org/repo@revision (revision = commit sha, as in a REAX commitment)")
    r.add_argument("--engine-url", help="base URL serving this model (vLLM or REAX with --native-setup)")
    r.add_argument("--native-setup", help="setup of an external REAX /v1/systemone server")
    r.add_argument("--readout-dtype", help="declared readout dtype of the external native server")
    r.add_argument("--vllm", action="store_true", help="download, normalise and serve the model with vLLM like the preview")
    r.add_argument("--vllm-bin", default="vllm")
    r.add_argument("--max-model-len", type=positive_int, help="context length (managed vLLM defaults to 16384)")
    r.add_argument("--engine-version", help="override version discovery for the server")
    r.add_argument("--dtype", help="dtype of an external vLLM server (managed vLLM uses bfloat16)")
    r.add_argument("--weight-quantization", help="reported weight format of an external server, e.g. NVFP4 or INT4")
    r.add_argument("--symmetry", type=nonnegative_int, default=0,
                   help="re-ask up to N items per family with a deterministic option permutation (default off)")
    r.add_argument("--load-timeout", type=float, default=1800)
    r.add_argument("--served-model-name", default=None, help="model name the server expects (default: the repo id)")
    r.add_argument("--api-key", default="", help="bearer token for --engine-url, if your server needs one")
    r.add_argument("--concurrency", type=positive_int, help="parallel requests (default 1 for native, 48 for vLLM)")
    r.add_argument("--timeout", type=float, default=120)
    r.add_argument("--retry-errors", action="store_true", help="ask failed items again on resume")
    r.add_argument("--out", default=None)
    add_item_args(r)
    r.set_defaults(fn=cmd_run)
    s = sub.add_parser("score", help="rescore an existing run directory")
    s.add_argument("--out", required=True)
    s.add_argument("--di-suite", nargs="*", default=[])
    s.add_argument("--hle", default=None)
    s.set_defaults(fn=cmd_score)
    d = sub.add_parser("direction", help="compare a finished run with published decision-index references")
    d.add_argument("--out", required=True, help="directory of a completed yardstick run")
    d.add_argument("--refs", help="reference configuration JSON")
    d.add_argument("--params-b", type=float, help="total model parameters in billions for JevBench eligibility")
    d.add_argument("--architecture", choices=["dense", "moe"], help="model architecture for JevBench eligibility")
    d.add_argument("--parent", help="directory of a completed local Yardstick run for the declared parent")
    d.add_argument("--margin", type=float, help="required lift over the parent in composite points; use with --parent")
    d.add_argument("--hfdi-forecast", type=Path, help="versioned HF DI Full forecast for this exact model revision")
    d.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    d.set_defaults(fn=cmd_direction)
    v = sub.add_parser("verify-items", help="load every item and check its hash (no model needed)")
    add_item_args(v)
    v.set_defaults(fn=cmd_verify)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
