"""Public reference snapshots and explicit, offline reference overrides."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen


REFS_DIR = Path(__file__).resolve().parent.parent / "refs"
HF_REVISION = "979dc721e2d52a5f7005739304116c199c5c7b73"
HF_URL = f"https://huggingface.co/spaces/multimodalart/jev-decision-index/resolve/{HF_REVISION}/data/index.json"
HF_SHA256 = "2d369db9356a3de9fdb693bf15fbd2761c35bca8517e583dba8b7908e4e2ff9f"
PREVIOUS_HF_REVISION = "43c7f9b760d06fce7194575017c97ad8373b5e98"
PREVIOUS_HF_URL = f"https://huggingface.co/spaces/multimodalart/jev-decision-index/resolve/{PREVIOUS_HF_REVISION}/data/index.json"
PREVIOUS_HF_SHA256 = "f13d6558d413513be70926104220784c1b7e753f105062b806cee5b8cecf0699"
HF_SNAPSHOTS = {
    HF_SHA256: {"revision": HF_REVISION, "date": "2026-12-04", "url": HF_URL, "sha256": HF_SHA256},
    PREVIOUS_HF_SHA256: {"revision": PREVIOUS_HF_REVISION, "date": "2026-11-21", "url": PREVIOUS_HF_URL,
                         "sha256": PREVIOUS_HF_SHA256},
}
REAX_URL = (
    "https://huggingface.co/datasets/decisionmodels/REAX-1.4-decision-index/resolve/"
    "2dcfac7b6778593807be40bcfb35b9778dc38d84/runs/reax14-public-0.3-20261126/index.json"
)
REAX_SHA256 = "6ebf72792b185f390898e852836448368f08bbf868b46d0f690c52b793c0b209"
HISTORICAL_REAX_ID = "reax-1.4-public-0.3"


def pinned_json(url, sha256, cache_dir=None, local_path=None):
    """Verify exact bytes on every read. A failed integrity check is never a cache miss."""
    if local_path is not None:
        data = Path(local_path).read_bytes()
        download = False
    else:
        root = Path(cache_dir or os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        cache_path = root / "reax-yardstick" / f"{sha256}.json"
        download = not cache_path.exists()
        if download:
            with urlopen(url, timeout=15) as response:
                data = response.read(16 * 1024 * 1024 + 1)
        else:
            data = cache_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"SHA-256 mismatch for {url}; expected {sha256}")
    result = json.loads(data)
    if download:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache_path.parent, delete=False) as f:
            temp_path = Path(f.name)
            try:
                f.write(data)
                f.close()
                temp_path.replace(cache_path)
            finally:
                temp_path.unlink(missing_ok=True)
    return result


def pinned_hf_index(local_path=None):
    """Read the current pinned HF index, or a local copy of an earlier pinned snapshot with exact bytes.

    Unknown local bytes are checked against the current pin and therefore fail the SHA-256 check."""
    snapshot = HF_SNAPSHOTS[HF_SHA256]
    if local_path is not None and Path(local_path).is_file():
        digest = hashlib.sha256(Path(local_path).read_bytes()).hexdigest()
        snapshot = HF_SNAPSHOTS.get(digest, snapshot)
    return pinned_json(snapshot["url"], snapshot["sha256"], local_path=local_path), snapshot


def benchmark_scores(benchmarks):
    return {str(id_): {
        "public": None if row.get("skill") is None else 100 * row["skill"],
        # Schema version 1 uses `private` for the Full index combined component.
        "private": None if row.get("combined") is None else 100 * row["combined"],
        **({"private_test": 100 * row["private_eq"]} if row.get("private_eq") is not None else {}),
    } for id_, row in benchmarks.items()}


def unused_reference_id(base, used):
    candidate, suffix = base, 2
    while candidate in used:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def load_references(path=None):
    """A supplied board is fully offline. A file can also point to the exact pinned index bytes."""
    path = Path(path) if path else None
    options = json.loads(path.read_text(encoding="utf-8")) if path else {}
    if path and options.get("schema_version") != 1:
        raise ValueError("--refs needs schema_version 1")
    if "leaderboard" in options and "hf_index" in options:
        raise ValueError("--refs can specify leaderboard or hf_index")
    references = list(options.get("references", []))
    board = options.get("leaderboard")
    hf_engines = set(options.get("hf_engines", []))
    if board is not None and hf_engines:
        raise ValueError("hf_engines requires the pinned HF index")
    if board is None:
        local = path.parent / options["hf_index"] if "hf_index" in options else None
        index, snapshot = pinned_hf_index(local)
        index_url = snapshot["url"]
        board = {"source": index_url, "sha256": snapshot["sha256"], "revision": snapshot["revision"],
                 "snapshot_date": snapshot["date"], "entries": []}
        for row in [*index["models"], index["jev"]]:
            full = (row.get("v03") or {}).get("v")
            if full is not None:
                board["entries"].append({"id": row["engine"], "name": row["name"], "full": full})
        top = max(board["entries"], key=lambda row: row["full"])
        for row in [*index["models"], index["jev"]]:
            if row["engine"] == top["id"]:
                board["top_benchmarks"] = benchmark_scores(row["benchmarks"])
            elif row["engine"] in hf_engines:
                references.append({"id": row["engine"], "name": row["name"], "source": index_url,
                                   "benchmarks": benchmark_scores(row["benchmarks"])})
            hf_engines.discard(row["engine"])
        if hf_engines:
            raise ValueError("unknown engine(s) in pinned HF index: " + ", ".join(sorted(hf_engines)))
    if not board.get("entries") or not board.get("source"):
        raise ValueError("the HF leaderboard needs a source and scored entries")
    top = max(board["entries"], key=lambda row: row["full"])
    leader = {**top, "source": board["source"], "benchmarks": board.get("top_benchmarks", {}),
              "role": "hf_di_leader"}
    notes = []
    supplied_ids = [ref.get("id") for ref in references]
    if len(set(supplied_ids)) != len(supplied_ids):
        raise ValueError("reference IDs must be unique")
    taken = {leader["id"], HISTORICAL_REAX_ID, *supplied_ids, *(row["id"] for row in board["entries"])}
    for n, ref in enumerate(references):
        if ref.get("id") == leader["id"]:
            # The leader takes the supplied ID; keep the custom row and its source under an unused ID and label.
            custom_id = unused_reference_id(f"{ref['id']}-custom", taken)
            taken.add(custom_id)
            references[n] = {**ref, "id": custom_id, "supplied_id": ref["id"],
                             "name": f"{ref.get('name') or ref['id']} (custom reference)"}
            notes.append(f"Custom reference '{ref['id']}' is shown as '{custom_id}' because "
                         f"{leader.get('name') or leader['id']} leads the HF board; its source is unchanged.")
    leader_is_reax = leader["id"] == "reax-1.4"
    has_reax = any(r.get("id") == "reax-1.4" for r in references)
    explicit_reax_index = "reax_index" in options
    needs_reax = not has_reax and (not leader_is_reax or explicit_reax_index)
    use_reax_index = path is None or explicit_reax_index or not ({"leaderboard", "hf_index"} & options.keys())
    if needs_reax and use_reax_index:
        local = path.parent / options["reax_index"] if "reax_index" in options else None
        try:
            reax = pinned_json(REAX_URL, REAX_SHA256, local_path=local)
        except OSError:
            if local is not None:
                raise
            notes.append("REAX 1.4 reference unavailable. Supply a local reference using --refs.")
        else:
            comparator_id = HISTORICAL_REAX_ID if leader_is_reax else "reax-1.4"
            used = {ref.get("id") for ref in [leader, *references]}
            references.append({
                "id": unused_reference_id(comparator_id, used),
                "name": "REAX 1.4 Public (0.3)" if leader_is_reax else "REAX 1.4",
                "source": REAX_URL, "sha256": REAX_SHA256,
                "benchmarks": benchmark_scores(reax["benchmarks"]),
            })
    elif needs_reax:
        notes.append("REAX 1.4 scores unavailable in the supplied offline references.")
    if any(not ref.get("source") or not ref.get("id") for ref in references):
        raise ValueError("each reference needs an id and a source")
    if len({ref["id"] for ref in [leader, *references]}) != len(references) + 1:
        raise ValueError("reference IDs must be unique")
    def check_score(x, private=False):
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0 or (not private and x > 100):
            raise ValueError("invalid HF reference score")
    for entry in board["entries"]:
        check_score(entry["full"])
    for ref in [leader, *references]:
        for values in ref["benchmarks"].values():
            for scale in ("public", "private", "private_test"):
                if values.get(scale) is not None:
                    check_score(values[scale], private=(scale == "private"))
    return board, [leader, *references], notes
