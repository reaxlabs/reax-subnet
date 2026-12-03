"""Public reference snapshots and explicit, offline reference overrides."""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen


REFS_DIR = Path(__file__).resolve().parent.parent / "refs"
HF_REVISION = "43c7f9b760d06fce7194575017c97ad8373b5e98"
HF_URL = f"https://huggingface.co/spaces/multimodalart/jev-decision-index/resolve/{HF_REVISION}/data/index.json"
HF_SHA256 = "f13d6558d413513be70926104220784c1b7e753f105062b806cee5b8cecf0699"
REAX_URL = (
    "https://huggingface.co/datasets/decisionmodels/REAX-1.4-decision-index/resolve/"
    "2dcfac7b6778593807be40bcfb35b9778dc38d84/runs/reax14-public-0.3-20261126/index.json"
)
REAX_SHA256 = "6ebf72792b185f390898e852836448368f08bbf868b46d0f690c52b793c0b209"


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


def benchmark_scores(benchmarks):
    return {str(id_): {
        "public": None if row.get("skill") is None else 100 * row["skill"],
        # Schema version 1 uses `private` for the Full index combined component.
        "private": None if row.get("combined") is None else 100 * row["combined"],
        **({"private_test": 100 * row["private_eq"]} if row.get("private_eq") is not None else {}),
    } for id_, row in benchmarks.items()}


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
        index = pinned_json(HF_URL, HF_SHA256, local_path=local)
        board = {"source": HF_URL, "sha256": HF_SHA256, "entries": []}
        for row in [*index["models"], index["jev"]]:
            full = (row.get("v03") or {}).get("v")
            if full is not None:
                board["entries"].append({"id": row["engine"], "name": row["name"], "full": full})
        top = max(board["entries"], key=lambda row: row["full"])
        for row in [*index["models"], index["jev"]]:
            if row["engine"] == top["id"]:
                board["top_benchmarks"] = benchmark_scores(row["benchmarks"])
            elif row["engine"] in hf_engines:
                references.append({"id": row["engine"], "name": row["name"], "source": HF_URL,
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
    has_reax = any(r.get("id") == "reax-1.4" for r in references)
    if not has_reax and (path is None or "reax_index" in options or not ({"leaderboard", "hf_index"} & options.keys())):
        local = path.parent / options["reax_index"] if "reax_index" in options else None
        try:
            reax = pinned_json(REAX_URL, REAX_SHA256, local_path=local)
        except OSError:
            if local is not None:
                raise
            notes.append("REAX 1.4 reference unavailable. Supply a local reference using --refs.")
        else:
            references.append({
                "id": "reax-1.4", "name": "REAX 1.4", "source": REAX_URL, "sha256": REAX_SHA256,
                "benchmarks": benchmark_scores(reax["benchmarks"]),
            })
    elif not has_reax:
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
