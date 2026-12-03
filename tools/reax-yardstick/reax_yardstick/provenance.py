"""Provenance from the scoring run and its actual selected input content."""
import csv
import json
from pathlib import Path
import platform
import subprocess
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from .common import canonical_json, content_sha256, sha256_text

UNKNOWN = "unknown"


def _command(argv, cwd=None):
    try:
        return subprocess.check_output(argv, cwd=cwd, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def kit_commit():
    kit = Path(__file__).resolve().parent.parent
    if not _command(["git", "ls-files", "--", "reax_yardstick/__init__.py"], cwd=kit):
        return UNKNOWN
    return _command(["git", "rev-parse", "HEAD"], cwd=kit) or UNKNOWN


def _engine_get(base, path, api_key):
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        with urlopen(Request(base + path, headers=headers), timeout=3) as response:
            value = json.load(response)
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _gpus(local):
    gpu_info = []
    if local:
        output = _command(["nvidia-smi", "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"])
        for row in csv.reader(output.splitlines(), skipinitialspace=True):
            if len(row) == 3:
                gpu_info.append(dict(zip(("name", "uuid", "driver"), row)))
    return gpu_info or [{"name": UNKNOWN, "uuid": UNKNOWN, "driver": UNKNOWN}]


def weight_format(config):
    quant = config.get("quantization_config") or {}
    if not isinstance(quant, dict):
        return None
    parts = [str(quant[k]) for k in ("quant_method", "quant_algo", "format", "quant_type") if quant.get(k)]
    bit_widths = [quant.get("bits")]
    # Compressed-tensors stores bit widths separately for weights and activations.
    for group in (quant.get("config_groups") or {}).values():
        weights = group.get("weights") if isinstance(group, dict) else None
        if isinstance(weights, dict):
            bit_widths.append(weights.get("num_bits"))
    parts.extend(f"{bits}-bit" for bits in sorted({b for b in bit_widths if type(b) is int}))
    return " ".join(parts) or None


def collect_engine(base_url, model, api_key, engine_version, dtype, max_model_len, managed):
    base = base_url.rstrip("/").removesuffix("/v1")
    local = urlsplit(base).hostname in ("localhost", "127.0.0.1", "::1")
    if not engine_version:
        version = _engine_get(base, "/version", api_key).get("version")
        engine_version = version if isinstance(version, str) else UNKNOWN
    quant = None
    if max_model_len is None:
        models = _engine_get(base, "/v1/models", api_key).get("data") or []
        served = next((row for row in models if isinstance(row, dict) and row.get("id") == model), {})
        max_model_len = served.get("max_model_len")
        dtype = dtype or served.get("dtype")
        quant = weight_format(served) or served.get("quantization")
    return {
        "kit_commit": kit_commit(),
        "engine": {"name": "vLLM", "version": engine_version, "served_model": model},
        "dtype": dtype or UNKNOWN,
        **({"weight_quantization": quant} if isinstance(quant, str) and quant else {}),
        "max_model_len": max_model_len if isinstance(max_model_len, int) else UNKNOWN,
        "gpus": _gpus(local),
        "gpu_scope": "local server host inventory" if local else "remote server",
        "python_version": platform.python_version(),
        "capture": "managed engine" if managed else "external engine",
    }


def collect_native(base_url, model, declared):
    local = urlsplit(base_url).hostname in ("localhost", "127.0.0.1", "::1")
    return {
        "kit_commit": kit_commit(),
        "engine": {"name": "REAX Engine", "version": declared["version"], "served_model": model},
        "dtype": declared["dtype"],
        "max_model_len": declared["max_model_len"],
        "gpus": _gpus(local),
        "gpu_scope": "local server host inventory" if local else "remote server",
        "python_version": platform.python_version(),
        "capture": "external native engine; runtime details declared by the operator",
        "native_runtime": declared,
        "setup_fidelity": "unknown",
    }


def item_set_hashes(loaded):
    hashes = {}
    for family, pairs in loaded.items():
        items = []
        for request, gold in pairs:
            digest = content_sha256(request["state"], request["questions"], gold["answers"])
            items.append([gold["id"], digest])
        hashes[family] = sha256_text(canonical_json(sorted(items)))
    return hashes


def unknown_run(manifest):
    return {
        "kit_commit": UNKNOWN, "engine": {"name": UNKNOWN, "version": UNKNOWN, "served_model": UNKNOWN},
        "dtype": UNKNOWN, "max_model_len": UNKNOWN, "gpus": _gpus(False), "gpu_scope": UNKNOWN,
        "python_version": UNKNOWN, "item_set_hashes": {"manifest_sha256": manifest or UNKNOWN, "families": {}},
        "capture": "legacy run; acquisition provenance unavailable",
    }


def merge_capture(previous, current):
    if previous is None:
        return current
    captures = previous.get("captures") or [{k:v for k,v in previous.items() if k != "item_set_hashes"}]
    if current not in captures:
        captures = [*captures, current]
    if len(captures) == 1:
        return dict(captures[0])
    # Preserve all observed configurations if a resumed run used different hardware or software.
    merged = dict(captures[0])
    for key in ("kit_commit", "dtype", "max_model_len", "gpu_scope", "python_version"):
        if any(c[key] != merged[key] for c in captures):
            merged[key] = "mixed"
    formats = {c.get("weight_quantization", UNKNOWN) for c in captures}
    if len(formats) > 1:
        merged["weight_quantization"] = "mixed"
    merged["engine"] = {k:v if all(c["engine"][k] == v for c in captures) else "mixed"
                        for k,v in merged["engine"].items()}
    merged["gpus"] = [gpu for i,c in enumerate(captures) for gpu in c["gpus"]
                      if not any(gpu in prev["gpus"] for prev in captures[:i])]
    return {**merged, "capture": "multiple acquisition configurations", "captures": captures}
