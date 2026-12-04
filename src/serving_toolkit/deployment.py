"""Validate bounded deployment profiles and supervise one local vLLM process group."""
from __future__ import annotations

import importlib.metadata as metadata
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import yaml

from .envprobe import capture, probe, sample_gpus

TARGET = "4c0aa43564ef793d872550840cb6ae8990151594"
BOOL = {"enable_expert_parallel", "enable_prefix_caching", "enable_chunked_prefill",
        "async_scheduling", "enforce_eager", "language_model_only", "swa_bounded_replay",
        "enable_prompt_tokens_details"}
INT = {"tensor_parallel_size", "prefill_context_parallel_size", "max_model_len",
       "max_num_batched_tokens", "max_num_seqs", "block_size"}
OPTIONS = BOOL | INT | {"served_model_name", "all2all_backend", "attention_backend", "kv_cache_dtype",
    "moe_backend", "linear_backend", "engram_config", "quantization_config", "gpu_memory_utilization",
    "tokenizer_mode", "dtype"}
REQUIRED = {"model_path", "model_revision", "served_model_name", "tensor_parallel_size",
    "prefill_context_parallel_size", "max_model_len", "max_num_batched_tokens", "max_num_seqs",
    "enable_chunked_prefill", "enable_prefix_caching", "gpu_memory_utilization", "hardware"}


def validate(cfg):
    unknown = set(cfg) - OPTIONS - {"model_path", "model_revision", "hardware"}
    missing = REQUIRED - set(cfg)
    if unknown or missing:
        raise ValueError(f"unknown keys {sorted(unknown)}, missing {sorted(missing)}")
    for key in BOOL & cfg.keys():
        if type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    for key in INT & cfg.keys():
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not (0 < cfg["gpu_memory_utilization"] <= 1):
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    if cfg["hardware"] not in {"cuda", "h20"}:
        raise ValueError("unknown hardware")
    if cfg["max_num_batched_tokens"] < cfg["max_num_seqs"]:
        raise ValueError("token budget below max_num_seqs")
    if not cfg["enable_chunked_prefill"] and cfg["max_num_batched_tokens"] < cfg["max_model_len"]:
        raise ValueError("unchunked prefill needs budget for the full context")
    if cfg["prefill_context_parallel_size"] > 1:
        if (cfg["hardware"] != "h20" or cfg["enable_prefix_caching"] or not cfg.get("enforce_eager")
            or cfg.get("swa_bounded_replay") or cfg.get("async_scheduling", True)
            or cfg.get("attention_backend") != "FLASHMLA_SPARSE_DSV41"):
            raise ValueError("PCP comparison requires isolated eager synchronous FlashMLA with prefix cache off")
    if cfg.get("swa_bounded_replay") and not cfg["enable_prefix_caching"]:
        raise ValueError("SWA bounded replay requires prefix caching in this study")


def profiles(path):
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    resolved = {}
    for name, override in doc["profiles"].items():
        cfg = {**doc["defaults"], **override}
        validate(cfg)
        resolved[name] = cfg
    return resolved


def command(cfg, executable="vllm"):
    validate(cfg)
    argv = [executable, "serve", str(cfg["model_path"]), "--revision", str(cfg["model_revision"])]
    for key, value in cfg.items():
        if key not in OPTIONS:
            continue
        flag = key.replace("_", "-")
        if key in BOOL:
            argv.append("--" + ("" if value else "no-") + flag)
        else:
            argv.extend(["--" + flag, json.dumps(value, separators=(",", ":"))
                         if isinstance(value, dict) else str(value)])
    return argv


def _gpu_selection(cfg, gpu_ids, env):
    if isinstance(gpu_ids, str):
        gpu_ids = list(map(int, gpu_ids.split(","))) if gpu_ids else []
    ids = list(gpu_ids or [])
    required = cfg["tensor_parallel_size"] * cfg["prefill_context_parallel_size"]
    if len(set(ids)) != required or len(ids) != required:
        raise ValueError(f"specify exactly {required} distinct allocated physical GPU indices")
    inventory = {gpu["index"]: gpu for gpu in env["gpus"]}
    if any(i not in inventory for i in ids):
        raise ValueError("allocated GPU index missing from nvidia-smi inventory")
    selected = [inventory[i] for i in ids]
    processes = env["commands"]["compute_processes"]
    if processes["returncode"] != 0:
        raise ValueError("cannot verify GPU process inventory")
    for g in selected:
        if cfg["hardware"] == "h20" and ("H20" not in g["name"] or g["compute_capability"] != "9.0"):
            raise ValueError("H20 study needs SM90 H20 devices")
        if (g["uuid"] in processes["stdout"] or g["used_mib"] is None or g["used_mib"] > 512 or
                g["utilization_pct"] != 0):
            raise ValueError(f"GPU {g['index']} occupied or occupancy unknown")
        if g["free_mib"] is None or g["total_mib"] is None:
            raise ValueError("GPU memory budget unknown")
        if g["free_mib"] < g["total_mib"] * cfg["gpu_memory_utilization"]:
            raise ValueError("free GPU memory below vLLM reservation")
    return selected


def feasibility(cfg, env, gpu_ids):
    """Bounds for an isolated allocation. Engine profiling resolves engine-specific costs."""
    validate(cfg)
    try:
        devices = _gpu_selection(cfg, gpu_ids, env)
    except ValueError as exc:
        return {"status": "BLOCKED", "reason": str(exc)}
    model = next((m for m in env["models"] if Path(m["path"]).resolve() == Path(cfg["model_path"]).resolve()), {})
    if not model.get("weight_file_bytes") or model.get("missing_shards") or model.get("error"):
        return {"status": "BLOCKED", "reason": "local checkpoint absent or incomplete"}
    if cfg["hardware"] == "h20" and model.get("model_type") != "deepseek_v41":
        return {"status": "BLOCKED", "reason": "expected DeepSeek V4.1 model_type"}
    budget = min(g["total_mib"] for g in devices) * 2**20 * cfg["gpu_memory_utilization"]
    # For MoE+EP the dense tensors and routed experts can have different replication.
    # The checkpoint also includes offloaded Engram weights; avoid treating file size as HBM.
    tp = cfg["tensor_parallel_size"]
    model_kv = model.get("config_kv", {})
    heads = model_kv.get("num_attention_heads")
    layers = model_kv.get("num_hidden_layers")
    kvheads = model_kv.get("num_key_value_heads") or heads
    dim = model_kv.get("head_dim") or (model_kv.get("hidden_size", 0) // heads if heads else None)
    kv_per_seq = None
    if heads and kvheads and dim and layers and not model_kv.get("kv_lora_rank") and cfg["hardware"] != "h20":
        elem = 1 if str(cfg.get("kv_cache_dtype")).startswith("fp8") else 2
        kv_per_seq = 2 * layers * math.ceil(kvheads/tp) * dim * cfg["max_model_len"] * elem
    weight_scenario = math.ceil(model["weight_file_bytes"] / tp)
    groups = model.get("weight_groups_bytes")
    offload = 0
    if groups:
        if cfg.get("engram_config", {}).get("cpu_offload"):
            offload = groups["engram_embedding"]
        ranked = tp * cfg["prefill_context_parallel_size"] if cfg.get("enable_expert_parallel") else tp
        weight_scenario = math.ceil(groups["routed_experts"] / ranked +
            (groups["remaining"] + groups["engram_embedding"] - offload) / tp)
        if offload and env.get("host_available_bytes") is not None and offload > env["host_available_bytes"]:
            return {"status": "BLOCKED", "reason": "host available memory below one copy of Engram embedding tables"}
    return {"status": "NEEDS_ENGINE_PROFILE", "gpu_uuids": [g["uuid"] for g in devices],
            "per_rank_budget_bytes": int(budget), "checkpoint_bytes": model["weight_file_bytes"],
            "partitioned_weight_scenario_bytes_per_rank": weight_scenario,
            "engram_host_weight_bytes_before_replication": offload,
            "dense_full_attention_kv_bytes_per_rank_per_full_sequence": kv_per_seq,
            "estimated_workspace_headroom_after_one_full_sequence_bytes":
                int(budget)-weight_scenario-kv_per_seq if kv_per_seq is not None else None,
            "notes": "Compressed/SWA KV, Engram CPU tables, EP/TP replication, allocator and scratch require engine profiling."}


def select_backend_evidence(log_text):
    # vllm/model_inspection.py: post-load table includes per-layer backend and precision.
    rows = {kind: [] for kind in ("attention", "linear", "moe")}
    ansi = re.compile(r"\x1b\[[\d;]*m")
    for line in log_text.splitlines():
        match = re.search(r"\b(attention|linear|moe)\s*\|\s*(\d+)\s*\|\s*([^|]+)\|\s*(.+)$",
                          ansi.sub("", line))
        if match:
            kind, count, backend, modules = match.groups()
            item = {"backend": backend.strip(), "layers": int(count), "modules": modules.strip()}
            if item not in rows[kind]:
                rows[kind].append(item)
    return {kind: {"status": "OBSERVED" if entries else "UNKNOWN", "rows": entries}
            for kind, entries in rows.items()}


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf8")


def _check_build():
    dist = metadata.distribution("vllm")
    version = dist.version
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    installed = direct.get("vcs_info", {}).get("commit_id")
    # Editable / source checkout and PEP 440 setuptools-scm wheel builds.
    import importlib.util
    spec = importlib.util.find_spec("vllm")
    root = Path(spec.origin).resolve().parent.parent
    if (root / ".git").exists():
        git = capture(["git", "-C", str(root), "rev-parse", "HEAD"])
        if git["returncode"] == 0:
            installed = git["stdout"]
            dirty = capture(["git", "-C", str(root), "status", "--porcelain", "--", "vllm", "csrc"])
            if dirty["returncode"] != 0 or dirty["stdout"]:
                raise ValueError("modified vLLM runtime checkout")
    suffix = re.search(r"\bg([0-9a-f]{7,40})(?:\b|\.)", version)
    if installed != TARGET and (installed or not suffix or not TARGET.startswith(suffix[1])):
        raise ValueError(f"vLLM build cannot be attributed to {TARGET} (version={version}, commit={installed})")
    return {"version": version, "commit": installed, "verified_target": TARGET}


def _gpu_sampler(path, stop, uuids):
    with path.open("w", encoding="utf8") as handle:
        while not stop.is_set():
            gpus, raw = sample_gpus()
            record = {"time_utc": datetime.now(timezone.utc).isoformat(),
                      "gpus": [g for g in gpus if g["uuid"] in uuids],
                      "error": raw["stderr"] or None}
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            stop.wait(1)


def _stop_group(child):
    # The leader may already have exited while workers are still alive.
    try:
        os.killpg(child.pid, signal.SIGTERM)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            child.poll()
            os.killpg(child.pid, 0)
            time.sleep(0.2)
        os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait()


@contextmanager
def managed_server(cfg, out_dir, gpu_ids):
    """Launch on explicitly allocated idle Linux GPUs. Never attach to an existing server."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    validate(cfg)
    inventory = probe(cfg["model_path"])
    _write(out / "environment.json", inventory)
    decision = feasibility(cfg, inventory, gpu_ids)
    _write(out / "feasibility.json", decision)
    if decision["status"] == "BLOCKED":
        raise ValueError(decision["reason"])
    if sys.platform != "linux":
        raise RuntimeError("GPU deployment requires Linux")
    source = Path(cfg["model_path"]).resolve()
    revision = cfg["model_revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("provide the full checkpoint snapshot SHA")
    observed = source.name if source.parent.name == "snapshots" else None
    if observed is None and (source / ".git").exists():
        observed = capture(["git", "-C", str(source), "rev-parse", "HEAD"])["stdout"]
    if observed != revision:
        raise ValueError("local snapshot path or model checkout HEAD must match model_revision")
    _write(out / "build.json", _check_build())
    uuids = decision["gpu_uuids"]
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        # Numeric CUDA ordinals can differ from NVML indices. Resolve the inherited mask
        # with CUDA itself, without overriding a scheduler allocation.
        mask_probe = capture([sys.executable, "-c",
            "import torch; print(chr(10).join(str(torch.cuda.get_device_properties(i).uuid) "
            "for i in range(torch.cuda.device_count())))"], timeout=30)
        visible = {s.strip().lower().removeprefix("gpu-") for s in mask_probe["stdout"].splitlines()}
        if mask_probe["returncode"] != 0 or any(u.lower().removeprefix("gpu-") not in visible for u in uuids):
            raise ValueError("cannot verify selected GPUs in inherited CUDA_VISIBLE_DEVICES allocation")
    child_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(uuids), "HF_HUB_OFFLINE": "1",
                 "TRANSFORMERS_OFFLINE": "1", "NCCL_DEBUG": "INFO", "NCCL_DEBUG_SUBSYS": "INIT,GRAPH",
                 "NCCL_DEBUG_FILE": str(out.resolve() / "nccl-%h-%p.log")}
    if child_env.get("VLLM_HUMMING_INPUT_QUANT_CONFIG"):
        raise ValueError("unset inherited Humming activation override before controlled comparison")
    cli = [sys.executable, "-m", "vllm.entrypoints.cli.main"]
    cli_help = capture(cli + ["serve", "--help=all"], timeout=120, env=child_env)
    (out / "serve-help.txt").write_text(cli_help["stdout"] + "\n" + cli_help["stderr"], encoding="utf8")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = command({**cfg, "model_path": str(source)})[1:] + ["--host", "127.0.0.1", "--port", str(port)]
    flags = set(re.findall(r"--[\w-]+", cli_help["stdout"]))
    absent = [a for a in args if a.startswith("--") and a not in flags]
    if cli_help["returncode"] != 0 or absent:
        raise ValueError(f"invalid target vLLM CLI (unsupported flags {absent}); see serve-help.txt")
    # Imports and CLI introspection take time. Refresh occupancy before acquiring memory.
    inventory["gpus"], _ = sample_gpus()
    inventory["commands"]["compute_processes"] = capture(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"])
    if [g["uuid"] for g in _gpu_selection(cfg, gpu_ids, inventory)] != uuids:
        raise ValueError("allocated devices changed during preflight")
    _write(out / "launch.json", {"argv": cli + args, "profile": cfg, "gpu_uuids": uuids})
    url = f"http://127.0.0.1:{port}"
    stop = threading.Event()
    sampler = threading.Thread(target=_gpu_sampler, args=(out / "gpu-samples.jsonl", stop, uuids), daemon=True)
    log_path = out / "server.log"
    with log_path.open("w", encoding="utf8") as log:
        def exit_on_term(signum, frame):
            raise SystemExit(128 + signum)

        main_thread = threading.current_thread() is threading.main_thread()
        child = subprocess.Popen(cli + args, env=child_env, stdout=log, stderr=subprocess.STDOUT,
                                 start_new_session=True)
        previous = signal.signal(signal.SIGTERM, exit_on_term) if main_thread else None
        try:
            sampler.start()
            deadline = time.monotonic() + 1800
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    raise RuntimeError(f"vLLM exited with {child.returncode}; see {log_path}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as health:
                        if health.status != 200:
                            continue
                    with urllib.request.urlopen(url + "/v1/models", timeout=4) as response:
                        if cfg["served_model_name"] in {m["id"] for m in json.load(response)["data"]}:
                            break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError("vLLM startup exceeded 1800 s")
            yield url
        finally:
            try:
                _stop_group(child)
            finally:
                if main_thread:
                    signal.signal(signal.SIGTERM, previous)
                stop.set()
                if sampler.ident is not None:
                    sampler.join(timeout=15)
            log.flush()
            contents = log_path.read_text(encoding="utf8", errors="replace")
            observed = select_backend_evidence(contents)
            _write(out / "backends.json", observed)
            inventory["runtime_kv_cache"] = {
                "configured_dtype": cfg.get("kv_cache_dtype", "auto"),
                "observed_attention": observed["attention"],
                "profile_lines": [line for line in contents.splitlines() if
                    "Available KV cache memory:" in line or "KV cache size:" in line]}
            _write(out / "environment.json", inventory)
