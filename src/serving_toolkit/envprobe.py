"""Offline inventory. Missing probes remain observable, including their exit status."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata as md
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def _weight_layout(files):
    buckets = {"engram_embedding": 0, "routed_experts": 0, "remaining": 0}
    for file in files:
        file_size = file.stat().st_size
        with file.open("rb") as handle:
            length = int.from_bytes(handle.read(8), "little")
            if not 2 <= length <= 100_000_000:
                raise ValueError(f"invalid safetensors header size in {file.name}")
            header = json.loads(handle.read(length))
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            start, end = tensor["data_offsets"]
            if end + 8 + length > file_size or not (0 <= start <= end):
                raise ValueError(f"invalid or truncated weight range in {file.name}")
            bucket = ("engram_embedding" if ".engram.embed." in name else
                      "routed_experts" if ".experts." in name else "remaining")
            buckets[bucket] += end - start
    return buckets


def capture(argv, timeout=12, env=None):
    try:
        result = subprocess.run(argv, capture_output=True, timeout=timeout, env=env,
                                text=True, encoding="utf8", errors="replace")
        return {"argv": argv, "returncode": result.returncode, "stdout": result.stdout.strip(),
                "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"argv": argv, "returncode": None, "stdout": "", "stderr": str(exc)}


def local_model(path):
    path = Path(path).expanduser()
    info = {"path": str(path), "revision": path.name if re.fullmatch("[a-f0-9]{40}", path.name) else None}
    try:
        raw = (path / "config.json").read_bytes()
        cfg = json.loads(raw)
        text = cfg.get("text_config") or cfg
        files = list(path.glob("*.safetensors")) or list(path.glob("pytorch_model*.bin"))
        index_path = next(iter(path.glob("*.safetensors.index.json")), None)
        if index_path is None:
            index_path = next(iter(path.glob("pytorch_model*.index.json")), None)
        if index_path:
            index = json.loads(index_path.read_bytes())
            expected = set(index["weight_map"].values())
            info["missing_shards"] = sorted(expected - {p.name for p in files if p.is_file()})
        info.update(
            architectures=cfg.get("architectures"), model_type=text.get("model_type"),
            weight_config_dtype=text.get("dtype", text.get("torch_dtype")),
            quantization_config=text.get("quantization_config", cfg.get("quantization_config")),
            config_sha256=hashlib.sha256(raw).hexdigest(), weight_file_count=len(files),
            weight_file_bytes=sum(f.stat().st_size for f in files), config_kv={
                k: text.get(k) for k in ("num_hidden_layers", "num_attention_heads",
                    "num_key_value_heads", "head_dim", "hidden_size", "kv_lora_rank",
                    "sliding_window", "max_position_embeddings")})
        if files and all(f.suffix == ".safetensors" for f in files):
            info["weight_groups_bytes"] = _weight_layout(files)
        info["config_kv"]["num_attention_heads"] = info["config_kv"]["num_attention_heads"] or text.get("num_heads")
        info["config_kv"]["num_hidden_layers"] = info["config_kv"]["num_hidden_layers"] or text.get("num_layers")
    except (OSError, ValueError, KeyError) as exc:
        info["error"] = str(exc)
    return info


def _package(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def _windows_inventory():
    import winreg
    cpu_name = None
    adapters = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu_name = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        path = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            for i in range(winreg.QueryInfoKey(key)[0]):
                child = winreg.EnumKey(key, i)
                if child.isdecimal():
                    with winreg.OpenKey(key, child) as device:
                        adapters.append({"name": winreg.QueryValueEx(device, "DriverDesc")[0],
                                         "driver": winreg.QueryValueEx(device, "DriverVersion")[0]})
    except OSError:
        pass
    return {"cpu_name": cpu_name, "registered_display_drivers": adapters}


def sample_gpus():
    fields = "index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,compute_cap,driver_version,pci.bus_id"
    raw = capture(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"])
    keys = ("index", "uuid", "name", "total_mib", "used_mib", "free_mib", "utilization_pct",
            "compute_capability", "driver", "pci_bus_id")
    rows = []
    for row in csv.reader(raw["stdout"].splitlines(), skipinitialspace=True):
        if len(row) == len(keys):
            record = dict(zip(keys, row))
            for key in ("index", "total_mib", "used_mib", "free_mib", "utilization_pct"):
                record[key] = int(record[key]) if record[key].isdecimal() else None
            rows.append(record)
    return rows, raw


def probe(model_path=None):
    gpus, smi = sample_gpus()
    commands = {"gpu": smi, "topology": capture(["nvidia-smi", "topo", "-m"]),
                "driver_capabilities": capture(["nvidia-smi", "--version"]),
                "nvcc": capture(["nvcc", "--version"]),
                "compute_processes": capture(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                              "--format=csv,noheader,nounits"])}
    packages = {n: _package(n) for n in ("torch", "vllm", "transformers", "triton", "flashinfer-python",
                       "flash-attn", "humming-kernels", "nvidia-nccl-cu12", "nvidia-nccl-cu13")}
    torch_runtime = None
    if packages["torch"]:
        script = ("import json, torch; print(json.dumps(dict(cuda_build=torch.version.cuda, "
                  "nccl=torch.cuda.nccl.version() if hasattr(torch._C, '_nccl_version') else None,"
                  "visible_gpu_count=torch.cuda.device_count())))")
        commands["torch"] = capture([sys.executable, "-c", script], timeout=45)
        if commands["torch"]["returncode"] == 0:
            torch_runtime = json.loads(commands["torch"]["stdout"].splitlines()[-1])
    paths = []
    if model_path:
        paths.append(Path(model_path))
    else:
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        cache = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
        paths.extend(p.parent for p in cache.glob("models--*/snapshots/*/config.json"))
    meminfo = Path("/proc/meminfo")
    available = None
    if meminfo.is_file():
        match = re.search(r"^MemAvailable:\s+(\d+) kB", meminfo.read_text(), re.M)
        available = int(match[1]) * 1024 if match else None
    return {"collected_utc": datetime.now(timezone.utc).isoformat(), "os": platform.platform(),
            "windows_hardware": _windows_inventory() if os.name == "nt" else None,
            "host_available_bytes": available,
            "cpu": platform.processor(), "cpu_logical_count": os.cpu_count(), "python": sys.version,
            "packages": packages, "torch_runtime": torch_runtime,
            "gpu_count": len(gpus) if smi["returncode"] == 0 else None,
            "gpus": gpus, "commands": commands,
            "models": [local_model(p) for p in dict.fromkeys(paths)], "runtime_kv_cache": None}
