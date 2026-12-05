"""Audit the offline vLLM commit used to construct GPU profiles."""
import argparse
import ast
import hashlib
import json
import subprocess
from pathlib import Path

from serving_toolkit.deployment import TARGET, command, profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def read(name):
        return subprocess.check_output(["git", "-C", args.checkout, "show", TARGET + ":" + name])

    paths = ("vllm/engine/arg_utils.py", "vllm/entrypoints/common/cli_args.py",
             "vllm/config/cache.py", "vllm/config/parallel.py", "vllm/config/quantization.py",
             "vllm/models/deepseek_v41/nvidia/model.py", "vllm/models/deepseek_v41/attention.py",
             "vllm/model_executor/layers/fused_moe/oracle/mxfp4.py", "vllm/model_inspection.py",
             "vllm/model_executor/model_loader/utils.py", "vllm/v1/worker/gpu_worker.py")
    blobs = {name: read(name) for name in paths}
    string_flags = {node.value for node in ast.walk(ast.parse(blobs[paths[0]]))
                    if isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and node.value.startswith("--")}
    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    seen = set()
    for path in cfg_dir.glob("deploy-*.yaml"):
        for cfg in profiles(path).values():
            seen.update(arg for arg in command(cfg)[1:] if arg.startswith("--"))
    checks = {}
    common = blobs[paths[1]].decode()
    for flag in sorted(seen):
        key = flag.replace("--no-", "--", 1)
        frontend_field = key[2:].replace("-", "_") + ":"
        checks[flag] = "engine flag" if key in string_flags else (
            "frontend dataclass" if frontend_field in common else "MISSING")
    evidence = {"source": "vllm-project/vllm", "commit": TARGET,
                "sha256": {p: hashlib.sha256(blob).hexdigest() for p, blob in blobs.items()},
                "profile_flags": checks, "kind": "STATIC_SOURCE_AUDIT",
                "runtime_help": "Captured by managed_server at startup"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf8")
    if "MISSING" in checks.values():
        raise SystemExit("unresolved CLI flag")


if __name__ == "__main__":
    main()
