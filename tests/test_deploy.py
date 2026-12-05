import io
import json
from pathlib import Path

import pytest

from serving_toolkit import deployment as d
from serving_toolkit.envprobe import local_model

CATALOG = Path(__file__).resolve().parents[1] / "configs"
SMALL = d.profiles(CATALOG / "deploy-small.yaml")["small"]


def test_legal_profiles_and_cli():
    plans = d.profiles(CATALOG / "deploy-h20.yaml")
    assert len(plans) == 21
    for name, cfg in plans.items():
        assert cfg["tensor_parallel_size"] * cfg["prefill_context_parallel_size"] == 8
        cmd = d.command(cfg)
        assert "--revision" in cmd and "--model-revision" not in cmd
        if name.startswith("pcp-"):
            assert "--no-enable-prefix-caching" in cmd
        if name == "decode-humming":
            assert json.loads(cmd[cmd.index("--quantization-config") + 1]) == {"moe": {"activation": "fp8_per_token"}}


@pytest.mark.parametrize("override", [
    {"enable_prefix_caching": True}, {"async_scheduling": True}, {"speculative_config": {}},
    {"enforce_eager": False}, {"max_num_seqs": 8192}, {"gpu_memory_utilization": 1.2},
    {"enable_chunked_prefill": False}, {"enable_expert_parallel": "true"}, {"tensor_parallel_size": True},
])
def test_reject_invalid(override):
    cfg = d.profiles(CATALOG / "deploy-h20.yaml")["pcp-tp4"]
    with pytest.raises(ValueError):
        d.command({**cfg, **override})


def test_snapshot_inventory_and_missing_shard(tmp_path):
    header = json.dumps({"model.layers.0.engram.embed.weight": {"data_offsets": [0, 8]},
                         "model.layers.0.experts.w": {"data_offsets": [8, 12]}}).encode()
    (tmp_path / "w.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(12))
    index = {"weight_map": {"a": "w.safetensors", "b": "missing.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    (tmp_path / "config.json").write_text('{"text_config":{"model_type":"deepseek_v41"}}')
    raw = local_model(tmp_path)
    assert raw["missing_shards"] == ["missing.safetensors"]
    assert raw["weight_groups_bytes"] == {"engram_embedding": 8, "routed_experts": 4, "remaining": 0}


def inventory(cfg):
    gpu = dict(index=0, uuid="GPU-123", name="H20", total_mib=96000, used_mib=18,
               free_mib=95982, utilization_pct=0, compute_capability="9.0")
    model = {"path": cfg["model_path"], "weight_file_bytes": 1024,
             "config_kv": {"num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 16,
                           "num_hidden_layers": 4}, "model_type": "llama"}
    return {"gpus": [gpu], "commands": {"compute_processes": {"returncode": 0, "stdout": ""}},
            "models": [model]}


def test_memory_screen_and_occupancy():
    env = inventory(SMALL)
    decision = d.feasibility(SMALL, env, "0")
    assert decision["status"] == "NEEDS_ENGINE_PROFILE"
    assert decision["dense_full_attention_kv_bytes_per_rank_per_full_sequence"] == 2 * 4 * 2 * 16 * 2048 * 2
    env["commands"]["compute_processes"]["stdout"] = "GPU-123, 2430"
    assert d.feasibility(SMALL, env, "0")["status"] == "BLOCKED"
    assert d.feasibility(SMALL, env, "0,0")["status"] == "BLOCKED"


def test_backend_table_excludes_command_echo():
    log = """args --moe-backend humming
(Worker TP0)   layer     | count | backend | modules
(Worker TP0)   attention | 38 | FLASHMLA_SPARSE_DSV41 [kv_cache=fp8_ds_mla] | layers.0-37.attn
(Worker TP0)   moe | 38 | HummingExperts [w=mxfp4, a=fp8] | layers.0-37.experts
"""
    evidence = d.select_backend_evidence(log)
    assert evidence["moe"]["rows"][0]["backend"] == "HummingExperts [w=mxfp4, a=fp8]"
    assert evidence["linear"]["status"] == "UNKNOWN"
    assert d.select_backend_evidence("--attention-backend FLASHMLA")["attention"]["status"] == "UNKNOWN"


def test_health_check_and_cleanup_on_bench_error(tmp_path, monkeypatch):
    model = tmp_path / "snapshots" / ("1" * 40)
    model.mkdir(parents=True)
    cfg = dict(SMALL, model_path=str(model), model_revision=model.name)
    monkeypatch.setattr(d, "probe", lambda _: inventory(cfg))
    monkeypatch.setattr(d.sys, "platform", "linux")
    monkeypatch.setattr(d, "_check_build", lambda: {"verified_target": d.TARGET})
    monkeypatch.setattr(d, "_gpu_sampler", lambda *args: None)
    monkeypatch.setattr(d, "sample_gpus", lambda: (inventory(cfg)["gpus"], {}))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(d, "capture", lambda *args, **kwargs: {
        "returncode": 0, "stdout": " ".join(d.command(cfg) + ["--host", "--port"]), "stderr": ""})
    stopped = []
    child = type("Child", (), {"poll": lambda self: None})()
    monkeypatch.setattr(d.subprocess, "Popen", lambda *args, **kwargs: child)
    monkeypatch.setattr(d, "_stop_group", lambda process: stopped.append(process))

    def open_url(url, **kwargs):
        response = io.BytesIO(b'{"data":[{"id":"small"}]}')
        response.status = 200
        return response

    monkeypatch.setattr(d.urllib.request, "urlopen", open_url)
    out = tmp_path / "run"
    with pytest.raises(RuntimeError, match="bench error"):
        with d.managed_server(cfg, out, [0]) as url:
            assert url.startswith("http://127.0.0.1:")
            raise RuntimeError("bench error")
    assert stopped == [child]
    assert (out / "launch.json").exists() and (out / "backends.json").exists()
