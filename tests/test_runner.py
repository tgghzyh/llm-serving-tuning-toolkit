import csv
import json
import sys
from pathlib import Path

import pytest

from serving_toolkit.cli import main
from serving_toolkit.report import generate
from serving_toolkit.runner import pairs, read_suite, trace_for

ROOT = Path(__file__).resolve().parents[1]


def test_bounded_target_matrix():
    cfg = read_suite(ROOT / "configs/h20.yaml")
    jobs = pairs(cfg)
    assert len(jobs) == 113
    for profile, case in jobs:
        if cfg["profiles"][profile]["prefill_context_parallel_size"] > 1:
            assert case.startswith(("prefill-", "pcp-decode-"))
            assert not cfg["profiles"][profile]["enable_prefix_caching"]
    with pytest.raises(ValueError, match="no compatible"):
        pairs(cfg, "pcp-tp2", "shared*")


def test_scaled_mixed_lengths_and_replay():
    spec = {"kind": "scaled-mixed", "lengths": [256,32], "count": 10, "output_tokens": 8}
    trace = trace_for(spec, range(100), 42)
    assert trace == trace_for(spec, range(100), 42)
    assert [len(r["prompt"]) for r in trace] == [256,32,32,32,32]*2
    assert len({r["id"] for r in trace}) == 10


def test_replay_with_impossible_slo(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    report_dir = tmp_path / "report"
    monkeypatch.setattr("serving_toolkit.envprobe.probe", lambda _: {})
    monkeypatch.setattr(sys, "argv", [
        "serving-tune", "run", str(ROOT / "configs/mock.yaml"),
        "--case", "closed", "--out", str(run_dir),
    ])
    main()

    override = tmp_path / "slo.yaml"
    override.write_text("ttft_ms: 0", encoding="utf-8")
    generate(run_dir, report_dir, override=override)

    result = json.loads((report_dir / "selection.json").read_text(encoding="utf-8"))
    decision = result["decisions"]["closed"]
    assert decision["winner"] is None
    assert "ttft_ms p95" in decision["candidates"]["loopback"]["reasons"]
    with (report_dir / "comparison.csv").open(encoding="utf-8", newline="") as f:
        row, = csv.DictReader(f)
    assert int(row["success"]) == int(row["total"]) == 8
    assert float(row["goodput_rps"]) == 0
    assert (report_dir / "rounds.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_command_cli_uses_yaml_and_overrides(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["serving-tune", "command", str(ROOT/"configs/deploy-h20.yaml"),
                                      "--profile", "pcp-tp4", "--revision", "custom-snapshot"])
    main()
    cmd = json.loads(capsys.readouterr().out)
    assert cmd[cmd.index("--revision")+1] == "custom-snapshot"
    assert cmd[cmd.index("--prefill-context-parallel-size")+1] == "2"
