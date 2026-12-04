"""Run both clients against an isolated server, using identical text prompts."""

import argparse
import asyncio
import json
import os
import shutil
import subprocess
from pathlib import Path

from serving_toolkit.bench import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--served-model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--concurrency", type=int, default=2)
    args = p.parse_args()
    binary = shutil.which("vllm")
    if binary is None:
        p.error("vllm bench serve is required in the selected environment")
    if not args.model_path.is_dir() or args.count < 1 or args.concurrency < 1:
        p.error("supply a local model/tokenizer directory and positive load sizes")
    args.out.mkdir(parents=True, exist_ok=False)
    base = args.base_url.rstrip("/").removesuffix("/v1")
    trace = [dict(id=f"official-{i}", category="text", max_tokens=16,
                  prompt=f"Experiment {i}. Explain how a matrix transpose works.")
             for i in range(args.count)]
    corpus = args.out / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(dict(prompt=r["prompt"], output_tokens=r["max_tokens"]))
                              + "\n" for r in trace), encoding="utf-8")
    asyncio.run(run(base, args.served_model, trace[:1], args.out/"toolkit-warmup", ignore_eos=True))
    ours = asyncio.run(run(base, args.served_model, trace, args.out/"toolkit",
                           concurrency=args.concurrency, ignore_eos=True))
    cmd = [binary, "bench", "serve", "--backend", "openai", "--base-url", base,
           "--endpoint", "/v1/completions", "--model", str(args.model_path.resolve()),
           "--served-model-name", args.served_model, "--dataset-name", "custom",
           "--dataset-path", str(corpus), "--custom-output-len", "-1", "--skip-chat-template",
           "--disable-shuffle", "--num-prompts", str(args.count), "--num-warmups", "1",
           "--max-concurrency", str(args.concurrency), "--request-rate", "inf",
           "--temperature", "0", "--ignore-eos", "--save-result", "--save-detailed",
           "--percentile-metrics", "ttft,tpot,e2el", "--metric-percentiles", "50,95,99",
           "--result-dir", str(args.out), "--result-filename", "official.json"]
    (args.out/"argv.json").write_text(json.dumps(cmd, indent=2), encoding="utf-8")
    with (args.out/"official.log").open("w", encoding="utf-8") as log:
        subprocess.run(cmd, env={**os.environ, "HF_HUB_OFFLINE": "1"}, check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    ref = json.loads((args.out/"official.json").read_text(encoding="utf-8"))
    comparisons = {}
    for field, key in (("success","completed"), ("input_tokens","total_input_tokens"),
                       ("output_tokens","total_output_tokens"), ("request_rps","request_throughput"),
                       ("output_tok_s","output_throughput")):
        comparisons[field] = dict(toolkit=ours[field], official=ref[key])
    for field in ("ttft", "tpot"):
        for percentile in ("mean", "p50", "p95", "p99"):
            key = ("median" if percentile=="p50" else percentile) + "_" + field + "_ms"
            comparisons[field+"_"+percentile] = dict(toolkit=ours[field+"_ms"][percentile],
                                                     official=ref.get(key))
    counts_match = ours["success"] == ref["completed"] == args.count and all(
        comparisons[key]["toolkit"] == comparisons[key]["official"]
        for key in ("input_tokens", "output_tokens"))
    (args.out/"comparison.json").write_text(json.dumps(dict(
        counts_match=counts_match, comparison=comparisons), indent=2), encoding="utf-8")
    if not counts_match:
        raise SystemExit("token totals or completed counts differ; see comparison.json")


if __name__ == "__main__":
    main()
