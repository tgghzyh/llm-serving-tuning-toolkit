"""Cross-check a recorded round against the pinned vLLM metrics function on CPU."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np


COMMIT = "4c0aa43564ef793d872550840cb6ae8990151594"
FUNCTION_HASH = "48b20896746c098b197ba11f808537cf91548e48b11f37c6830479ade74b0046"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve-source", type=Path, required=True)
    parser.add_argument("--round", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.serve_source.read_text(encoding="utf-8")
    fn = next(n for n in ast.parse(source).body if getattr(n, "name", "") == "calculate_metrics")
    body = ast.get_source_segment(source, fn)
    if hashlib.sha256(body.encode()).hexdigest() != FUNCTION_HASH:
        parser.error("official calculate_metrics differs from the audited reference revision")
    # Execute only the digest-verified upstream function. Dataclass constructor replaced
    # with an attribute container; no framework, CUDA or remote Python code is loaded.
    namespace = dict(np=np, BenchmarkMetrics=SimpleNamespace, TERM_PLOTLIB_AVAILABLE=False,
                     warnings=warnings, MILLISECONDS_TO_SECONDS_CONVERSION=1000)
    exec("from __future__ import annotations\n" + body, namespace)
    summary = json.loads((args.round/"summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(s) for s in (args.round/"requests.jsonl").read_text(encoding="utf-8").splitlines()]
    outputs = []
    for r in rows:
        ok = r["success"]
        # Official completions uses last choice latency. Supply last content, matching
        # our TPOT definition. E2E, ITL and maximum concurrency are not compared.
        outputs.append(SimpleNamespace(success=ok, prompt_len=r["input_tokens"],
            output_tokens=r["output_tokens"], start_time=r["sent_s"], error=r["error"],
            ttft=r["ttft_ms"]/1000 if ok else 0, itl=[], input_audio_duration=0,
            latency=r["last_content_s"]-r["sent_s"] if ok else 0))
    ref, _ = namespace["calculate_metrics"]([], outputs, summary["seconds"], None, [50,95,99], {})
    pairs = {"success": (summary["success"], ref.completed),
             "input_tokens": (summary["input_tokens"], ref.total_input),
             "output_tokens": (summary["output_tokens"], ref.total_output),
             "request_rps": (summary["request_rps"], ref.request_throughput),
             "output_tok_s": (summary["output_tok_s"], ref.output_throughput)}
    for metric in ("ttft", "tpot"):
        ours = summary[metric + "_ms"]
        if ours["n"]:
            pairs[metric+"_ms.mean"] = (ours["mean"], getattr(ref, f"mean_{metric}_ms"))
            for percentile, value in getattr(ref, f"percentiles_{metric}_ms"):
                key = f"p{percentile}"
                pairs[f"{metric}_ms.{key}"] = (ours[key], value)
    matches = all(math.isclose(a,b,abs_tol=1e-8,rel_tol=1e-9) for a,b in pairs.values())
    with args.out.open("x", encoding="utf-8") as dst:
        json.dump(dict(scope="aggregation on identical recorded timestamps and server usage",
                       matches=matches, reference_git=COMMIT, function_sha256=FUNCTION_HASH,
                       round=args.round.as_posix(), pairs={k: dict(toolkit=a, official=b)
                                                          for k,(a,b) in pairs.items()}),
                  dst, indent=2)
    if not matches:
        raise SystemExit("see aggregate comparison for mismatches")


if __name__ == "__main__":
    main()
