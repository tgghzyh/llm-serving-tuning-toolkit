"""Capture and compare greedy engine outputs, or grade a fixed cross-version suite."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen


PROMPTS = [
    "One day, a small bird", "The children found a red", "After the rain,",
    "When the clock struck nine,", "There was a little dog who", "Once upon a time,",
    "In a quiet forest,", "The cat looked inside the box and",
    "def add(a, b):\n    ", "SELECT count(*) FROM", "for i in range(3):\n    ",
    "def is_even(n): return", "The time complexity of binary search is",
    "A queue removes items in", "To reverse a Python list,", "A mutex protects",
    "The capital of Japan is", "Water freezes at", "Three plus seven equals",
    "The opposite of cold is", "At sea level, water boils at", "A triangle has",
    "An hour contains", "A leap year has",
    "甲有三本书，乙有两本，共有", "解释向量点积：", "Hello, 世界！", "备注：\n第一条",
    "Record A=blue. Record B=red. B is", "Monday: 4. Tuesday: 9. Total:",
    "A said to B: \"Please open the", "The note read:\n\nMeet me at",
]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(obj, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def post(url, path, payload):
    req = Request(url.rstrip("/") + path, data=json.dumps(payload).encode(),
                  headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=180) as response:
            return json.load(response)
    except HTTPError as exc:
        raise ValueError(f"HTTP {exc.code}: {exc.read(4096).decode(errors='replace')}") from exc


def capture(url, model, weights_id, max_tokens=64, logprobs=True):
    if not 1 <= max_tokens <= 64:
        raise ValueError("max_tokens must be in [1,64]")
    records = []
    for i, prompt in enumerate(PROMPTS):
        row = {"id": i, "prompt": prompt}
        payload = {"model": model, "prompt": prompt, "temperature": 0, "return_token_ids": True,
                   "max_tokens": max_tokens}
        if logprobs:
            payload["logprobs"] = 1
        try:
            response = post(url, "/v1/completions", payload)
            choice = response["choices"][0]
            row.update(token_ids=choice["token_ids"], finish_reason=choice["finish_reason"],
                       logprobs=(choice.get("logprobs") or {}).get("token_logprobs"),
                       request_id=response.get("id"))
            if row["finish_reason"] not in {"stop", "length"}:
                raise ValueError(f"invalid terminal state {row['finish_reason']!r}")
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            row["error"] = str(exc)
        records.append(row)
    return {"model": model, "weights_id": weights_id, "engine": url, "max_tokens": max_tokens,
            "temperature": 0, "records": records}


def compare(baseline, candidate, atol=1e-4):
    if not math.isfinite(atol) or atol < 0:
        raise ValueError("invalid logprob absolute tolerance")
    for field in ("weights_id", "max_tokens", "temperature"):
        if field not in baseline or baseline[field] != candidate.get(field):
            raise ValueError(f"incompatible {field}")
    if not baseline["weights_id"] or baseline["temperature"] != 0:
        raise ValueError("greedy sampling and a weight identifier are required")
    if len(baseline["records"]) != len(PROMPTS) or len(candidate["records"]) != len(PROMPTS):
        raise ValueError("expected 32 completed attempts per side")
    cases = []
    for index, (left, right) in enumerate(zip(baseline["records"], candidate["records"])):
        if any((r["id"], r["prompt"]) != (index, PROMPTS[index]) for r in (left, right)):
            raise ValueError("prompt trace changed")
        case = {"id": index, "issues": [], "comparable_logprobs": 0}
        cases.append(case)
        if left.get("error") or right.get("error"):
            case["issues"].append("capture_error")
            continue
        a, b = left.get("token_ids"), right.get("token_ids")
        if any(not isinstance(seq, list) or not 1 <= len(seq) <= baseline["max_tokens"]
               or any(type(t) is not int or t < 0 for t in seq) for seq in (a, b)):
            case["issues"].append("invalid_token_ids")
            continue
        if left.get("finish_reason") != right.get("finish_reason") or (
            left.get("finish_reason") not in {"length", "stop"}
        ):
            case["issues"].append("finish_reason")
        common = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        if a != b:
            case.update(first_token_difference=common)
            case["issues"].append("token_divergence")
        distances = []
        logs = [r.get("logprobs") for r in (left, right)]
        for seq, values in zip((a, b), logs):
            if values is not None and (
                not isinstance(values, list) or len(values) != len(seq)
                or any(v is not None and (type(v) not in (float, int) or not math.isfinite(v))
                       for v in values)
            ):
                case["issues"].append("malformed_logprobs")
                break
        else:
            if all(isinstance(values, list) for values in logs):
                distances = [abs(x - y) for x, y in zip(logs[0][:common], logs[1][:common])
                             if x is not None and y is not None]
            case["comparable_logprobs"] = len(distances)
            case["max_logprob_abs_diff"] = max(distances, default=None)
            if distances and max(distances) > atol:
                case["issues"].append("logprob_tolerance")
    return {"status": "REVIEW" if any(c["issues"] for c in cases) else "PASS",
            "matched_cases": sum(not c["issues"] for c in cases), "n": len(cases),
            "comparable_logprobs": sum(c["comparable_logprobs"] for c in cases),
            "logprob_abs_tolerance": atol, "cases": cases}


def cpu_check(path, outdir):
    """Direct HF generate reference vs incremental decoder over local HTTP."""
    import threading
    from contextlib import ExitStack
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .cpu_server import create_server

    outdir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True).cpu().eval()
    files = {f.name: digest(f.read_bytes()) for f in sorted(path.iterdir()) if f.is_file()}
    fingerprint = digest(json.dumps(files, sort_keys=True).encode())
    meta = {"weights_id": fingerprint, "model": path.name, "temperature": 0, "max_tokens": 64}
    save(outdir / "manifest.json", {**meta, "files": files, "torch": str(torch.__version__),
                                   "transformers": transformers.__version__, "device": "cpu",
                                   "threads": 1, "dtype": str(model.dtype)})
    baseline = dict(meta, engine="transformers.generate", records=[])
    for i, prompt in enumerate(PROMPTS):
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        with torch.inference_mode():
            out = model.generate(ids, do_sample=False, max_new_tokens=64,
                                 pad_token_id=tokenizer.eos_token_id,
                                 return_dict_in_generate=True, output_scores=True)
        seq = out.sequences[0, ids.shape[1]:].tolist()
        baseline["records"].append({"id": i, "prompt": prompt, "token_ids": seq,
                                    "finish_reason": "stop" if seq[-1] == tokenizer.eos_token_id else "length",
                                    "logprobs": [float(scores[0].log_softmax(-1)[t])
                                                 for scores, t in zip(out.scores, seq)]})
    save(outdir / "baseline.json", baseline)
    del model
    with ExitStack() as stack:
        server = stack.enter_context(create_server(path, port=0, model_id="local"))
        server_thread = threading.Thread(target=server.serve_forever)
        server_thread.start()
        stack.callback(server_thread.join)
        stack.callback(server.shutdown)
        actual = capture(f"http://127.0.0.1:{server.server_port}", "local", fingerprint)
    save(outdir / "candidate.json", actual)
    comparison = compare(baseline, actual)
    save(outdir / "comparison.json", comparison)
    return comparison["status"] == "PASS"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("capture", "grade"):
        sub = commands.add_parser(name)
        sub.add_argument("--url", required=True)
        sub.add_argument("--model", required=True)
        sub.add_argument("--weights-id", required=True)
        sub.add_argument("--out", type=Path, required=True)
        if name == "capture":
            sub.add_argument("--no-logprobs", action="store_true")
        else:
            sub.add_argument("--suite", type=Path, required=True)
    sub = commands.add_parser("compare")
    sub.add_argument("baseline", type=Path)
    sub.add_argument("candidate", type=Path)
    sub.add_argument("--atol", type=float, default=1e-4)
    sub.add_argument("--out", type=Path, required=True)
    sub = commands.add_parser("cpu-check")
    sub.add_argument("--model-path", type=Path, required=True)
    sub.add_argument("--out", type=Path, required=True)
    sub = commands.add_parser("prepare")
    sub.add_argument("--data-dir", type=Path, required=True)
    sub.add_argument("--out", type=Path, required=True)
    sub = commands.add_parser("paired")
    sub.add_argument("baseline", type=Path)
    sub.add_argument("candidate", type=Path)
    sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from .evaluation import prepare, grade, paired
    if args.action == "cpu-check":
        return 0 if cpu_check(args.model_path, args.out) else 1
    if args.action == "capture":
        report = capture(args.url, args.model, args.weights_id, logprobs=not args.no_logprobs)
        save(args.out, report)
        return int(any("error" in r for r in report["records"]))
    if args.action == "prepare":
        save(args.out, prepare(args.data_dir))
    elif args.action == "grade":
        report = grade(args.url, args.model, args.weights_id, json.loads(args.suite.read_text("utf-8")))
        save(args.out, report)
        return int(any("error" in r for r in report["records"]))
    elif args.action == "paired":
        paired(json.loads(args.baseline.read_text("utf-8")),
               json.loads(args.candidate.read_text("utf-8")), args.out)
    else:
        report = compare(json.loads(args.baseline.read_text("utf-8")),
                         json.loads(args.candidate.read_text("utf-8")), args.atol)
        save(args.out, report)
        return int(report["status"] != "PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
