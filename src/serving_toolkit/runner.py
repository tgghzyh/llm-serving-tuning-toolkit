"""Expand bounded studies, start one isolated engine at a time and retain each round."""
import asyncio
import contextlib
import fnmatch
import hashlib
import itertools
import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import bench
from .selection import validate_slo
from .workloads import make_trace


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                    encoding="utf-8")


def read_suite(file):
    file = Path(file)
    config = yaml.safe_load(file.read_text(encoding="utf-8-sig"))
    validate_slo(config["slo"])
    if config["engine"] not in {"cpu", "mock", "vllm"}:
        raise ValueError("unknown engine")
    if config["engine"] == "vllm":
        from .deployment import profiles
        config["profiles"] = profiles(file.parent / config["catalog"])
    cases = config.setdefault("cases", {})
    for name, study in config.get("studies", {}).items():
        axis = "rate" if "rate" in study else "concurrency"
        for n, m, level in itertools.product(study.get("input_tokens", [None]),
                                            study["output_tokens"], study[axis]):
            case_id = f"{name}-{n or 'mixed'}x{m}-{axis}{level}"
            if case_id in cases:
                raise ValueError(f"duplicate case {case_id}")
            cases[case_id] = dict(kind=study["kind"], input_tokens=n, output_tokens=m,
                                  count=study["count"], profiles=study["profiles"])
            cases[case_id][axis] = level
    return config


def pairs(config, profile=None, case=None):
    result = []
    for p in config["profiles"]:
        for c, spec in config["cases"].items():
            if (profile and not fnmatch.fnmatchcase(p, profile)) or (case and not fnmatch.fnmatchcase(c, case)):
                continue
            if any(fnmatch.fnmatchcase(p, pat) for pat in spec.get("profiles", ["*"])):
                result.append((p, c))
    if not result:
        raise ValueError("no compatible profile and workload combination")
    return result


def token_pool(engine, model_path, tokenizer_mode=None):
    if engine == "mock":
        return list(range(100, 2148))
    if tokenizer_mode == "deepseek_v41":
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(Path(model_path) / "tokenizer.json"))
        reserved = set(tokenizer.get_added_tokens_decoder())
        return sorted(set(tokenizer.get_vocab(with_added_tokens=False).values()) - reserved)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    special = set(tok.all_special_ids)
    # Choose verified in-vocabulary IDs from the tokenizer, never special or added controls.
    return sorted(t for t in set(tok.get_vocab().values()) if t < tok.vocab_size and t not in special)


def trace_for(spec, pool, seed):
    args = {k: spec[k] for k in ("count", "input_tokens", "output_tokens") if k in spec}
    if spec["kind"] != "scaled-mixed":
        return make_trace(spec["kind"], safe_ids=pool, seed=seed, **args)
    if spec["count"] % 5:
        raise ValueError("scaled mixed count must be a multiple of five")
    trace = []
    for i in range(spec["count"]):
        long = i % 5 == 0
        item, = make_trace("decode", safe_ids=pool, seed=seed+i, count=1,
                           input_tokens=spec["lengths"][0 if long else 1],
                           output_tokens=spec["output_tokens"])
        item["category"] = "long" if long else "short"
        trace.append(item)
    return trace


@contextlib.contextmanager
def endpoint(engine, profile, model, model_path, out, gpu_ids):
    if engine == "mock":
        from .mock import mock_server
        with mock_server() as url:
            yield url
    elif engine == "cpu":
        from .cpu_server import create_server
        with create_server(model_path, port=0, threads=profile["threads"], model_id=model) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{server.server_port}"
            finally:
                server.shutdown()
                thread.join()
    else:
        from .deployment import managed_server
        with managed_server(profile, out, gpu_ids) as url:
            yield url


def run_suite(args):
    from .envprobe import probe
    cfg = read_suite(args.config)
    jobs = pairs(cfg, args.profile, args.case)
    engine = cfg["engine"]
    model_path = args.model_path
    revision = args.revision or cfg.get("model_revision")
    if engine == "vllm":
        if not args.gpus:
            raise ValueError("vLLM requires allocated --gpus")
        selected = {p for p, _ in jobs}
        for p in selected:
            profile = cfg["profiles"][p]
            profile["model_path"] = str(Path(model_path or profile["model_path"]).resolve())
            profile["model_revision"] = args.revision or profile["model_revision"]
        weights = {(cfg["profiles"][p]["model_path"], cfg["profiles"][p]["model_revision"]) for p in selected}
        if len(weights) != 1:
            raise ValueError("compare deployment settings on one weight snapshot; run each revision separately")
        folder, revision = weights.pop()
        model_path = Path(folder)
    if engine == "vllm" and len(jobs) > 1 and not args.all:
        raise ValueError("select one --profile and --case for the first test, or use --all for a sweep")
    if engine == "cpu" and not args.model_path:
        raise ValueError("CPU requires --model-path to an existing local snapshot")
    if model_path and not (model_path / "config.json").is_file():
        raise ValueError("model_path must contain the local model config.json")
    if engine == "cpu" and (model_path.name != cfg["model_revision"] or revision != cfg["model_revision"]):
        raise ValueError("CPU suite expects the named pinned TinyStories snapshot directory")
    rounds = args.rounds if args.rounds is not None else cfg["rounds"]
    if args.screen:
        rounds = 1
        for spec in cfg["cases"].values():
            if spec["kind"] != "shared":
                spec["count"] = min(spec["count"], 10 if spec["kind"] in {"mixed", "scaled-mixed"} else 8)
    if rounds < 1:
        raise ValueError("rounds must be positive")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    save(out / "environment.json", probe(str(model_path) if model_path else None))
    modes = {cfg["profiles"][p].get("tokenizer_mode") for p, _ in jobs}
    if len(modes) != 1:
        raise ValueError("a comparative suite requires one tokenizer mode")
    pool = token_pool(engine, model_path, modes.pop())
    manifest = dict(engine=engine, started_utc=datetime.now(timezone.utc).isoformat(),
                    seed=cfg["seed"], rounds=rounds, slo=cfg["slo"], jobs=jobs,
                    cases=cfg["cases"], profiles=cfg["profiles"], runs=[], status="RUNNING",
                    screening=args.screen,
                    revision=revision, gpu_ids=args.gpus,
                    token_pool_sha256=hashlib.sha256(json.dumps(pool).encode()).hexdigest())
    save(out / "manifest.json", manifest)
    try:
        for r in range(1, rounds+1):
            order = jobs if r % 2 else list(reversed(jobs))
            for profile_name, case in order:
                spec = cfg["cases"][case]
                profile = dict(cfg["profiles"][profile_name])
                model = profile.get("served_model_name") or cfg.get("model", "mock")
                trace = trace_for(spec, pool, cfg["seed"])
                max_input = max(len(t["prompt"]) for t in trace)
                if engine == "vllm" and any(len(t["prompt"]) + t["max_tokens"] > profile["max_model_len"] for t in trace):
                    raise ValueError("trace exceeds deployed context limit")
                if spec["kind"] == "prefill" and profile.get("enable_prefix_caching"):
                    raise ValueError("prefill isolation requires prefix caching disabled")
                path = out / profile_name / case / f"round-{r}"
                path.mkdir(parents=True)
                entry = dict(profile=profile_name, case=case, round=r,
                             path=path.relative_to(out).as_posix(), status="STARTING")
                manifest["runs"].append(entry)
                t = time.perf_counter()
                with endpoint(engine, profile, model, model_path, path, args.gpus) as url:
                    entry["startup_seconds"] = time.perf_counter()-t
                    # Warm the actual input shape with a disjoint request, before measured seeds.
                    warm, = make_trace("decode", safe_ids=pool, seed=cfg["seed"] + 1000000,
                                       count=1, input_tokens=max_input, output_tokens=spec.get("output_tokens", 1))
                    warmed = asyncio.run(bench.run(url, model, [warm], path/"warmup"))
                    if warmed["success"] != 1:
                        raise RuntimeError(f"warmup failed; see {path/'warmup'/'requests.jsonl'}")
                    limits = {k: v for k, v in cfg["slo"].items() if k.endswith("_ms")}
                    if spec.get("output_tokens") == 1:
                        limits.pop("tpot_ms", None)
                    summary = asyncio.run(bench.run(
                        url, model, trace, path, concurrency=spec.get("concurrency",1),
                        rate=spec.get("rate"), **limits))
                    entry["status"] = "OK" if summary["success"] == len(trace) else "REQUEST_ERRORS"
                save(out/"manifest.json", manifest)
        manifest["status"] = "REQUEST_ERRORS" if any(x["status"] != "OK" for x in manifest["runs"]) else "COMPLETE"
    except BaseException as exc:
        manifest.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED",
                        reason=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        manifest["elapsed_seconds"] = time.perf_counter() - start
        save(out/"manifest.json", manifest)
    return out
