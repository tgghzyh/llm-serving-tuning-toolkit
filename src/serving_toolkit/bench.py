"""OpenAI-compatible streaming benchmark. All duration calculations use perf_counter."""

import asyncio
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import httpx

from . import metrics


async def events(response):
    """Decode SSE with UTF-8 fragments and multiple data lines per event."""
    data = []
    async for line in response.aiter_lines():
        if not line:
            if data:
                yield "\n".join(data)
                data = []
        elif line == "data" or line.startswith("data:"):
            data.append(line[5:].removeprefix(" "))
    if data:
        raise ValueError("incomplete SSE event at EOF")


def distribution(values):
    data = sorted(v for v in values if v is not None)
    def percentile(q):
        if not data:
            return None
        index = (len(data) - 1) * q
        lo, hi = math.floor(index), math.ceil(index)
        return data[lo] + (data[hi] - data[lo]) * (index - lo)
    return dict(n=len(data), mean=statistics.fmean(data) if data else None,
                p50=percentile(.5), p95=percentile(.95), p99=percentile(.99))


def aggregate(rows, seconds, limits):
    ok = [r for r in rows if r["success"]]
    good = [r for r in ok if all(value is None or (
        r[field] is not None and r[field] <= value) for field, value in limits.items())]
    result = {field: distribution(r[field] for r in ok)
              for field in ("ttft_ms", "tpot_ms", "e2e_ms")}
    sent = sorted(r["wire_send_s"] for r in rows if r["wire_send_s"] is not None)
    result.update(total=len(rows), success=len(ok), error_rate=(len(rows)-len(ok))/len(rows),
                  goodput_satisfied=len(good), goodput_rps=len(good)/seconds,
                  request_rps=len(ok)/seconds, seconds=seconds, wire_sends=len(sent),
                  actual_send_rps=((len(sent)-1)/(sent[-1]-sent[0])
                                   if len(sent)>1 and sent[-1]>sent[0] else None))
    for key in ("input", "output"):
        count = sum(r[f"{key}_tokens"] for r in ok)
        result[f"{key}_tokens"] = count
        result[f"{key}_tok_s"] = count / seconds
    return result


async def request(client, base, model, item, origin, deadline, timeout, ignore_eos):
    chat = "messages" in item
    payload = {"model": model, "max_tokens": item["max_tokens"], "temperature": 0,
               "stream": True, "stream_options": {"include_usage": True}}
    key = "messages" if chat else "prompt"
    payload[key] = item[key]
    if ignore_eos:
        payload["ignore_eos"] = True
    def now():
        return time.perf_counter() - origin
    row = dict(id=item["id"], server_id=None, category=item.get("category", "custom"),
               group=item.get("group"), warmup=item.get("warmup", False),
               target_output_tokens=item["max_tokens"], scheduled_s=deadline,
               sent_s=now(), wire_send_s=None, first_content_s=None, last_content_s=None,
               done_s=None, status=None, input_tokens=None, output_tokens=None, cached_tokens=None,
               finish_reason=None, content_events=0, timeout=False, success=False,
               error=None, ttft_ms=None, tpot_ms=None, e2e_ms=None)
    async def transport_trace(event, info):
        if event.endswith("send_request_headers.complete") and row["wire_send_s"] is None:
            row["wire_send_s"] = now()
    try:
        async with asyncio.timeout(timeout):
            async with client.stream(
                "POST", base + ("/chat/completions" if chat else "/completions"),
                headers={"X-Request-Id": item["id"]}, json=payload,
                extensions={"trace": transport_trace},
            ) as response:
                row["status"] = response.status_code
                if response.status_code != 200:
                    snippet = (await response.aread())[:512].decode(errors="replace")
                    raise ValueError(f"HTTP {response.status_code} {snippet}")
                terminated = False
                async for event in events(response):
                    if event == "[DONE]":
                        terminated = True
                        break
                    msg = json.loads(event)
                    if not isinstance(msg, dict):
                        raise ValueError("expected JSON object")
                    if msg.get("error"):
                        raise ValueError(f"stream error: {str(msg['error'])[:512]}")
                    row["server_id"] = msg.get("id", row["server_id"])
                    usage = msg.get("usage") or {}
                    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                    if type(cached) is int and cached >= 0:
                        row["cached_tokens"] = cached
                    for field, source in (("input_tokens", "prompt_tokens"),
                                          ("output_tokens", "completion_tokens")):
                        if source in usage:
                            n = usage[source]
                            if type(n) is not int or n < 0:
                                raise ValueError("invalid usage count")
                            row[field] = n
                    choices = msg.get("choices") or []
                    if choices:
                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        pieces = (choice.get("text"), delta.get("content"),
                                  delta.get("reasoning_content"), delta.get("reasoning"))
                        if any(isinstance(p, str) and p != "" for p in pieces):
                            stamp = now()
                            if row["first_content_s"] is None:
                                row["first_content_s"] = stamp
                            row["last_content_s"] = stamp
                            row["content_events"] += 1
                        if choice.get("finish_reason") is not None:
                            row["finish_reason"] = choice["finish_reason"]
                row["done_s"] = now()
                if not terminated or row["finish_reason"] is None:
                    raise ValueError("stream missing DONE or finish_reason")
                if row["input_tokens"] is None or row["output_tokens"] is None:
                    raise ValueError("missing server token usage")
                if not chat and isinstance(item["prompt"], list) and (
                    row["input_tokens"] != len(item["prompt"])
                ):
                    raise ValueError(f"server input_tokens={row['input_tokens']} differs from "
                                     f"submitted ID count={len(item['prompt'])}")
                if row["first_content_s"] is None or row["output_tokens"] == 0:
                    raise ValueError("no timed generation content")
                row["success"] = True
    except (TimeoutError, httpx.TimeoutException) as exc:
        row.update(timeout=True, error=f"timeout: {type(exc).__name__}")
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, httpx.HTTPError) as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"[:768]
    if row["done_s"] is None:
        row["done_s"] = now()
    row["e2e_ms"] = (row["done_s"] - row["sent_s"]) * 1000
    first, last, n = row["first_content_s"], row["last_content_s"], row["output_tokens"]
    if first is not None:
        row["ttft_ms"] = (first - row["sent_s"]) * 1000
        if n is not None and n > 1:
            row["tpot_ms"] = (last - first) * 1000 / (n - 1)
    return row


async def run(base_url, model, trace, out_dir, *, concurrency=1, rate=None, timeout=120,
              ttft_ms=None, tpot_ms=None, e2e_ms=None, ignore_eos=False, metrics_url=None):
    """A single measured round. Rate mode is open loop with no connection-pool cap."""
    if not trace or len({r["id"] for r in trace}) != len(trace):
        raise ValueError("trace must be nonempty with unique request IDs")
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if rate is not None and concurrency != 1:
        raise ValueError("rate controls its own open-loop arrivals; omit concurrency")
    if any(not math.isfinite(n) or n <= 0 for n in (timeout, *(() if rate is None else (rate,)))):
        raise ValueError("rate and timeout must be finite and positive")
    limits = dict(ttft_ms=ttft_ms, tpot_ms=tpot_ms, e2e_ms=e2e_ms)
    if any(v is not None and (not math.isfinite(v) or v < 0) for v in limits.values()):
        raise ValueError("latency limits must be nonnegative and finite")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    outputs = ["requests.jsonl", "requests.csv", "metrics.json", "summary.json"]
    if any((out / file).exists() for file in outputs):
        raise FileExistsError("benchmark artifacts already exist in this round directory")
    base = base_url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    url = metrics_url or base[:-3] + "/metrics"
    snapshots, rows = [], []
    warm = [r for r in trace if r.get("warmup")]
    follow = [r for r in trace if not r.get("warmup")]
    digest = hashlib.sha256(json.dumps(trace, sort_keys=True, separators=(",", ":")).encode())
    start_wall, origin = time.time(), time.perf_counter()
    async with httpx.AsyncClient(timeout=None, trust_env=False, limits=httpx.Limits(
            max_connections=None, max_keepalive_connections=32)) as client:
        snapshots.append(await metrics.scrape(client, url, model))
        async def monitor():
            while True:
                await asyncio.sleep(1)
                snapshots.append(await metrics.scrape(client, url, model))
        observer = asyncio.create_task(monitor())
        try:
            with (out/"requests.jsonl").open("x", encoding="utf-8") as raw:
                async def submit(item, due):
                    row = await request(client, base, model, item, origin, due, timeout, ignore_eos)
                    rows.append(row)
                    raw.write(json.dumps(row, ensure_ascii=False) + "\n")
                    raw.flush()

                async def phase(items, parallel):
                    if not items:
                        return
                    if rate is not None:
                        async with asyncio.TaskGroup() as tasks:
                            epoch = time.perf_counter()
                            for i, item in enumerate(items):
                                due = epoch + i/rate
                                await asyncio.sleep(max(0, due-time.perf_counter()))
                                tasks.create_task(submit(item, due-origin))
                    else:
                        iterator = iter(items)
                        async def worker():
                            for item in iterator:
                                await submit(item, None)
                        async with asyncio.TaskGroup() as tasks:
                            for _ in range(min(len(items), parallel)):
                                tasks.create_task(worker())
                # One seed per group is measured, then every follower sees a completed seed.
                await phase(warm, 1)
                await phase(follow, concurrency)
        finally:
            observer.cancel()
            await asyncio.gather(observer, return_exceptions=True)
        snapshots.append(await metrics.scrape(client, url, model))
    seconds = max(r["done_s"] for r in rows) - min(r["sent_s"] for r in rows)
    summary = aggregate(rows, seconds, limits)
    summary.update(start_unix_s=start_wall, model=model, trace_sha256=digest.hexdigest(),
                   target_arrival_rps=rate, concurrency=None if rate else concurrency,
                   slo_ms=limits, ignore_eos=ignore_eos,
                   failed_seeds=sum(not r["success"] for r in rows if r["warmup"]),
                   by_category={k: aggregate([r for r in rows if r["category"] == k],
                                             seconds, limits)
                                for k in sorted({r["category"] for r in rows})})
    with (out/"requests.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    met = dict(snapshots=snapshots, **metrics.deltas(snapshots))
    summary["prefix_hit_ratio"] = met["prefix_hit_ratio"]
    groups = {}
    for group in sorted({r["group"] for r in rows if r["group"] is not None}):
        members = [r for r in rows if r["group"] == group]
        followers = [r for r in members if not r["warmup"]]
        observed = [r["cached_tokens"] for r in followers
                    if r["success"] and r["cached_tokens"] is not None]
        groups[group] = dict(seed_success=all(r["success"] for r in members if r["warmup"]),
                             followers=len(followers), observed_followers=len(observed),
                             followers_with_hits=sum(v > 0 for v in observed),
                             observed_follower_cached_tokens=sum(observed) if observed else None)
    summary["cache_groups"] = groups
    for file, data in (("metrics.json", met), ("summary.json", summary)):
        (out/file).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
