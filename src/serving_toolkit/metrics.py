"""Keep per-engine counter identities across scrapes. Missing evidence stays null."""

import math
import time

import httpx
from prometheus_client.parser import text_string_to_metric_families


HITS = "vllm:prefix_cache_hits_total"
QUERIES = "vllm:prefix_cache_queries_total"
SAMPLES = {
    HITS, QUERIES, "vllm:num_preemptions_total", "vllm:kv_block_lifetime_seconds_count",
    "vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting",
    "vllm:prompt_tokens_total", "vllm:generation_tokens_total",
}


def extract(text, model):
    rows = []
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if sample.name not in SAMPLES or not math.isfinite(sample.value):
                continue
            if sample.labels.get("model_name", model) != model:
                continue
            rows.append(dict(name=sample.name, labels=sample.labels, value=sample.value))
    return rows


async def scrape(session, url, model):
    stamp = time.time()
    try:
        resp = await session.get(url, timeout=3)
        resp.raise_for_status()
        return dict(unix_s=stamp, samples=extract(resp.text, model), error=None)
    except (ValueError, httpx.HTTPError, UnicodeError) as exc:
        return dict(unix_s=stamp, samples=[], error=f"{type(exc).__name__}: {exc}")


def deltas(snapshots):
    """A missing series, new series or observed reset invalidates its window."""
    def values(snap, name):
        return {tuple(sorted(r["labels"].items())): r["value"]
                for r in snap["samples"] if r["name"] == name}

    result = {}
    for name in sorted(SAMPLES):
        if not name.endswith(("_total", "_count")):
            continue
        seq = [values(snap, name) for snap in snapshots]
        valid = len(seq) >= 2 and bool(seq[0]) and all(
            a.keys() == b.keys() and all(b[k] >= a[k] for k in a)
            for a, b in zip(seq, seq[1:])
        )
        result[name] = sum(seq[-1].values()) - sum(seq[0].values()) if valid else None
    hits, queries = result[HITS], result[QUERIES]
    ratio = hits / queries if queries and hits is not None and 0 <= hits <= queries else None
    return dict(counter_delta=result, prefix_hit_ratio=ratio)
