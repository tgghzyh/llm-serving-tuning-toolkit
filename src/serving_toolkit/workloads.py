"""Deterministic synthetic requests expressed in the served tokenizer's ID space."""

import random


def make_trace(kind, *, safe_ids, seed=42, count=None, input_tokens=None,
               output_tokens=None):
    pool = tuple(dict.fromkeys(safe_ids))
    if len(pool) < 2 or any(type(t) is not int or t < 0 for t in pool):
        raise ValueError("supply at least two distinct ordinary tokenizer IDs")
    if kind not in ("prefill", "decode", "mixed", "shared"):
        raise ValueError(f"unknown workload {kind}")
    for value in (count, input_tokens, output_tokens):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError("count and lengths must be positive integers")
    if kind == "prefill" and output_tokens not in (None, 1):
        raise ValueError("prefill isolation requires a single output token")
    if kind in ("mixed", "shared") and input_tokens is not None:
        raise ValueError("mixed and shared use fixed category lengths")
    count = count if count is not None else (100 if kind in ("mixed", "shared") else 16)
    if kind == "shared" and count != 100:
        raise ValueError("shared uses 12 seed requests and 88 followers")
    if kind == "mixed" and count % 5:
        raise ValueError("mixed requires a multiple of 5 for the 1:4 ratio")
    rng = random.Random(seed)
    trace = []
    prefixes = {}
    for i in range(count):
        category, group, warmup, prefix = kind, None, False, []
        if kind in ("mixed", "shared"):
            long = i % 5 == 0
            category = "long" if long else "short"
            length = (12 if long else 2) * 1024
            target = output_tokens or 64
            if kind == "shared":
                ordinal = i // 5 if long else (i // 5 * 4 + i % 5 - 1)
                group = f"{category}-{ordinal % (4 if long else 8)}"
                warmup = group not in prefixes
                if warmup:
                    prefixes[group] = rng.choices(pool, k=8192 if long else 512)
                prefix = prefixes[group]
        else:
            length = input_tokens or (8192 if kind == "prefill" else 1024)
            target = output_tokens or (1 if kind == "prefill" else 256)
        prompt = prefix + rng.choices(pool, k=length - len(prefix))
        trace.append(dict(id=f"{kind}-{seed}-{i:04}", prompt=prompt,
                          max_tokens=target, group=group, category=category, warmup=warmup))
    # These are measured cold requests, included in the theoretical hit denominator.
    if kind == "shared":
        trace.sort(key=lambda row: not row["warmup"])
    return trace
