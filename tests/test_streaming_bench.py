import asyncio
import json
import time
from collections import Counter

import httpx
import pytest

from serving_toolkit.bench import aggregate, distribution, request, run
from serving_toolkit.metrics import HITS, QUERIES, deltas, extract
from serving_toolkit.workloads import make_trace


class Fragments(httpx.AsyncByteStream):
    def __init__(self, wire):
        self.wire = wire

    async def __aiter__(self):
        for i in range(0, len(self.wire), 3):
            yield self.wire[i:i+3]


def sse(objects, done=True):
    data = ": ping\r\n\r\n" + "".join(
        "data: " + json.dumps(o, ensure_ascii=False) + "\r\n\r\n" for o in objects)
    data += "data: [DONE]\r\n\r\n" if done else ""
    return httpx.Response(200, stream=Fragments(data.encode()))


def single(objects=(), done=True, status=200, stall=False, prompt=None):
    async def get_row():
        async def handler(req):
            if stall:
                await asyncio.sleep(.1)
            return sse(objects, done) if status == 200 else httpx.Response(status)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as session:
            return await request(session, "http://test/v1", "x", {
                "id": "test", **({"messages": []} if prompt is None else {"prompt": prompt}),
                "max_tokens": 10,
            }, time.perf_counter(), None, .01 if stall else 2, False)
    return asyncio.run(get_row())


def delta(**fields):
    return {"choices": [{"delta": fields}]}


def test_stream_timing_and_counts():
    end = {"choices": [{"delta": {}, "finish_reason": "stop"}],
           "usage": {"prompt_tokens": 4, "completion_tokens": 7}}
    row = single([delta(role="assistant"), delta(content=""), delta(reasoning_content="算"),
                  delta(content=" "), end])
    assert row["success"] and row["content_events"] == 2
    assert row["input_tokens"] == 4 and row["output_tokens"] == 7
    assert row["sent_s"] <= row["first_content_s"] <= row["last_content_s"] <= row["done_s"]
    assert row["tpot_ms"] == pytest.approx((row["last_content_s"]-row["first_content_s"])*1000/6)


@pytest.mark.parametrize(("objects", "done", "message"), [
    ([delta(content="x")], False, "missing DONE"),
    ([delta(content="x"), {"choices": [{"finish_reason": "stop"}]}], True, "token usage"),
    ([delta(role="assistant"), {"choices": [{"finish_reason": "stop"}],
                                "usage": {"prompt_tokens": 2, "completion_tokens": 1}}],
     True, "no timed generation"),
    ([{"error": {"message": "failed"}}], True, "stream error"),
])
def test_protocol_errors(objects, done, message):
    row = single(objects, done)
    assert not row["success"] and message in row["error"]
    assert row["status"] == 200 and row["done_s"] >= row["sent_s"]


def test_http_and_timeout():
    assert single(status=503)["status"] == 503
    assert single(stall=True)["timeout"]


def test_prompt_id_length_mismatch_is_disqualified():
    obj = {"choices": [{"text": "word", "finish_reason": "length"}],
           "usage": {"prompt_tokens": 2, "completion_tokens": 1}}
    row = single([obj], prompt=[2,3,4])
    assert not row["success"] and row["input_tokens"] == 2
    assert "submitted ID count=3" in row["error"]
    assert single([obj], prompt="some text")["success"]


def test_workloads():
    shared = make_trace("shared", safe_ids=range(20), seed=6)
    assert len(shared) == 100 and all(r["warmup"] for r in shared[:12])
    assert not any(r["warmup"] for r in shared[12:])
    prefixes, hits, total = {}, 0, 0
    for r in shared:
        n = 8192 if r["category"] == "long" else 512
        assert len(r["prompt"]) == (12288 if n == 8192 else 2048)
        prefix = r["prompt"][:n]
        if r["warmup"]:
            prefixes[r["group"]] = prefix
        else:
            assert prefix == prefixes[r["group"]]
            hits += n
        total += len(r["prompt"])
    assert hits/total == .41
    mixed = make_trace("mixed", count=10, safe_ids=[0, 1])
    assert Counter(r["category"] for r in mixed) == {"long": 2, "short": 8}
    for kind, n, output in (("prefill", 32768, 1), ("decode", 4096, 512)):
        args = dict(count=2, safe_ids=[100, 101], input_tokens=n, output_tokens=output)
        rows = make_trace(kind, **args)
        assert all(len(r["prompt"])==n and r["max_tokens"]==output for r in rows)
        assert rows == make_trace(kind, **args)


def test_aggregate_and_goodput():
    base = dict(success=True, wire_send_s=0, input_tokens=8, output_tokens=1,
                tpot_ms=None, ttft_ms=2, e2e_ms=3)
    rows = [base, dict(base, success=False, wire_send_s=1)]
    summary = aggregate(rows, 2, {"ttft_ms": 2})
    assert summary["request_rps"] == summary["goodput_rps"] == .5
    assert summary["output_tok_s"] == .5 and summary["actual_send_rps"] == 1
    assert aggregate(rows, 2, {"tpot_ms": 3})["goodput_rps"] == 0
    assert aggregate([base]*9+[rows[1]], 2, {})["error_rate"] == 0.1
    assert distribution([None, 0, 100]) == {"n": 2, "mean": 50, "p50": 50, "p95": 95, "p99": 99}


def test_counter_resets_and_labels():
    def snapshot(a, b):
        txt = (f'{HITS}{{model_name="x",engine="0"}} {a}\n'
               f'{HITS}{{model_name="x",engine="1"}} {b}\n'
               f'{QUERIES}{{model_name="x"}} {2*(a+b)}\n'
               f'{HITS}{{model_name="other"}} 1000\n')
        return {"samples": extract(txt, "x")}
    s = snapshot(2, 5)
    assert deltas([s, snapshot(3, 7)])["prefix_hit_ratio"] == .5
    assert deltas([s, snapshot(1, 9)])["prefix_hit_ratio"] is None
    assert deltas([s, s])["prefix_hit_ratio"] is None


def test_invalid_modes(tmp_path):
    with pytest.raises(ValueError, match="open-loop"):
        asyncio.run(run("http://unused", "x", [{"id":"x"}], tmp_path, concurrency=2, rate=1))


@pytest.mark.parametrize("rate", [None, 100])
def test_dispatch_mode_seed_barrier_and_raw_records(monkeypatch, tmp_path, rate):
    completed = set()
    active = 0
    peak = 0
    followers_ready = asyncio.Event()
    async def handler(req):
        nonlocal active, peak
        if req.method == "GET":
            return httpx.Response(200, text="")
        name = req.headers["x-request-id"]
        if name.startswith("f"):
            assert {"s0","s1"} <= completed
        active += 1
        peak = max(peak, active)
        if name.startswith("f"):
            if active == (4 if rate else 2):
                followers_ready.set()
            await asyncio.wait_for(followers_ready.wait(), timeout=2)
        active -= 1
        completed.add(name)
        return sse([{"choices":[{"text":"two tokens","finish_reason":"length"}],
                     "usage":{"prompt_tokens":4, "completion_tokens":2,
                              "prompt_tokens_details":{"cached_tokens":2}}}])
    real_client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw:
                        real_client(transport=httpx.MockTransport(handler), **kw))
    rows = [dict(id=name, group="g", warmup=name.startswith("s"), prompt=[1]*4, max_tokens=2)
            for name in ["s0","s1","f0","f1","f2","f3"]]
    summary = asyncio.run(run("http://test", "x", rows, tmp_path,
                              concurrency=1 if rate else 2, rate=rate))
    assert peak > 2 if rate else peak==2
    assert summary["total"] == summary["success"] == 6
    assert summary["cache_groups"]["g"]["followers_with_hits"] == 4
    logs = [json.loads(line) for line in (tmp_path/"requests.jsonl").read_text().splitlines()]
    assert all(r["scheduled_s"] is not None for r in logs) if rate else all(
        r["scheduled_s"] is None for r in logs)
    with pytest.raises(FileExistsError):
        asyncio.run(run("http://test", "x", rows, tmp_path))
