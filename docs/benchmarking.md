# Deployment and benchmarking

## From YAML to a running server

`runner.read_suite` resolves the suite's `catalog` relative to the suite file. In the catalog, `deployment.profiles` overlays each profile onto `defaults`. `deployment.validate` checks allowed keys, types, scheduler budgets and parallelism constraints. For example, the supplied PCP comparisons use eager, synchronous FlashMLA with prefix caching disabled. The cache sweeps use PCP size 1. `runner.pairs` restricts each workload to its listed profiles and applies the CLI's case and profile filters. [H20 catalog](../configs/deploy-h20.yaml) · [Workload suite](../configs/h20.yaml)

`deployment.command` maps `model_revision` to `--revision`, turns supported underscore-separated keys into hyphenated flags, emits positive or negative boolean flags, and serializes nested options as JSON. The GPU launcher requires a build traceable to vLLM commit `4c0aa43564ef793d872550840cb6ae8990151594`. At startup it checks the generated flags against the installed CLI's `serve --help=all`. [Deployment implementation](../src/serving_toolkit/deployment.py) · [Offline source audit](../scripts/audit_vllm.py)

For a single-GPU smoke run, set `MODEL_PATH` to a local Hugging Face `snapshots/<sha>` directory or a checked-out model repository, and `MODEL_REV` to its full 40-character commit. Set `GPU_INDEX` to an idle, allocated physical GPU index on a Linux host.

```sh
serving-tune run configs/small-vllm.yaml --profile small --case smoke \
  --model-path "$MODEL_PATH" --revision "$MODEL_REV" --gpus "$GPU_INDEX" \
  --out runs/small
```

`deployment.managed_server` checks the checkpoint, free memory and GPU processes, applies the selected device UUIDs, and launches vLLM in a new process group. A successful health check and a matching model ID in `/v1/models` release the workload. On exit, it stops the group and extracts the observed Attention, Linear and MoE implementations from the server log. The run directory includes the launch arguments, server log and `backends.json`. An unavailable layer report yields `UNKNOWN`.

To keep the service running for another client, use `serving-tune serve` with the deployment catalog and the same profile, snapshot, revision, GPU allocation and a new output directory. The command prints the base URL when ready. Use Ctrl+C to stop it.

To exercise an existing OpenAI-compatible service from Python, pass its base URL, served model ID, request trace and output directory to `await bench.run(base_url, model, trace, out_dir, concurrency=4)`. Each trace item needs a unique `id`, a `prompt` or chat `messages`, and `max_tokens`. The endpoint must support streaming with `stream_options.include_usage`.

## Workload and request scheduling

`workloads.make_trace` builds arrays of token IDs from the selected tokenizer's ordinary vocabulary. The seed determines each request's IDs, length and group. Prefill fixes the output cap at one token. Decode records the actual output length and finish reason. The mixed workload interleaves one 12K-token input with four 2K-token inputs. Here K means 1,024 tokens. [Workload generator](../src/serving_toolkit/workloads.py)

The shared-prefix trace contains 100 requests. Four groups of five long requests share 8K tokens within each group. Eight groups of ten short requests share 512 tokens within each group. Each group receives a fresh suffix per request. The first request in each group seeds the cache and counts toward the measured window. All 12 seed requests finish before any followers start. The separate engine warmup uses a different seed.

`bench.run` schedules each phase with an asyncio task group. In closed-loop mode, each worker awaits a complete response before taking another request. In open-loop mode, deadlines are relative to the phase start and spaced at `1 / rate` seconds. Submissions can overlap even if previous responses are slow. Compare `target_arrival_rps` with `actual_send_rps`, computed from the intervals between HTTP request-header sends, and `request_rps`, which includes time spent draining outstanding requests. [Streaming client](../src/serving_toolkit/bench.py)

## Streaming and cache measurements

`bench.request` timestamps submission, first content, last content and completion with a monotonic clock. The first nonempty `text`, `delta.content`, `delta.reasoning` or `delta.reasoning_content` starts the generation interval. Role-only events, empty strings and usage updates carry no generation timestamp. Usage supplies the actual input and output token counts. An SSE event may contain several tokens, so the first-to-last interval measures what the client observed. An incomplete stream, missing usage, timeout or HTTP error yields a failed request record.

`metrics.scrape` reads `/metrics` before, during and after the request phase, preserving labels and scrape errors. `metrics.deltas` validates each counter series across the observed window. A cache hit ratio requires valid hit and query increments and a positive query increment. A missing series or observed reset leaves the affected delta null. With a shared-prefix workload, per-request `cached_tokens` can also establish whether followers hit in each group. Queue depth, running requests and cache usage are sampled gauges. [Metrics implementation](../src/serving_toolkit/metrics.py)

## Comparing profiles

`report.generate` checks that each workload has a common trace digest, reloads request records, and applies the selected latency budgets to each successful request. `selection.choose` checks P95 latency, error rate and successful sample count in every required round before ranking the median score. Single-token workloads skip the TPOT limit. For H20 profiles, eligibility additionally requires three or more rounds and evidence of the requested runtime backend. The shared-cache comparison requires a positive hit ratio and observed hits among followers in every group when caching is enabled.

Use `--screen` for a short preliminary run. Its rounds are ineligible for recommendation. To run several compatible vLLM pairs sequentially, select a profile or case pattern and pass `--all`. For offline comparisons, `serving-tune report` accepts an `--slo` YAML override and an `--objective` of `goodput_rps` or `output_tok_s`. [Example SLO](../configs/interactive-slo.yaml) · [Selection rule](../src/serving_toolkit/selection.py)
