# LLM Serving Tuning Toolkit

Compare vLLM deployment settings under the same request trace and find the configuration with the highest throughput that meets your latency and error budgets. The toolkit starts the service, sends streaming requests, and keeps the per-request measurements behind each recommendation. Separate regression checks compare token IDs across engines serving the same weights and task accuracy across model revisions.

## Installation

Use Python 3.11 or newer. From the repository root, install the CLI and report dependencies in your Python environment.

```sh
python -m pip install -e ".[plots]"
```

The built-in HTTP fixture runs without a model or GPU. For GPU deployments, use a Linux environment with the pinned vLLM build and a local model snapshot. The optional `cpu` extra provides PyTorch and Transformers for the CPU reference server.

## Quick start

Run a closed-loop test against the built-in fixture and generate a report.

```sh
serving-tune run configs/mock.yaml --case closed --out runs/smoke --report runs/smoke-report
```

Open `runs/smoke-report/comparison.md` for the per-profile table and `selection.json` in the same directory for the decision. Individual requests are in `runs/smoke/loopback/closed/round-1/requests.jsonl`. Use a fresh run directory for each invocation.

## Configuration and deployment

A **catalog** defines server profiles. A **suite** selects the profiles, workloads, rounds, seed, and service-level objectives (SLOs). Preview the workload pairing and generated server arguments before starting a GPU job.

```sh
serving-tune plan configs/h20.yaml --profile pcp-tp4 --case prefill-8192x1-concurrency1
serving-tune command configs/deploy-h20.yaml --profile pcp-tp4
```

| Catalog fields | What they control |
| --- | --- |
| `model_path`, `model_revision` | Local weights and their snapshot commit |
| `tensor_parallel_size`, `prefill_context_parallel_size`, `enable_expert_parallel` | Distribution of tensor, prefill and expert work |
| `kv_cache_dtype`, `moe_backend` | KV storage format and requested MoE implementation |
| `max_model_len`, `max_num_batched_tokens`, `max_num_seqs` | Context length and scheduler budgets |
| `gpu_memory_utilization`, `enable_prefix_caching`, `enable_chunked_prefill` | GPU memory reservation, prefix reuse and prefill scheduling |

GPU runs validate the configuration, start a loopback server on the allocated devices, check that the requested model is ready and stop the process group on exit. See the [deployment and benchmarking guide](docs/benchmarking.md) for the supported vLLM revision and a single-GPU example.

## Benchmarking

Choose `concurrency` for a fixed number of in-flight requests or `rate` for evenly spaced arrivals in requests per second. The supplied workloads cover long-input prefill with one output token, sustained decode, mixed long and short requests, and grouped requests with shared prefixes. Each round warms the engine separately and uses a seeded trace for measurement.

| Metric | Definition |
| --- | --- |
| TTFT | Time from request submission to the first nonempty generated content, including reasoning text |
| TPOT | Time between first and last generated content divided by actual output tokens minus one. Undefined for one output token |
| E2E | Time from submission to stream completion |
| Completed QPS | Successful requests divided by the time from first submission to last completion |
| Input and output throughput | Server-reported tokens from successful requests divided by the same window |
| Goodput | Successful requests meeting all applicable per-request latency limits per second |

The output includes mean, P50, P95 and P99 latencies, error rate, scheduled and observed send rates, and Prometheus samples. Output token counts come from the service's usage fields.

## Configuration tuning

For each workload, the selector checks every round against the minimum success count, maximum error rate and P95 latency limits. It ranks eligible profiles by median Goodput or output token throughput. When no profile qualifies, `selection.json` records a null winner and the reason for each rejection. Re-score an existing run without sending more requests.

```sh
serving-tune report runs/smoke --objective output_tok_s --out runs/rescored
```

## Architecture

```text
YAML suite + deployment catalog
  → validate and select profile/workload pairs
  → start service → warm up → send streaming requests
  → request records + Prometheus snapshots
  → per-round statistics → SLO-based selection
```

| Directory | Contents |
| --- | --- |
| `configs/` | Deployment catalogs, benchmark suites and latency budgets |
| `src/serving_toolkit/` | Deployment, asyncio load generation, reporting and regression checks |
| `scripts/` | Source-checkout entry point and vLLM benchmark comparison utilities |
| `tests/` | Configuration, streaming, regression and report tests |
| `docs/` | [Benchmark implementation](docs/benchmarking.md) and [model regression workflows](docs/regression.md) |

## Testing

```sh
python -m pip install -e ".[test]"
python -m pytest -q
```

## License

[Apache License 2.0](LICENSE).
