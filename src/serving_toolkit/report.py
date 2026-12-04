"""Recompute scores from request records when a user changes latency constraints."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import median

import yaml

from .bench import aggregate
from .runner import save
from .selection import choose


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def generate(root, destination, objective="goodput_rps", override=None):
    root, dest = Path(root), Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    manifest = load(root/"manifest.json")
    slo = dict(manifest["slo"])
    if override:
        changes = yaml.safe_load(Path(override).read_text(encoding="utf-8-sig"))
        if not changes.keys() <= slo.keys():
            raise ValueError("unknown SLO field")
        slo.update(changes)
    groups = defaultdict(dict)
    hashes = defaultdict(set)
    records = []
    for profile, case in manifest["jobs"]:
        groups[case][profile] = []
    for entry in manifest["runs"]:
        profile, case = entry["profile"], entry["case"]
        path = root / entry["path"]
        if not (path/"summary.json").is_file():
            continue
        summary = load(path/"summary.json")
        rows = [json.loads(line) for line in (path/"requests.jsonl").read_text(encoding="utf-8").splitlines()]
        limits = {k: v for k, v in slo.items() if k.endswith("_ms")}
        one_token = manifest["cases"][case].get("output_tokens") == 1
        if one_token:
            limits.pop("tpot_ms", None)
        stats = aggregate(rows, summary["seconds"], limits)
        stats["single_token_workload"] = one_token
        followers = [r for r in rows if r.get("group") and not r.get("warmup")]
        seeded_groups = {r["group"] for r in rows if r.get("group") and r.get("warmup")}
        reused_groups = {r["group"] for r in followers if r["success"] and (r.get("cached_tokens") or 0) > 0}
        issues = []
        settings = manifest["profiles"][profile]
        if manifest.get("screening"):
            issues.append("screening only")
        if manifest["engine"] == "vllm" and settings.get("hardware") == "h20":
            if manifest["rounds"] < 3:
                issues.append("fewer than three formal GPU rounds")
            evidence = load(path/"backends.json") if (path/"backends.json").exists() else {}
            if any(evidence.get(k, {}).get("status") != "OBSERVED" for k in ("linear","attention","moe")):
                issues.append("missing runtime backend evidence")
            actual = " ".join(x["backend"].lower() for x in evidence.get("moe", {}).get("rows", []))
            if settings.get("moe_backend") and settings["moe_backend"] not in actual:
                issues.append("requested MoE backend unconfirmed")
            if profile in {"decode-marlin", "decode-humming"}:
                relevant = [x["backend"].lower() for x in evidence.get("moe", {}).get("rows", [])
                            if settings["moe_backend"] in x["backend"].lower()]
                activation = r"a=(bf16|bfloat16)\b" if profile == "decode-marlin" else r"a=(fp8|float8)"
                if not relevant or not all("w=mxfp4" in label and re.search(activation, label)
                                           for label in relevant):
                    issues.append("MXFP4 weight or activation precision unconfirmed")
            if settings["enable_prefix_caching"] and manifest["cases"][case]["kind"] == "shared":
                if not summary["prefix_hit_ratio"] or summary.get("failed_seeds"):
                    issues.append("shared-prefix reuse unconfirmed")
                if not seeded_groups or reused_groups != seeded_groups:
                    issues.append("missing per-group follower hit evidence")
        stats["evidence_issues"] = issues
        groups[case][profile].append(stats)
        hashes[case].add(summary["trace_sha256"])
        row = {"profile": profile, "case": case, "round": entry["round"],
               "success": stats["success"], "total": stats["total"],
               "target_rps": summary["target_arrival_rps"], "send_rps": summary["actual_send_rps"],
               "completed_rps": stats["request_rps"], "goodput_rps": stats["goodput_rps"],
               "input_tok_s": stats["input_tok_s"], "output_tok_s": stats["output_tok_s"],
               "prefix_hit_ratio": summary["prefix_hit_ratio"], "startup_s": entry["startup_seconds"]}
        telemetry = load(path/"metrics.json")
        row["preemptions"] = telemetry["counter_delta"].get("vllm:num_preemptions_total")
        row["sampled_block_lifetime_events"] = telemetry["counter_delta"].get("vllm:kv_block_lifetime_seconds_count")
        row["observed_reuse_groups"] = len(reused_groups) if seeded_groups else None
        gauges = [obs for snap in telemetry["snapshots"] for obs in snap["samples"]]
        for key in ("kv_cache_usage_perc", "num_requests_waiting", "num_requests_running"):
            row[key+"_peak_sample"] = max((g["value"] for g in gauges if g["name"] == "vllm:"+key),
                                          default=None)
        gpu_file = path/"gpu-samples.jsonl"
        memory = []
        if gpu_file.exists():
            with gpu_file.open(encoding="utf-8") as samples:
                for line in samples:
                    memory.extend(g["used_mib"] for g in json.loads(line)["gpus"] if g["used_mib"] is not None)
        row["max_single_gpu_used_mib_sample"] = max(memory, default=None)
        for key in ("ttft_ms", "tpot_ms", "e2e_ms"):
            row[key+"_p95"] = stats[key]["p95"]
        for category, percentile in (("long","p50"), ("short","p95"), ("short","p99")):
            row[f"{category}_ttft_ms_{percentile}"] = summary["by_category"].get(category, {}).get("ttft_ms", {}).get(percentile)
        records.append(row)
    if any(len(seen)>1 for seen in hashes.values()):
        raise ValueError("trace mismatch within comparison")
    decisions = {case: choose(candidates, slo, manifest["rounds"], objective)
                 for case, candidates in groups.items()}
    if not records and any(dest.iterdir()):
        raise ValueError("no measured rounds; select an empty report destination")
    save(dest/"selection.json", dict(engine=manifest["engine"], slo=slo, decisions=decisions))
    if not records:
        return
    with (dest/"comparison.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    lines = ["# Configuration comparison", "", f"Engine `{manifest['engine']}`. "
             "Values are medians across rounds. P95 is calculated within each round. "
             "See comparison.csv for individual rounds.", "",
             "|Workload|Profile|Successful/total|TTFT P95 (ms)|TPOT P95 (ms)|Output tok/s|Goodput req/s|",
             "|---|---|---:|---:|---:|---:|---:|"]
    def display(xs):
        return f"{median(xs):.2f}" if xs else "—"
    for case, candidates in groups.items():
        for profile, samples in candidates.items():
            points = [r for r in records if r["profile"]==profile and r["case"]==case]
            metrics = [display([r[k] for r in points if r[k] is not None]) for k in (
                "ttft_ms_p95", "tpot_ms_p95", "output_tok_s", "goodput_rps")]
            counts = f"{sum(s['success'] for s in samples)}/{sum(s['total'] for s in samples)}"
            lines.append("|" + "|".join([case, profile, counts, *metrics]) + "|")
    lines += ["", "## Selected profiles", "", f"Profiles meeting the constraints in every round "
              f"are ranked by median `{objective}`. See selection.json for thresholds, scores and exclusions.", ""]
    for case, decision in decisions.items():
        lines.append(f"- {case} — {decision['winner'] or 'No eligible profile'}")
    (dest/"comparison.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    plot(records, dest, manifest["engine"])


def plot(rows, dest, engine):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(dict.fromkeys((r["case"], r["profile"]) for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(10, max(3, len(labels)*0.5)))
    for ax, field, title in zip(axes, ["goodput_rps", "ttft_ms_p95"],
                                ["SLO goodput (requests/s)", "TTFT P95 (ms)"]):
        for i, (case, profile) in enumerate(labels):
            values = [r[field] for r in rows if r["case"]==case and r["profile"]==profile
                      and r[field] is not None]
            if values:
                ax.barh(i, median(values), color="#9dbdc9", height=.55)
                ax.scatter(values, [i]*len(values), s=16, color="#16445c", zorder=3)
        ax.set_yticks(range(len(labels)), [f"{c} / {p}" for c,p in labels] if ax==axes[0] else [])
        ax.set_xlabel(title)
        ax.invert_yaxis()
    fig.suptitle(engine + " | per-round observations and median")
    fig.tight_layout()
    fig.savefig(dest/"rounds.png", dpi=150)
    plt.close(fig)
