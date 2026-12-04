"""Select only comparable complete repeated runs using a published decision rule."""
import math
from statistics import median


def validate_slo(slo):
    allowed = {"ttft_ms", "tpot_ms", "e2e_ms", "min_success", "max_error_rate"}
    if set(slo) - allowed:
        raise ValueError("unknown SLO field")
    if type(slo.get("min_success")) is not int or slo["min_success"] < 1:
        raise ValueError("min_success must be a positive integer")
    if not isinstance(slo.get("max_error_rate"), (int, float)) or not 0 <= slo["max_error_rate"] <= 1:
        raise ValueError("max_error_rate must be a fraction between 0 and 1")
    for field in ("ttft_ms", "tpot_ms", "e2e_ms"):
        if field in slo and not (type(slo[field]) in (float, int) and math.isfinite(slo[field]) and slo[field] >= 0):
            raise ValueError(f"{field} must be a finite nonnegative latency")


def choose(candidates, slo, rounds, objective="goodput_rps"):
    validate_slo(slo)
    if objective not in {"goodput_rps", "output_tok_s"}:
        raise ValueError("unsupported objective")
    verdicts = {}
    for profile, samples in candidates.items():
        reasons = []
        if len(samples) != rounds:
            reasons.append("incomplete rounds")
        for sample in samples:
            reasons.extend(sample.get("evidence_issues", []))
            if sample["success"] < slo["min_success"]:
                reasons.append("insufficient successes")
            if sample["error_rate"] > slo["max_error_rate"]:
                reasons.append("error rate")
            for key in ("ttft_ms", "tpot_ms", "e2e_ms"):
                if key not in slo:
                    continue
                if key == "tpot_ms" and sample.get("single_token_workload"):
                    continue
                p95 = sample[key]["p95"]
                if p95 is None or not math.isfinite(p95) or p95 > slo[key]:
                    reasons.append(key + " p95")
            if not isinstance(sample.get(objective), (int, float)) or not math.isfinite(sample[objective]):
                reasons.append("missing objective")
        score = median(s[objective] for s in samples) if samples and not reasons else None
        verdicts[profile] = {"eligible": score is not None, "median_score": score,
                             "reasons": sorted(set(reasons))}
    eligible = [p for p, row in verdicts.items() if row["eligible"]]
    eligible.sort(key=lambda p: (-verdicts[p]["median_score"], p))
    return {"winner": eligible[0] if eligible else None, "objective": objective,
            "candidates": verdicts}
