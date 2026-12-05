"""Deterministic public-data sampling, task scoring and paired blind review."""
import argparse
import ast
import json
import random
import re
import string
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen

from .regression import digest, post, save

ROOT = "https://raw.githubusercontent.com/"
SOURCES = {
    "gsm8k.jsonl": (
        "openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
        "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
    "cruxeval.jsonl": (
        "facebookresearch/cruxeval/190faf16d175b5847b0af05d937872b1fb395942/data/cruxeval.jsonl",
        "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96"),
    "squad.json": (
        "rajpurkar/SQuAD-explorer/eee5fdbf62f8613a7812b03419e6b29617b74fd1/dataset/dev-v1.1.json",
        "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9"),
}
SEED = 20261205


def prepare(directory):
    rng = random.Random(SEED)
    raw = {}
    for name, (_, checksum) in SOURCES.items():
        content = (directory / name).read_bytes()
        if digest(content) != checksum:
            raise ValueError("dataset checksum changed: " + name)
        raw[name] = content.decode()
    rows = []
    tasks = [("gsm8k.jsonl", "math", 70), ("cruxeval.jsonl", "code", 65)]
    for filename, task, count in tasks:
        cases = list(map(json.loads, raw[filename].splitlines()))
        for i in sorted(rng.sample(range(len(cases)), count)):
            item = cases[i]
            if task == "math":
                prompt = item["question"] + "\nReply with just the final number."
                answers = [item["answer"].rsplit("####", 1)[1].strip()]
            else:
                prompt = (item["code"] + "\nWhat does f(" + item["input"]
                          + ") return? Reply with only a Python literal.")
                answers = [item["output"]]
            rows.append({"id": f"{task}-{i}", "task": task, "prompt": prompt, "answers": answers})
    articles = json.loads(raw["squad.json"])["data"]
    paragraphs = [para for article in articles for para in article["paragraphs"]]
    for i in sorted(rng.sample(range(len(paragraphs)), 65)):
        para = paragraphs[i]
        qa = rng.choice(para["qas"])
        # Reposition the supporting paragraph randomly among disjoint distractors.
        others = rng.sample([j for j in range(len(paragraphs)) if j != i], 24)
        others.insert(rng.randrange(25), i)
        context = "\n\n".join(paragraphs[j]["context"] for j in others)
        rows.append({"id": "long-" + qa["id"], "task": "long",
                     "prompt": context + "\n\n" + qa["question"] + "\nReply with a short answer span.",
                     "answers": [a["text"] for a in qa["answers"]], "paragraph_indices": others})
    return {"seed": SEED, "sources": SOURCES, "records": rows}


def normalized(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def score(task, answer, gold):
    if task == "math":
        pattern = r"[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?"
        return bool(re.fullmatch(pattern, answer.strip()) and
                    Decimal(answer.strip().replace(",", "")) == Decimal(gold[0].replace(",", "")))
    if task == "code":
        if len(answer) > 16384:
            return False
        try:
            actual = ast.literal_eval(answer.strip())
            expected = ast.literal_eval(gold[0])
            return type(actual) is type(expected) and actual == expected
        except (ValueError, SyntaxError, TypeError, RecursionError):
            return False
    if task == "long":
        return any(normalized(answer) == normalized(a) for a in gold)
    raise ValueError("unknown evaluation task")


def grade(url, model, weights_id, suite):
    """Use the model's chat wrapper; grade final visible content only."""
    records = []
    for case in suite["records"]:
        row = {"id": case["id"], "task": case["task"], "correct": False}
        try:
            data = post(url, "/v1/chat/completions", {
                "model": model, "messages": [{"role": "user", "content": case["prompt"]}],
                "temperature": 0, "max_tokens": 512,
            })
            choice = data["choices"][0]
            row.update(output=choice["message"]["content"], finish_reason=choice["finish_reason"],
                       usage=data.get("usage"), request_id=data.get("id"),)
            if choice["finish_reason"] not in ("stop", "length") or not isinstance(row["output"], str):
                raise ValueError("missing usable final completion")
            row["correct"] = score(case["task"], row["output"], case["answers"])
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            row["error"] = str(exc)
        records.append(row)
    return {"model": model, "weights_id": weights_id, "suite_sha256": digest(
        json.dumps(suite, sort_keys=True).encode()), "temperature": 0, "max_tokens": 512,
        "records": records}


def paired(baseline, candidate, directory):
    for field in ("suite_sha256", "temperature", "max_tokens"):
        if baseline[field] != candidate[field]:
            raise ValueError("different evaluation inputs: " + field)
    if not baseline["weights_id"] or not candidate["weights_id"] or baseline["weights_id"] == candidate["weights_id"]:
        raise ValueError("cross-version comparison requires distinct weight identifiers")
    left, right = baseline["records"], candidate["records"]
    if len(left) != 200 or [(r["id"], r["task"]) for r in left] != [(r["id"], r["task"]) for r in right]:
        raise ValueError("expected identical 200-case traces")
    if len({r["id"] for r in left}) != 200:
        raise ValueError("repeated record IDs")
    rng = random.Random(SEED)
    groups, review, key = {}, [], {}
    for name, expected in [("math", 70), ("code", 65), ("long", 65)]:
        indices = [i for i, r in enumerate(left) if r["task"] == name]
        if len(indices) != expected:
            raise ValueError("unexpected stratum size")
        scores = [sum(bool(rows[i]["correct"]) for i in indices) / expected for rows in (left, right)]
        groups[name] = {"n": expected, "baseline_accuracy": scores[0],
                        "candidate_accuracy": scores[1], "delta": scores[1] - scores[0],
                        "lost_ids": [left[i]["id"] for i in indices if left[i]["correct"] and not right[i]["correct"]],
                        "gained_ids": [left[i]["id"] for i in indices if not left[i]["correct"] and right[i]["correct"]]}
        for i in rng.sample(indices, 10):
            a, b = left[i], right[i]
            swapped = bool(rng.randrange(2))
            if swapped:
                a, b = b, a
            key[a["id"]] = "candidate" if swapped else "baseline"
            review.append({"id": a["id"], "task": name, "A": a.get("output"), "B": b.get("output"),
                           "error_A": a.get("error"), "error_B": b.get("error"),
                           "score_A": None, "score_B": None, "reviewer": None, "rationale": None})
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / "paired.json", {"weights": [baseline["weights_id"], candidate["weights_id"]],
         "suite_sha256": baseline["suite_sha256"], "tasks": groups,
         "errors": [sum("error" in r for r in records) for records in (left, right)],
         "human_status": "NOT_RUN"})
    save(directory / "review-blind.json", review)
    save(directory / "review-key.json", key)


def download(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for name, (source, checksum) in SOURCES.items():
        path = directory / name
        if path.exists():
            if digest(path.read_bytes()) != checksum:
                raise ValueError("unexpected existing file: " + name)
            continue
        with urlopen(ROOT + source, timeout=60) as request:
            raw = request.read(8 * 1024 * 1024)
        if digest(raw) != checksum:
            raise ValueError("invalid download: " + name)
        with path.open("xb") as file:
            file.write(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch three pinned public evaluation datasets (~6 MB)")
    parser.add_argument("data_dir", type=Path)
    download(parser.parse_args().data_dir)
