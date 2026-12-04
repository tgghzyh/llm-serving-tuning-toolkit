# Model regression tests

## Compare engines serving the same weights

Use two services that expose `/v1/completions` with `return_token_ids` support. Set the URL variables to service roots, the model variables to their served model IDs, and `WEIGHTS_ID` to a verified identifier for the shared weights and tokenizer.

```sh
python -m serving_toolkit.regression capture --url "$BASE_URL" --model "$BASE_MODEL" \
  --weights-id "$WEIGHTS_ID" --out runs/base.json
python -m serving_toolkit.regression capture --url "$CANDIDATE_URL" --model "$CANDIDATE_MODEL" \
  --weights-id "$WEIGHTS_ID" --out runs/candidate.json
python -m serving_toolkit.regression compare runs/base.json runs/candidate.json \
  --atol 0.0001 --out runs/comparison.json
```

`regression.capture` runs 32 fixed prompts at temperature zero with up to 64 output tokens each. Use `--no-logprobs` for an endpoint that cannot return token log probabilities. `regression.compare` checks the prompt trace, weight ID, generated IDs and finish reasons. It compares available log probabilities along the matching token prefix with the specified absolute tolerance. The comparison records the first divergent token position and returns a nonzero exit code when a case needs review. [Capture and comparison code](../src/serving_toolkit/regression.py)

For a local CPU check with the `cpu` extra installed, `python -m serving_toolkit.regression cpu-check --model-path "$MODEL_PATH" --out runs/cpu-check` compares Transformers greedy generation against the incremental CPU server on the same snapshot.

## Compare model revisions

Use distinct immutable weight identifiers for the two models. Download the three pinned dataset files once and build a shared evaluation suite.

```sh
python -m serving_toolkit.evaluation data/regression
python -m serving_toolkit.regression prepare --data-dir data/regression --out runs/suite.json
```

`evaluation.prepare` checks the files against SHA-256 digests and draws a deterministic sample. `evaluation.grade` sends the prompts to `/v1/chat/completions` at temperature zero with a 512-token output cap. It scores the final response text and keeps failed requests in each task's denominator.

| Task | Cases | Scoring rule |
| --- | ---: | --- |
| Arithmetic | 70 | Exact numeric value from the final answer. [GSM8K](https://github.com/openai/grade-school-math) |
| Code reasoning | 65 | Predicted Python literal has the expected top-level type and value. [CRUXEval](https://github.com/facebookresearch/cruxeval) |
| Long-context QA | 65 | Answer matches a reference span after normalization. Each input contains the supporting paragraph and 24 distractors. [SQuAD 1.1](https://rajpurkar.github.io/SQuAD-explorer/) |

The downloader retrieves each dataset from its upstream repository. See the [GSM8K license](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/LICENSE), [CRUXEval license](https://github.com/facebookresearch/cruxeval/blob/190faf16d175b5847b0af05d937872b1fb395942/LICENSE) and [SQuAD dataset card](https://huggingface.co/datasets/rajpurkar/squad) for their respective terms.

```sh
python -m serving_toolkit.regression grade --url "$BASE_URL" --model "$BASE_MODEL" \
  --weights-id "$BASE_REV" --suite runs/suite.json --out runs/version-a.json
python -m serving_toolkit.regression grade --url "$CANDIDATE_URL" --model "$CANDIDATE_MODEL" \
  --weights-id "$CANDIDATE_REV" --suite runs/suite.json --out runs/version-b.json
python -m serving_toolkit.regression paired runs/version-a.json runs/version-b.json --out runs/paired
```

`evaluation.paired` verifies suite identity and reports per-task accuracy changes and IDs of cases that switched correctness. It samples ten cases per task for blind review. Give the reviewer `review-blind.json` and the matching prompts from `suite.json`. Keep the A/B mapping in `review-key.json` separate until scoring is complete. [Dataset revisions, sampling and scoring](../src/serving_toolkit/evaluation.py)
