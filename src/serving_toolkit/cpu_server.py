"""Loopback CPU reference endpoint. Optional torch/transformers dependencies."""
import argparse
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class ReferenceModel:
    def __init__(self, path, threads):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        ).cpu().eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.lock = threading.Lock()
        self.completed = 0

    def prompt_ids(self, prompt):
        if isinstance(prompt, str):
            return self.tokenizer.encode(prompt)
        if not isinstance(prompt, list) or any(
            type(i) is not int or not 0 <= i < self.model.config.vocab_size for i in prompt
        ):
            raise ValueError("expected one string or one list of valid prompt token IDs")
        return prompt

    def generate(self, prompt, limit, want_logprobs, ignore_eos):
        # A single admitted CPU decoder keeps queueing visible to the client.
        torch = self.torch
        past = None
        with self.lock, torch.inference_mode():
            input_ids = torch.tensor([prompt])
            generated = []
            emitted = ""
            for step in range(limit):
                prediction = self.model(input_ids=input_ids, past_key_values=past, use_cache=True)
                logits = prediction.logits[0, -1]
                token = int(logits.argmax())
                logprob = float(logits.log_softmax(-1)[token]) if want_logprobs else None
                past = prediction.past_key_values
                generated.append(token)
                ended = token == self.tokenizer.eos_token_id and not ignore_eos
                reason = "stop" if ended else "length" if step + 1 == limit else None
                decoded = self.tokenizer.decode(generated, skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False)
                # Incomplete UTF-8 bytes may decode to a replacement character.
                stable = decoded if reason else decoded.rstrip("\ufffd")
                delta = stable[len(emitted):]
                emitted = stable
                yield token, delta, logprob, reason
                if reason:
                    break
                input_ids = torch.tensor([[token]])
            self.completed += 1


def create_server(model_path, port=8766, threads=1, model_id="TinyStories-1M"):
    engine = ReferenceModel(model_path, threads)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, obj, media_type="application/json"):
            raw = (json.dumps(obj) if media_type == "application/json" else obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"status": "ok"})
            elif self.path == "/v1/models":
                self.reply(200, {"object": "list", "data": [{"object": "model", "id": model_id}]})
            elif self.path == "/metrics":
                self.reply(200, f"cpu_reference_completed_total {engine.completed}\n", "text/plain")
            else:
                self.reply(404, {"error": "unknown endpoint"})

        def do_POST(self):
            if self.path != "/v1/completions":
                self.reply(404, {"error": "use /v1/completions"})
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 2**20:
                    raise ValueError("invalid body size")
                body = json.loads(self.rfile.read(size))
                if body.get("model") != model_id or body.get("temperature", 0) != 0:
                    raise ValueError("use listed model ID and greedy sampling")
                ids = engine.prompt_ids(body["prompt"])
                limit = body.get("max_tokens", 16)
                if type(limit) is not int or not ids or limit < 1 or (
                    len(ids) + limit > engine.model.config.max_position_embeddings
                ):
                    raise ValueError("empty prompt or context limit exceeded")
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                self.reply(400, {"error": str(exc)})
                return
            request_id = "cmpl-" + uuid.uuid4().hex
            want_logs = body.get("logprobs") is not None
            stream = body.get("stream", False)
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

            def event(obj):
                self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
                self.wfile.flush()

            token_ids, logprobs, pieces = [], [], []
            try:
                for token, piece, logprob, reason in engine.generate(
                    ids, limit, want_logs, body.get("ignore_eos", False)
                ):
                    token_ids.append(token)
                    pieces.append(piece)
                    if want_logs:
                        logprobs.append(logprob)
                    if stream:
                        event({"id": request_id, "model": model_id, "choices": [
                            {"index": 0, "text": piece, "finish_reason": reason}]})
                usage = {"prompt_tokens": len(ids), "completion_tokens": len(token_ids),
                         "total_tokens": len(ids) + len(token_ids)}
                if stream:
                    if body.get("stream_options", {}).get("include_usage"):
                        event({"id": request_id, "choices": [], "usage": usage})
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    choice = {"index": 0, "text": "".join(pieces), "finish_reason": reason}
                    if body.get("return_token_ids"):
                        choice["token_ids"] = token_ids
                    if want_logs:
                        choice["logprobs"] = {"token_logprobs": logprobs}
                    self.reply(200, {"id": request_id, "model": model_id,
                                     "choices": [choice], "usage": usage})
            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                return

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-id", default="TinyStories-1M")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    with create_server(args.model_path, args.port, args.threads, args.model_id) as server:
        print(f"CPU reference listening on 127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
