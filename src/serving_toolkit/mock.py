"""Loopback protocol fixture. Its counters and latency have no hardware meaning."""
import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        if self.path == "/metrics":
            with self.server.lock:
                text = "".join(
                    f"{k} {v}\n" for k, v in self.server.counters.items()
                )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(text.encode())
        else:
            self.send_response(200 if self.path in ("/health", "/v1/models") else 404)
            self.end_headers()
            self.wfile.write(b'{"data":[{"id":"mock"}]}')

    def do_POST(self):
        if self.path != "/v1/completions":
            self.send_error(404)
            return
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = data["prompt"]
        n = data["max_tokens"]
        with self.server.lock:
            # A deliberately simple block cache solely to exercise counter deltas.
            hits = 0
            import hashlib
            chain = b""
            for i in range(0, len(prompt) - 15, 16):
                block = prompt[i:i + 16]
                chain = hashlib.sha256(chain + json.dumps(block).encode()).digest()
                hits += 16 * (chain in self.server.blocks)
                self.server.blocks.add(chain)
            self.server.counters["vllm:prefix_cache_queries_total"] += len(prompt)
            self.server.counters["vllm:prefix_cache_hits_total"] += hits
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        def emit(obj):
            self.wfile.write(("data: " + json.dumps(obj) + "\n\n").encode())
            self.wfile.flush()
        emit({"choices": [{"text": "", "finish_reason": None}]})
        # Deliberately coalesce multiple tokens into one SSE event.
        for i in range(0, n, 3):
            time.sleep(0.001)
            emit({"choices": [{"text": " a" * min(3, n-i), "finish_reason": None}]})
        emit({"choices": [{"text": "", "finish_reason": "length"}]})
        emit({"choices": [], "usage": {"prompt_tokens": len(prompt), "completion_tokens": n,
                                      "prompt_tokens_details": {"cached_tokens": hits}}})
        self.wfile.write(b"data: [DONE]\n\n")


@contextmanager
def mock_server():
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.lock = threading.Lock()
        server.blocks = set()
        server.counters = dict.fromkeys(
            ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_queries_total"), 0
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()
