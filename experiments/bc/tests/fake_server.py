"""Local OpenAI-compatible stub used to exercise the live HTTP path offline.

It answers /v1/chat/completions, returns usage and finish_reason, and fails the
first request with HTTP 429 so the client's backoff path is executed.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_state = {"calls": 0}
_lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        with _lock:
            _state["calls"] += 1
            call = _state["calls"]
        if call == 1:
            payload = json.dumps({"error": {"message": "rate limited"}}).encode()
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        user = next((m["content"] for m in body.get("messages", []) if m["role"] == "user"), "")
        max_tokens = int(body.get("max_tokens") or 64)
        if "FINAL" in user:
            content = "Reasoning briefly.\nFINAL: B"
        else:
            content = "Reasoning briefly.\nFINAL: 42"
        usage = {"prompt_tokens": max(5, len(user) // 4), "completion_tokens": min(max_tokens, 20),
                 "total_tokens": max(5, len(user) // 4) + 20}
        payload = json.dumps({
            "id": f"chatcmpl-{call}", "object": "chat.completion", "created": 0,
            "model": body.get("model", "stub"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
            "usage": usage,
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", 8765), Handler)
    print("stub listening on http://127.0.0.1:8765/v1")
    srv.serve_forever()
