from __future__ import annotations

import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from generate import generate_text, load_model

MODEL_STATE: dict[str, object] = {"model": None, "tokenizer": None, "device": None}


def ensure_model_loaded() -> None:
    if MODEL_STATE["model"] is not None:
        return
    checkpoint_path = os.getenv("CHECKPOINT_PATH", str(ROOT / "checkpoints" / "gpt_epoch_1.pt"))
    model, tokenizer, device = load_model(checkpoint_path)
    MODEL_STATE["model"] = model
    MODEL_STATE["tokenizer"] = tokenizer
    MODEL_STATE["device"] = device


class ChatHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/":
            html_path = ROOT / "web" / "chat.html"
            content = html_path.read_text(encoding="utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content.encode("utf-8"))))
            self.end_headers()
            self.wfile.write(content.encode("utf-8"))
        elif parsed.path == "/health":
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "ok"}).encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/chat":
            self.send_response(404)
            self.end_headers()
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length).decode("utf-8")
        payload = json.loads(body or "{}")
        prompt = str(payload.get("prompt", "")).strip()

        if not prompt:
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "Prompt is required"}).encode("utf-8"))
            return

        try:
            ensure_model_loaded()
            output = generate_text(
                MODEL_STATE["model"],
                MODEL_STATE["tokenizer"],
                prompt,
                max_new_tokens=int(payload.get("max_new_tokens", 80)),
                temperature=float(payload.get("temperature", 0.6)),
                top_k=int(payload.get("top_k", 30)),
                top_p=float(payload.get("top_p", 0.95)),
                repetition_penalty=float(payload.get("repetition_penalty", 1.05)),
                device=MODEL_STATE["device"],
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"response": output}).encode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": str(exc)}).encode("utf-8"))

    def log_message(self, format: str, *args: object) -> None:  # noqa: A003
        return


def main() -> None:
    port = int(os.getenv("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), ChatHandler)
    print(f"Chat UI available at http://localhost:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
