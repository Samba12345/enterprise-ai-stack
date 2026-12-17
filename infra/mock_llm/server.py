"""HTTP server for deterministic Mock LLM (FastAPI with stdlib fallback)."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from infra.mock_llm.engine import MockLLMEngine

try:
    from fastapi import FastAPI, Header, Request
    from fastapi.responses import JSONResponse, StreamingResponse
except ImportError:
    pass

engine = MockLLMEngine()


def _build_fastapi_app() -> Any:
    from fastapi import FastAPI, Header, Request
    from fastapi.responses import JSONResponse, StreamingResponse

    fastapi_app = FastAPI(title="Enterprise AI Stack Mock LLM", version="0.1.0")

    @fastapi_app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "service": "mock-llm", "faults": dict(engine.faults)}

    @fastapi_app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return engine.list_models()

    @fastapi_app.post("/v1/embeddings")
    async def embeddings(request: Request) -> JSONResponse:
        payload = await request.json()
        result = engine.embed_texts(
            inputs=payload.get("input", ""),
            model=str(payload.get("model") or "mock-embed"),
        )
        return JSONResponse(status_code=200, content=result)

    @fastapi_app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        x_mock_fail: str | None = Header(default=None),
    ) -> Any:
        payload = await request.json()
        headers = dict(request.headers)
        if x_mock_fail is not None:
            headers["x-mock-fail"] = x_mock_fail

        resp = engine.chat_completions(payload, headers=headers)
        if resp.status_code != 200:
            return JSONResponse(status_code=resp.status_code, content=resp.body)

        if payload.get("stream"):
            include_usage = bool((payload.get("stream_options") or {}).get("include_usage"))
            return StreamingResponse(
                engine.stream_chat_events(resp.body, include_usage=include_usage),
                media_type="text/event-stream",
            )
        return JSONResponse(status_code=200, content=resp.body)

    @fastapi_app.get("/admin/fault")
    def get_faults() -> dict[str, Any]:
        return {"faults": dict(engine.faults)}

    @fastapi_app.post("/admin/fault")
    async def set_fault(request: Request) -> dict[str, Any]:
        payload = await request.json()
        model = str(payload.get("model") or "mock-reasoning")
        status_code = int(payload.get("status_code") or 503)
        enabled = bool(payload.get("enabled", True))
        faults = engine.set_fault(model=model, status_code=status_code, enabled=enabled)
        return {"faults": faults}

    @fastapi_app.post("/admin/reset")
    def reset_faults() -> dict[str, Any]:
        engine.reset_faults()
        return {"faults": {}}

    return fastapi_app


try:
    app = _build_fastapi_app()
except ImportError:
    app = None


def create_stdlib_server(host: str = "0.0.0.0", port: int = 8000) -> ThreadingHTTPServer:
    """Zero-dependency HTTP server fallback for running mock-llm without FastAPI."""

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status_code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return dict(json.loads(raw.decode("utf-8")))

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "service": "mock-llm", "faults": dict(engine.faults)})
            elif self.path == "/v1/models":
                self._send_json(200, engine.list_models())
            elif self.path == "/admin/fault":
                self._send_json(200, {"faults": dict(engine.faults)})
            else:
                self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

        def do_POST(self) -> None:  # noqa: N802
            payload = self._read_json()
            if self.path == "/v1/embeddings":
                res = engine.embed_texts(
                    inputs=payload.get("input", ""),
                    model=str(payload.get("model") or "mock-embed"),
                )
                self._send_json(200, res)
            elif self.path == "/v1/chat/completions":
                headers = {k: v for k, v in self.headers.items()}
                resp = engine.chat_completions(payload, headers=headers)
                if resp.status_code != 200 or not payload.get("stream"):
                    self._send_json(resp.status_code, resp.body)
                    return
                include_usage = bool((payload.get("stream_options") or {}).get("include_usage"))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for event in engine.stream_chat_events(resp.body, include_usage=include_usage):
                    self.wfile.write(event.encode("utf-8"))
                    self.wfile.flush()
            elif self.path == "/admin/fault":
                faults = engine.set_fault(
                    model=str(payload.get("model") or "mock-reasoning"),
                    status_code=int(payload.get("status_code") or 503),
                    enabled=bool(payload.get("enabled", True)),
                )
                self._send_json(200, {"faults": faults})
            elif self.path == "/admin/reset":
                engine.reset_faults()
                self._send_json(200, {"faults": {}})
            else:
                self._send_json(404, {"error": {"message": f"Not found: {self.path}"}})

    return ThreadingHTTPServer((host, port), MockHandler)


if __name__ == "__main__":
    port = int(os.getenv("MOCK_LLM_PORT", "8000"))
    if app is not None:
        import uvicorn

        uvicorn.run(app, host="0.0.0.0", port=port)
    else:
        server = create_stdlib_server(host="0.0.0.0", port=port)
        server.serve_forever()

