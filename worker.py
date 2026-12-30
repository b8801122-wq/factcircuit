"""Cloudflare Python Worker entrypoint for the FactCircuit remote MCP server.

Exposes the Streamable HTTP endpoint at ``/mcp`` and health check at ``/health``.
"""

from __future__ import annotations

import json
import time
from urllib.parse import urlsplit

from workers import Response, WorkerEntrypoint

from factcircuit.mcp_server import handle_http_request


def _read_env_config(env: object) -> dict[str, str]:
    """Extract only recognized non-secret vars and optional secret bindings."""
    config: dict[str, str] = {}
    for key in ("AUTH_MODE", "MCP_BEARER_TOKEN", "CORS_ALLOWED_ORIGINS", "MAX_REQUEST_BYTES"):
        value = getattr(env, key, None)
        if value is not None:
            config[key] = str(value)
    return config


def _extract_headers(request: object) -> dict[str, str]:
    """Read incoming Web Fetch Headers into a plain Python dictionary."""
    result: dict[str, str] = {}
    headers = getattr(request, "headers", None)
    if headers is None:
        return result
    # Python Workers exposes JS Headers with .items() or iterable [k, v] pairs.
    if hasattr(headers, "items"):
        for key, value in headers.items():
            result[str(key)] = str(value)
        return result
    for entry in headers:
        result[str(entry[0])] = str(entry[1])
    return result


class Default(WorkerEntrypoint):
    async def fetch(self, request):
        started = time.perf_counter()
        method = str(request.method).upper()
        path = urlsplit(str(request.url)).path or "/"
        headers = _extract_headers(request)
        env_config = _read_env_config(self.env)

        body = b""
        if method == "POST":
            max_bytes_raw = env_config.get("MAX_REQUEST_BYTES", "1048576")
            try:
                max_bytes = int(max_bytes_raw) if int(max_bytes_raw) > 0 else 1048576
            except ValueError:
                max_bytes = 1048576
            content_length = headers.get("content-length") or headers.get("Content-Length")
            if content_length and content_length.isdigit() and int(content_length) > max_bytes:
                return Response(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {
                                "code": -32600,
                                "message": f"Request body exceeds {max_bytes} byte limit.",
                            },
                        }
                    ),
                    status=413,
                    headers={
                        "Content-Type": "application/json; charset=utf-8",
                        "Access-Control-Allow-Origin": "*",
                    },
                )
            raw_text = await request.text()
            body = raw_text.encode("utf-8") if raw_text else b""

        try:
            reply = handle_http_request(
                method=method,
                path=path,
                headers=headers,
                body=body,
                env_config=env_config,
            )
        except Exception as exc:
            duration_ms = round((time.perf_counter() - started) * 1000, 2)
            print(
                json.dumps(
                    {
                        "level": "error",
                        "message": "unhandled worker error",
                        "method": method,
                        "path": path,
                        "error_type": type(exc).__name__,
                        "duration_ms": duration_ms,
                    }
                )
            )
            return Response(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32603, "message": "Internal server error."},
                    }
                ),
                status=500,
                headers={
                    "Content-Type": "application/json; charset=utf-8",
                    "Access-Control-Allow-Origin": "*",
                },
            )

        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        print(
            json.dumps(
                {
                    "level": "info",
                    "message": "mcp request handled",
                    "method": method,
                    "path": path,
                    "status": reply.status,
                    "duration_ms": duration_ms,
                }
            )
        )
        return Response(reply.body, status=reply.status, headers=reply.headers)
