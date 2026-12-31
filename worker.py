"""Cloudflare Python Worker entrypoint for the FactCircuit remote MCP server.

Exposes the Streamable HTTP endpoint at ``/mcp`` and health check at ``/health``.
Provides bounded Web Fetch, Workers AI (bge-m3), and Workers KV (TRACE_STORE)
adapters via Cloudflare Workers FFI.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any
from urllib.parse import urlsplit

from js import AbortController, Object, fetch as js_fetch
from pyodide.ffi import to_js
from workers import Response, WorkerEntrypoint

from factcircuit.mcp_server import handle_http_request_async
from factcircuit.p2_features import KVListEntry
from factcircuit.web_tools import FetchResult


def _read_env_config(env: object) -> dict[str, str]:
    """Extract only recognized non-secret vars and optional secret bindings."""
    config: dict[str, str] = {}
    for key in (
        "AUTH_MODE",
        "MCP_BEARER_TOKEN",
        "CORS_ALLOWED_ORIGINS",
        "MAX_REQUEST_BYTES",
        "COFACTS_API_URL",
        "EMBEDDING_MODEL",
        "TRACE_TTL_SECONDS",
    ):
        value = getattr(env, key, None)
        if value is not None:
            config[key] = str(value)
    return config


def _extract_headers(source: object) -> dict[str, str]:
    """Read incoming or outgoing Web Fetch Headers into a plain Python dictionary."""
    result: dict[str, str] = {}
    headers = getattr(source, "headers", None)
    if headers is None:
        return result
    if hasattr(headers, "items"):
        for key, value in headers.items():
            result[str(key)] = str(value)
        return result
    for entry in headers:
        result[str(entry[0])] = str(entry[1])
    return result


def _js_to_py(value: Any) -> Any:
    if value is None:
        return None
    return value.to_py() if hasattr(value, "to_py") else value


class _WorkersKVStore:
    """Async KV adapter over a Cloudflare Workers KV namespace binding."""

    def __init__(self, binding: Any) -> None:
        self._kv = binding

    async def get(self, key: str) -> str | None:
        value = await self._kv.get(key)
        return None if value is None else str(value)

    async def put(
        self,
        key: str,
        value: str,
        *,
        expiration_ttl: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        opts: dict[str, Any] = {}
        if expiration_ttl is not None:
            opts["expirationTtl"] = int(expiration_ttl)
        if metadata is not None:
            opts["metadata"] = metadata
        if opts:
            await self._kv.put(key, value, to_js(opts, dict_converter=Object.fromEntries))
        else:
            await self._kv.put(key, value)

    async def list_keys(self, prefix: str = "", limit: int = 50) -> list[KVListEntry]:
        opts: dict[str, Any] = {"limit": int(limit)}
        if prefix:
            opts["prefix"] = prefix
        raw = await self._kv.list(to_js(opts, dict_converter=Object.fromEntries))
        converted = _js_to_py(raw) or {}
        keys = converted.get("keys") if isinstance(converted, dict) else []
        entries: list[KVListEntry] = []
        for item in keys or []:
            if isinstance(item, dict) and item.get("name"):
                meta = item.get("metadata")
                entries.append(KVListEntry(name=str(item["name"]), metadata=meta if isinstance(meta, dict) else None))
        return entries

    async def delete(self, key: str) -> None:
        await self._kv.delete(key)


def _make_workers_embedder(env: object):
    """Build an async Workers AI embedding callable if env.AI is bound."""
    ai = getattr(env, "AI", None)
    if ai is None:
        return None

    async def _embed(texts: list[str], model: str) -> list[list[float]]:
        js_payload = to_js({"text": texts}, dict_converter=Object.fromEntries)
        raw = await ai.run(model, js_payload)
        converted = _js_to_py(raw)
        if isinstance(converted, dict) and isinstance(converted.get("data"), list):
            return [[float(x) for x in row] for row in converted["data"]]
        raise ValueError("Workers AI embedding response missing data vectors")

    return _embed


async def _read_bounded_body(resp: object, max_bytes: int) -> tuple[bytes, bool]:
    """Stream response chunks up to max_bytes so large pages never exhaust memory."""
    body_stream = getattr(resp, "body", None)
    if body_stream is None:
        return b"", False
    reader = body_stream.getReader()
    chunks: list[bytes] = []
    total = 0
    truncated = False
    try:
        while True:
            step = await reader.read()
            if getattr(step, "done", True):
                break
            value = getattr(step, "value", None)
            if value is None:
                continue
            chunk = bytes(value.to_py())
            remaining = max_bytes - total
            if len(chunk) > remaining:
                if remaining > 0:
                    chunks.append(chunk[:remaining])
                truncated = True
                try:
                    await reader.cancel()
                except Exception:
                    pass
                break
            chunks.append(chunk)
            total += len(chunk)
    finally:
        try:
            reader.releaseLock()
        except Exception:
            pass
    return b"".join(chunks), truncated


async def _workers_fetch(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout: float,
    max_bytes: int,
    follow_redirects: bool,
) -> FetchResult:
    """Async outbound HTTP fetcher powered by Cloudflare Workers Web Fetch API."""
    controller = AbortController.new()
    options: dict[str, object] = {
        "method": method,
        "headers": headers,
        "redirect": "follow" if follow_redirects else "manual",
        "signal": controller.signal,
    }
    if body is not None:
        options["body"] = body.decode("utf-8")

    js_options = to_js(options, dict_converter=Object.fromEntries)
    try:
        resp = await asyncio.wait_for(js_fetch(url, js_options), timeout=timeout)
        status = int(resp.status)
        resp_headers = {k.lower(): v for k, v in _extract_headers(resp).items()}
        final_url = str(getattr(resp, "url", "") or url)
        if 300 <= status < 400 and not follow_redirects:
            body_stream = getattr(resp, "body", None)
            if body_stream is not None:
                try:
                    await body_stream.cancel()
                except Exception:
                    pass
            return FetchResult(url=final_url, status=status, headers=resp_headers, body=b"", truncated=False)
        data, truncated = await asyncio.wait_for(_read_bounded_body(resp, max_bytes), timeout=timeout)
        return FetchResult(
            url=final_url,
            status=status,
            headers=resp_headers,
            body=data,
            truncated=truncated,
        )
    except asyncio.TimeoutError:
        try:
            controller.abort()
        except Exception:
            pass
        raise RuntimeError(f"Request timed out after {timeout:.1f}s") from None


class Default(WorkerEntrypoint):
    async def fetch(self, request):
        started = time.perf_counter()
        method = str(request.method).upper()
        path = urlsplit(str(request.url)).path or "/"
        headers = _extract_headers(request)
        env_config = _read_env_config(self.env)
        embedder = _make_workers_embedder(self.env)
        kv_binding = getattr(self.env, "TRACE_STORE", None)
        kv_store = _WorkersKVStore(kv_binding) if kv_binding is not None else None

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
            reply = await handle_http_request_async(
                method=method,
                path=path,
                headers=headers,
                body=body,
                env_config=env_config,
                fetcher=_workers_fetch,
                embedder=embedder,
                kv_store=kv_store,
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
