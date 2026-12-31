"""Unit tests for FactCircuit's MCP Streamable HTTP server (P0 + P1)."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from factcircuit.mcp_server import (
    DEFAULT_PROTOCOL_VERSION,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    PROMPTS,
    SERVER_NAME,
    TOOLS,
    handle_http_request,
)
from factcircuit.p2_features import InMemoryKVStore
from factcircuit.web_tools import FetchResult

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def _post_mcp(
    payload: object,
    headers: dict[str, str] | None = None,
    env_config: dict[str, str] | None = None,
    fetcher=None,
    embedder=None,
    kv_store=None,
):
    req_headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if headers:
        req_headers.update(headers)
    body = json.dumps(payload).encode("utf-8") if not isinstance(payload, (bytes, bytearray)) else bytes(payload)
    return handle_http_request(
        "POST",
        "/mcp",
        req_headers,
        body=body,
        env_config=env_config,
        fetcher=fetcher,
        embedder=embedder,
        kv_store=kv_store,
    )


class McpStreamableHttpTests(unittest.TestCase):
    def test_health_and_cors_preflight(self):
        health = handle_http_request("GET", "/health", {})
        self.assertEqual(200, health.status)
        data = json.loads(health.body)
        self.assertEqual("ok", data["status"])
        self.assertEqual(SERVER_NAME, data["server"])
        self.assertEqual("/mcp", data["endpoint"])
        self.assertEqual("none", data["auth_mode"])
        self.assertEqual(len(TOOLS), len(data["tools"]))
        self.assertEqual(len(PROMPTS), len(data["prompts"]))
        self.assertIn("capabilities", data)

        preflight = handle_http_request(
            "OPTIONS",
            "/mcp",
            {"Origin": "https://gemini.google.com"},
            env_config={"CORS_ALLOWED_ORIGINS": "https://gemini.google.com,https://example.com"},
        )
        self.assertEqual(204, preflight.status)
        self.assertEqual("https://gemini.google.com", preflight.headers["Access-Control-Allow-Origin"])
        self.assertIn("Mcp-Session-Id", preflight.headers["Access-Control-Expose-Headers"])

        not_found = handle_http_request("GET", "/unknown", {})
        self.assertEqual(404, not_found.status)

    def test_get_and_delete_on_mcp(self):
        get_resp = handle_http_request("GET", "/mcp", {"Accept": "text/event-stream"})
        self.assertEqual(405, get_resp.status)
        self.assertIn("POST", get_resp.headers["Allow"])

        delete_resp = handle_http_request("DELETE", "/mcp", {"Mcp-Session-Id": "sess-123"})
        self.assertEqual(204, delete_resp.status)

    def test_initialize_notification_tools_and_prompts_list(self):
        init_resp = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "1.0.0"},
                },
            }
        )
        self.assertEqual(200, init_resp.status)
        self.assertEqual("2025-06-18", init_resp.headers["MCP-Protocol-Version"])
        session_id = init_resp.headers.get("Mcp-Session-Id")
        self.assertTrue(session_id)
        init_data = json.loads(init_resp.body)
        self.assertEqual("2025-06-18", init_data["result"]["protocolVersion"])
        self.assertEqual(SERVER_NAME, init_data["result"]["serverInfo"]["name"])
        self.assertIn("prompts", init_data["result"]["capabilities"])
        self.assertIn("resources", init_data["result"]["capabilities"])

        notif = _post_mcp(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers={"Mcp-Session-Id": session_id, "MCP-Protocol-Version": "2025-06-18"},
        )
        self.assertEqual(202, notif.status)
        self.assertEqual("", notif.body)

        # Stateless call without Mcp-Session-Id also works.
        list_resp = _post_mcp({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        self.assertEqual(200, list_resp.status)
        tools = json.loads(list_resp.body)["result"]["tools"]
        self.assertEqual(11, len(tools))
        for tool in tools:
            self.assertIn("inputSchema", tool)
            self.assertIn("outputSchema", tool)
            self.assertLessEqual(len(tool["description"]), 240)
            self.assertIn("readOnlyHint", tool["annotations"])

        # MCP Prompts list & get
        prompts_resp = _post_mcp({"jsonrpc": "2.0", "id": 3, "method": "prompts/list"})
        self.assertEqual(200, prompts_resp.status)
        prompts = json.loads(prompts_resp.body)["result"]["prompts"]
        self.assertEqual({"verify_news_claim", "audit_early_risk"}, {p["name"] for p in prompts})

        get_prompt = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "prompts/get",
                "params": {
                    "name": "verify_news_claim",
                    "arguments": {
                        "claim": "某飲料可治療癌症",
                        "source_url": "https://news.example/post",
                        "as_of": "2026-12-30T00:00:00Z",
                    },
                },
            }
        )
        prompt_body = json.loads(get_prompt.body)["result"]
        self.assertEqual(1, len(prompt_body["messages"]))
        text = prompt_body["messages"][0]["content"]["text"]
        self.assertIn("factcircuit_cofacts_lookup", text)
        self.assertIn("factcircuit_fetch_snapshot", text)
        self.assertIn("https://news.example/post", text)

        early_prompt = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "prompts/get",
                "params": {
                    "name": "audit_early_risk",
                    "arguments": {"claim": "測試宣稱", "as_of": "2026-01-01T00:00:00Z"},
                },
            }
        )
        self.assertIn("factcircuit_early_risk", json.loads(early_prompt.body)["result"]["messages"][0]["content"]["text"])

        missing_arg = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "prompts/get",
                "params": {"name": "audit_early_risk", "arguments": {"claim": "only claim"}},
            }
        )
        self.assertEqual(INVALID_PARAMS, json.loads(missing_arg.body)["error"]["code"])

    def test_sse_response_negotiation_and_batch(self):
        sse_resp = _post_mcp(
            {"jsonrpc": "2.0", "id": "p1", "method": "ping"},
            headers={"Accept": "text/event-stream"},
        )
        self.assertEqual(200, sse_resp.status)
        self.assertTrue(sse_resp.headers["Content-Type"].startswith("text/event-stream"))
        self.assertIn("event: message\n", sse_resp.body)
        data_line = [line for line in sse_resp.body.splitlines() if line.startswith("data: ")][0]
        self.assertEqual({}, json.loads(data_line[6:])["result"])

        batch_resp = _post_mcp(
            [
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 10, "method": "ping"},
            ]
        )
        self.assertEqual(200, batch_resp.status)
        batch_data = json.loads(batch_resp.body)
        self.assertEqual(1, len(batch_data))
        self.assertEqual(10, batch_data[0]["id"])

    def test_all_seven_deterministic_tools_return_structured_content(self):
        def call_tool(name: str, arguments: dict):
            resp = _post_mcp(
                {
                    "jsonrpc": "2.0",
                    "id": name,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                }
            )
            self.assertEqual(200, resp.status)
            result = json.loads(resp.body)["result"]
            self.assertFalse(result["isError"], result)
            self.assertIn("structuredContent", result)
            self.assertEqual(result["structuredContent"], json.loads(result["content"][0]["text"]))
            return result["structuredContent"]

        # 1. factcircuit_trace
        trace_input = json.loads((EXAMPLES / "local_trace.json").read_text(encoding="utf-8"))
        trace_out = call_tool("factcircuit_trace", trace_input)
        self.assertEqual("local_snapshot_replay", trace_out["execution_mode"])
        self.assertEqual(["headline:v1"], trace_out["eligible_version_ids"])

        # 2. factcircuit_verify
        verify_raw = json.loads((EXAMPLES / "demo.json").read_text(encoding="utf-8"))
        verify_out = call_tool(
            "factcircuit_verify",
            {"claim": verify_raw["claim"], "rounds": verify_raw["rounds"]},
        )
        self.assertEqual("conflicting", verify_out["status"])

        # 3. factcircuit_score
        gold = json.loads((EXAMPLES / "evaluation_gold.json").read_text(encoding="utf-8"))
        preds = json.loads((EXAMPLES / "evaluation_predictions.json").read_text(encoding="utf-8"))
        score_out = call_tool("factcircuit_score", {"gold": gold, "predictions": preds})
        self.assertEqual(1, score_out["schema_version"])
        self.assertIn("VP", score_out["metrics"])
        self.assertIn("HFAR", score_out["metrics"])

        # 4. factcircuit_compare
        base = json.loads((EXAMPLES / "comparison_baseline.json").read_text(encoding="utf-8"))
        cand = json.loads((EXAMPLES / "comparison_candidate.json").read_text(encoding="utf-8"))
        compare_out = call_tool(
            "factcircuit_compare",
            {"gold": gold, "baseline": base, "candidate": cand, "bootstrap_samples": 25, "seed": 0},
        )
        self.assertTrue(compare_out["declared_budgets_match"])
        self.assertIn("NVScore", compare_out["differences"])

        # 5. factcircuit_benchmark
        bench_raw = json.loads((EXAMPLES / "benchmark.json").read_text(encoding="utf-8"))
        bench_out = call_tool("factcircuit_benchmark", {"cases": bench_raw["cases"]})
        self.assertTrue(bench_out["all_policy_expectations_matched"])
        self.assertGreater(bench_out["case_count"], 0)

        # 6. factcircuit_early_risk (packet build + valid assessment)
        early_raw = json.loads((EXAMPLES / "early_risk_case.json").read_text(encoding="utf-8"))
        packet_out = call_tool("factcircuit_early_risk", early_raw)
        self.assertIsNone(packet_out["validation"])
        self.assertEqual(["vellum-notice:v1"], packet_out["excluded_version_ids"])
        self.assertGreater(len(packet_out["passage_spans"]), 0)

        first_pid = packet_out["passage_spans"][0]["passage_id"]
        validated_out = call_tool(
            "factcircuit_early_risk",
            {
                **early_raw,
                "assessment": {
                    "claim_scope": "source_attribution",
                    "fact_verdict": "supported",
                    "evidence_passage_ids": [first_pid],
                    "independent_authentication": False,
                    "fraud_risk": "low",
                    "risk_signals": [],
                    "rationale": "The supplied ledger passage explicitly states 12 blue cubes.",
                },
            },
        )
        self.assertTrue(validated_out["validation"]["valid"])
        self.assertEqual(first_pid, validated_out["validation"]["evidence"][0]["passage_id"])

        # 7. factcircuit_demo (trace & policy)
        demo_trace = call_tool("factcircuit_demo", {"mode": "trace"})
        self.assertEqual("trace", demo_trace["mode"])
        self.assertEqual("contradicted", demo_trace["report"]["fact_status"])

        demo_policy = call_tool("factcircuit_demo", {"mode": "policy"})
        self.assertEqual("policy", demo_policy["mode"])
        self.assertEqual("conflicting", demo_policy["report"]["status"])

    def test_cofacts_lookup_tool_with_cutoff_and_snapshot_output(self):
        fake_graphql_response = {
            "data": {
                "ListArticles": {
                    "totalCount": 2,
                    "edges": [
                        {
                            "score": 42.5,
                            "node": {
                                "id": "art1",
                                "text": "喝熱檸檬水可以抗癌",
                                "createdAt": "2020-01-10T00:00:00.000Z",
                                "replyCount": 2,
                                "articleReplies": [
                                    {
                                        "replyType": "RUMOR",
                                        "positiveFeedbackCount": 5,
                                        "negativeFeedbackCount": 0,
                                        "createdAt": "2020-01-11T00:00:00.000Z",
                                        "reply": {
                                            "id": "rep1",
                                            "type": "RUMOR",
                                            "text": "目前並無臨床證據支持熱檸檬水可抗癌。",
                                            "reference": "https://tfc-taiwan.org.tw/articles/123",
                                            "createdAt": "2020-01-11T00:00:00.000Z",
                                            "hyperlinks": [
                                                {
                                                    "url": "https://tfc-taiwan.org.tw/articles/123",
                                                    "title": "事實查核報告",
                                                    "summary": "無證據",
                                                }
                                            ],
                                        },
                                    },
                                    {
                                        "replyType": "OPINIONATED",
                                        "positiveFeedbackCount": 1,
                                        "negativeFeedbackCount": 0,
                                        "createdAt": "2025-05-01T00:00:00.000Z",
                                        "reply": {
                                            "id": "rep2",
                                            "type": "OPINIONATED",
                                            "text": "此回覆在 cutoff 之後。",
                                            "reference": "",
                                            "createdAt": "2025-05-01T00:00:00.000Z",
                                            "hyperlinks": [],
                                        },
                                    },
                                ],
                            },
                        }
                    ],
                }
            }
        }

        async def mock_fetcher(method, url, headers, body, timeout, max_bytes, follow_redirects):
            self.assertEqual("POST", method)
            self.assertEqual("https://api.cofacts.tw/graphql", url)
            return FetchResult(
                url=url,
                status=200,
                headers={"content-type": "application/json"},
                body=json.dumps(fake_graphql_response).encode("utf-8"),
            )

        resp = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "cofacts-1",
                "method": "tools/call",
                "params": {
                    "name": "factcircuit_cofacts_lookup",
                    "arguments": {
                        "query": "喝熱檸檬水可以抗癌",
                        "limit": 3,
                        "as_of": "2024-01-01T00:00:00Z",
                    },
                },
            },
            fetcher=mock_fetcher,
        )
        result = json.loads(resp.body)["result"]
        self.assertFalse(result["isError"])
        data = result["structuredContent"]
        self.assertEqual(1, data["verdict_counts"]["RUMOR"])
        self.assertEqual(1, data["verdict_counts"]["OPINIONATED"])
        self.assertEqual(2, len(data["materials"]))
        # Post-cutoff reply (2025) is excluded from eligible_materials.
        self.assertEqual(1, len(data["eligible_materials"]))
        self.assertEqual("cofacts:art1:rep1", data["eligible_materials"][0]["version_id"])

        # Verify emitted material can flow straight into factcircuit_trace.
        trace_resp = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "trace-from-cofacts",
                "method": "tools/call",
                "params": {
                    "name": "factcircuit_trace",
                    "arguments": {
                        "target": {
                            "id": "lemon-cancer",
                            "text": "喝熱檸檬水可以抗癌",
                            "as_of": "2024-01-01T00:00:00Z",
                        },
                        "rounds": [data["eligible_materials"]],
                    },
                },
            }
        )
        trace_result = json.loads(trace_resp.body)["result"]
        self.assertFalse(trace_result["isError"])
        self.assertEqual(["cofacts:art1:rep1"], trace_result["structuredContent"]["eligible_version_ids"])

    def test_fetch_snapshot_redirects_extraction_unreadable_and_ssrf(self):
        html_doc = (
            "<!doctype html><html><head>"
            "<title>北橋市議會公告</title>"
            "<meta property='article:published_time' content='2026-09-04T12:00:00Z'/>"
            "<meta name='description' content='電動公車路線投票延後。'/>"
            "<script>var secret = 1;</script>"
            "</head><body><article>"
            "<h1>北橋市議會公告</h1>"
            "<p>議會秘書處更正紀錄：電動公車路線表決已延後，並未通過。</p>"
            "<a href='https://records.example/minutes?utm_source=fb&id=9'>原始會議紀錄</a>"
            "<a href='http://127.0.0.1/admin'>ignored private link</a>"
            "</article></body></html>"
        ).encode("utf-8")

        async def mock_fetcher(method, url, headers, body, timeout, max_bytes, follow_redirects):
            self.assertFalse(follow_redirects)
            if url == "https://short.example/r":
                return FetchResult(
                    url=url,
                    status=301,
                    headers={"location": "https://news.example/article?utm_medium=social"},
                    body=b"",
                )
            if url == "https://news.example/article":
                return FetchResult(
                    url=url,
                    status=200,
                    headers={"content-type": "text/html; charset=utf-8"},
                    body=html_doc,
                )
            if url == "https://social.example/post/410":
                return FetchResult(url=url, status=410, headers={"content-type": "text/html"}, body=b"")
            if url == "https://evil.example/redirect-internal":
                return FetchResult(url=url, status=302, headers={"location": "http://169.254.169.254/latest"}, body=b"")
            raise AssertionError(f"Unexpected URL: {url}")

        # 1. Redirect + HTML extraction + utm stripping + MaterialVersion output
        ok_resp = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "snap-1",
                "method": "tools/call",
                "params": {
                    "name": "factcircuit_fetch_snapshot",
                    "arguments": {"url": "https://short.example/r?utm_campaign=test"},
                },
            },
            fetcher=mock_fetcher,
        )
        ok_res = json.loads(ok_resp.body)["result"]
        self.assertFalse(ok_res["isError"])
        snap = ok_res["structuredContent"]
        self.assertEqual("accessible", snap["accessibility_status"])
        self.assertEqual("https://news.example/article", snap["canonical_url"])
        self.assertEqual(2, len(snap["redirect_chain"]))
        self.assertEqual("2026-09-04T12:00:00Z", snap["published_at"])
        self.assertNotIn("var secret", snap["material"]["content"])
        self.assertIn("電動公車路線表決已延後", snap["material"]["content"])
        self.assertEqual(["https://records.example/minutes?id=9"], snap["extracted_links"])
        self.assertEqual(64, len(snap["content_sha256"]))

        # 2. HTTP 410 -> unreadable (explicitly does not claim deletion)
        unreadable_resp = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "snap-410",
                "method": "tools/call",
                "params": {
                    "name": "factcircuit_fetch_snapshot",
                    "arguments": {"url": "https://social.example/post/410"},
                },
            },
            fetcher=mock_fetcher,
        )
        u_data = json.loads(unreadable_resp.body)["result"]["structuredContent"]
        self.assertEqual("unreadable", u_data["accessibility_status"])
        self.assertIsNone(u_data["material"])
        self.assertIn("does not prove", u_data["accessibility_note"])

        # 3. Direct SSRF target rejected as tool error
        ssrf_resp = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "snap-ssrf",
                "method": "tools/call",
                "params": {
                    "name": "factcircuit_fetch_snapshot",
                    "arguments": {"url": "http://127.0.0.1:8787/health"},
                },
            },
            fetcher=mock_fetcher,
        )
        self.assertTrue(json.loads(ssrf_resp.body)["result"]["isError"])

        # 4. Redirect to metadata IP blocked fail-closed
        redir_ssrf = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "snap-redir-ssrf",
                "method": "tools/call",
                "params": {
                    "name": "factcircuit_fetch_snapshot",
                    "arguments": {"url": "https://evil.example/redirect-internal"},
                },
            },
            fetcher=mock_fetcher,
        )
        r_data = json.loads(redir_ssrf.body)["result"]["structuredContent"]
        self.assertEqual("fetch_failed", r_data["accessibility_status"])
        self.assertIn("Blocked unsafe redirect", r_data["accessibility_note"])

    def test_protocol_and_tool_errors(self):
        bad_json = _post_mcp(b"{not-json")
        self.assertEqual(400, bad_json.status)
        self.assertEqual(PARSE_ERROR, json.loads(bad_json.body)["error"]["code"])

        bad_rpc = _post_mcp({"hello": "world"})
        self.assertEqual(200, bad_rpc.status)
        self.assertEqual(INVALID_REQUEST, json.loads(bad_rpc.body)["error"]["code"])

        unknown_method = _post_mcp({"jsonrpc": "2.0", "id": 3, "method": "resources/unknown"})
        self.assertEqual(METHOD_NOT_FOUND, json.loads(unknown_method.body)["error"]["code"])

        unknown_tool = _post_mcp(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "no_such_tool"}}
        )
        self.assertEqual(INVALID_PARAMS, json.loads(unknown_tool.body)["error"]["code"])

        early_raw = json.loads((EXAMPLES / "early_risk_case.json").read_text(encoding="utf-8"))
        bad_invariant = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "factcircuit_early_risk",
                    "arguments": {
                        **early_raw,
                        "assessment": {
                            "claim_scope": "real_world_provenance",
                            "fact_verdict": "supported",
                            "evidence_passage_ids": ["p001"],
                            "independent_authentication": False,
                            "fraud_risk": "low",
                            "risk_signals": [],
                            "rationale": "Should violate unauthenticated provenance invariant.",
                        },
                    },
                },
            }
        )
        bad_result = json.loads(bad_invariant.body)["result"]
        self.assertTrue(bad_result["isError"])
        self.assertIn("unauthenticated provenance", bad_result["content"][0]["text"])

        bad_ver = _post_mcp(
            {"jsonrpc": "2.0", "id": 6, "method": "ping"},
            headers={"MCP-Protocol-Version": "1999-01-01"},
        )
        self.assertEqual(400, bad_ver.status)

        too_large = _post_mcp(
            {"jsonrpc": "2.0", "id": 7, "method": "ping"},
            env_config={"MAX_REQUEST_BYTES": "10"},
        )
        self.assertEqual(413, too_large.status)

    def test_optional_auth_toggle_via_env(self):
        ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}

        open_resp = _post_mcp(ping, env_config={"AUTH_MODE": "none"})
        self.assertEqual(200, open_resp.status)
        self.assertEqual(DEFAULT_PROTOCOL_VERSION, open_resp.headers["MCP-Protocol-Version"])

        misconf = _post_mcp(ping, env_config={"AUTH_MODE": "bearer"})
        self.assertEqual(503, misconf.status)

        unauth = _post_mcp(ping, env_config={"AUTH_MODE": "bearer", "MCP_BEARER_TOKEN": "secret-token"})
        self.assertEqual(401, unauth.status)

        wrong = _post_mcp(
            ping,
            headers={"Authorization": "Bearer wrong-token"},
            env_config={"AUTH_MODE": "bearer", "MCP_BEARER_TOKEN": "secret-token"},
        )
        self.assertEqual(401, wrong.status)

        ok = _post_mcp(
            ping,
            headers={"Authorization": "Bearer secret-token"},
            env_config={"AUTH_MODE": "bearer", "MCP_BEARER_TOKEN": "secret-token"},
        )
        self.assertEqual(200, ok.status)

    def test_gate_evidence_with_workers_ai_and_fallback(self):
        materials = [
            {
                "version_id": "doc:v1",
                "url": "https://news.example/thsr",
                "issuer": "官方公告",
                "available_at": "2026-05-01T00:00:00Z",
                "content": (
                    "今日台北天氣晴朗，適合戶外活動。"
                    "台灣高鐵公司發布最新公告，並未宣布全面調漲票價 30%。"
                    "本週末車站周邊將實施例行交通管制。"
                ),
            },
            {
                "version_id": "future:v2",
                "url": "https://news.example/later",
                "issuer": "Later",
                "available_at": "2026-09-01T00:00:00Z",
                "content": "台灣高鐵票價後續調整方案將另行公布。",
            },
        ]

        async def mock_bge_m3(texts, model):
            self.assertEqual("@cf/baai/bge-m3", model)
            # Claim is texts[0]; make passage containing 高鐵/票價 align strongly with claim.
            vectors = [[1.0, 0.0]]
            for passage in texts[1:]:
                vectors.append([0.96, 0.04] if "高鐵" in passage else [0.1, 0.99])
            return vectors

        ai_resp = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "gate-ai",
                "method": "tools/call",
                "params": {
                    "name": "factcircuit_gate_evidence",
                    "arguments": {
                        "claim": "台灣高鐵宣布調漲票價 30%",
                        "materials": materials,
                        "as_of": "2026-06-01T00:00:00Z",
                        "top_k": 3,
                        "min_score": 0.4,
                    },
                },
            },
            embedder=mock_bge_m3,
        )
        ai_res = json.loads(ai_resp.body)["result"]
        self.assertFalse(ai_res["isError"])
        ai_data = ai_res["structuredContent"]
        self.assertEqual("workers_ai_bge_m3", ai_data["scoring_backend"])
        self.assertEqual("@cf/baai/bge-m3", ai_data["model"])
        self.assertEqual(["future:v2"], ai_data["excluded_version_ids"])
        self.assertEqual(1, ai_data["kept_count"])
        top = ai_data["selected_passages"][0]
        self.assertIn("台灣高鐵公司發布最新公告", top["quote"])
        self.assertEqual(top["quote"], materials[0]["content"][top["start"]:top["end"]])
        self.assertGreater(top["semantic_score"], 0.9)

        # Fallback when embedder is absent
        fb_resp = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "gate-fb",
                "method": "tools/call",
                "params": {
                    "name": "factcircuit_gate_evidence",
                    "arguments": {
                        "claim": "台灣高鐵宣布調漲票價 30%",
                        "materials": materials,
                        "as_of": "2026-06-01T00:00:00Z",
                        "min_score": 0.2,
                    },
                },
            }
        )
        fb_data = json.loads(fb_resp.body)["result"]["structuredContent"]
        self.assertEqual("lexical_fallback", fb_data["scoring_backend"])
        self.assertIsNotNone(fb_data["ai_fallback_reason"])
        self.assertGreaterEqual(fb_data["kept_count"], 1)

    def test_kv_trace_store_and_mcp_resources(self):
        kv = InMemoryKVStore()
        sample_report = {
            "target": {"id": "c1", "text": "Northstar cut 30% of staff."},
            "fact_status": "contradicted",
            "stop_reason": "settled",
        }

        # Save trace
        save_resp = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "kv-save",
                "method": "tools/call",
                "params": {
                    "name": "factcircuit_trace_store",
                    "arguments": {
                        "action": "save",
                        "trace_id": "demo-trace-001",
                        "report": sample_report,
                        "tags": ["demo", "audit"],
                    },
                },
            },
            kv_store=kv,
        )
        save_data = json.loads(save_resp.body)["result"]["structuredContent"]
        self.assertEqual("demo-trace-001", save_data["trace_id"])
        self.assertEqual("factcircuit://traces/demo-trace-001", save_data["resource_uri"])
        self.assertEqual("contradicted", save_data["metadata"]["verdict"])

        # List traces via tool
        list_resp = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "kv-list",
                "method": "tools/call",
                "params": {"name": "factcircuit_trace_store", "arguments": {"action": "list"}},
            },
            kv_store=kv,
        )
        list_data = json.loads(list_resp.body)["result"]["structuredContent"]
        self.assertEqual(1, len(list_data["traces"]))
        self.assertEqual("demo-trace-001", list_data["traces"][0]["trace_id"])

        # MCP resources/templates/list, resources/list, resources/read
        tpl_resp = _post_mcp({"jsonrpc": "2.0", "id": "r-tpl", "method": "resources/templates/list"}, kv_store=kv)
        tpls = json.loads(tpl_resp.body)["result"]["resourceTemplates"]
        self.assertEqual("factcircuit://traces/{trace_id}", tpls[0]["uriTemplate"])

        res_list = _post_mcp({"jsonrpc": "2.0", "id": "r-list", "method": "resources/list"}, kv_store=kv)
        uris = [r["uri"] for r in json.loads(res_list.body)["result"]["resources"]]
        self.assertIn("factcircuit://server/info", uris)
        self.assertIn("factcircuit://traces/demo-trace-001", uris)

        res_read = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "r-read",
                "method": "resources/read",
                "params": {"uri": "factcircuit://traces/demo-trace-001"},
            },
            kv_store=kv,
        )
        contents = json.loads(res_read.body)["result"]["contents"]
        loaded = json.loads(contents[0]["text"])
        self.assertEqual("contradicted", loaded["report"]["fact_status"])

        info_read = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "r-info",
                "method": "resources/read",
                "params": {"uri": "factcircuit://server/info"},
            },
            kv_store=kv,
        )
        info_json = json.loads(json.loads(info_read.body)["result"]["contents"][0]["text"])
        self.assertTrue(info_json["capabilities"]["kv_trace_store_bound"])

        # Delete trace
        del_resp = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "kv-del",
                "method": "tools/call",
                "params": {"name": "factcircuit_trace_store", "arguments": {"action": "delete", "trace_id": "demo-trace-001"}},
            },
            kv_store=kv,
        )
        self.assertFalse(json.loads(del_resp.body)["result"]["isError"])

        # Missing KV binding fails cleanly with isError: true
        no_kv_resp = _post_mcp(
            {
                "jsonrpc": "2.0",
                "id": "kv-none",
                "method": "tools/call",
                "params": {"name": "factcircuit_trace_store", "arguments": {"action": "list"}},
            }
        )
        self.assertTrue(json.loads(no_kv_resp.body)["result"]["isError"])


if __name__ == "__main__":
    unittest.main()
