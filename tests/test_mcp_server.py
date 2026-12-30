"""Unit tests for FactCircuit's MCP Streamable HTTP server."""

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
    SERVER_NAME,
    TOOLS,
    handle_http_request,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


def _post_mcp(payload: object, headers: dict[str, str] | None = None, env_config: dict[str, str] | None = None):
    req_headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
    if headers:
        req_headers.update(headers)
    body = json.dumps(payload).encode("utf-8") if not isinstance(payload, (bytes, bytearray)) else bytes(payload)
    return handle_http_request("POST", "/mcp", req_headers, body=body, env_config=env_config)


class McpStreamableHttpTests(unittest.TestCase):
    def test_health_and_cors_preflight(self):
        health = handle_http_request("GET", "/health", {})
        self.assertEqual(200, health.status)
        data = json.loads(health.body)
        self.assertEqual("ok", data["status"])
        self.assertEqual(SERVER_NAME, data["server"])
        self.assertEqual("/mcp", data["endpoint"])
        self.assertEqual("none", data["auth_mode"])
        self.assertEqual(7, len(data["tools"]))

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

    def test_initialize_notification_and_tools_list(self):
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
        self.assertEqual(len(TOOLS), len(tools))
        for tool in tools:
            self.assertIn("inputSchema", tool)
            self.assertIn("outputSchema", tool)
            self.assertLessEqual(len(tool["description"]), 240)
            self.assertTrue(tool["annotations"]["readOnlyHint"])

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

    def test_all_seven_tools_return_structured_content(self):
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

    def test_protocol_and_tool_errors(self):
        # Malformed JSON
        bad_json = _post_mcp(b"{not-json")
        self.assertEqual(400, bad_json.status)
        self.assertEqual(PARSE_ERROR, json.loads(bad_json.body)["error"]["code"])

        # Invalid JSON-RPC
        bad_rpc = _post_mcp({"hello": "world"})
        self.assertEqual(200, bad_rpc.status)
        self.assertEqual(INVALID_REQUEST, json.loads(bad_rpc.body)["error"]["code"])

        # Unknown method
        unknown_method = _post_mcp({"jsonrpc": "2.0", "id": 3, "method": "resources/unknown"})
        self.assertEqual(METHOD_NOT_FOUND, json.loads(unknown_method.body)["error"]["code"])

        # Unknown tool
        unknown_tool = _post_mcp(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "no_such_tool"}}
        )
        self.assertEqual(INVALID_PARAMS, json.loads(unknown_tool.body)["error"]["code"])

        # Tool domain validation error -> isError: true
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

        # Unsupported protocol header
        bad_ver = _post_mcp(
            {"jsonrpc": "2.0", "id": 6, "method": "ping"},
            headers={"MCP-Protocol-Version": "1999-01-01"},
        )
        self.assertEqual(400, bad_ver.status)

        # Body size limit
        too_large = _post_mcp(
            {"jsonrpc": "2.0", "id": 7, "method": "ping"},
            env_config={"MAX_REQUEST_BYTES": "10"},
        )
        self.assertEqual(413, too_large.status)

    def test_optional_auth_toggle_via_env(self):
        ping = {"jsonrpc": "2.0", "id": 1, "method": "ping"}

        # Default AUTH_MODE="none": no auth required.
        open_resp = _post_mcp(ping, env_config={"AUTH_MODE": "none"})
        self.assertEqual(200, open_resp.status)
        self.assertEqual(DEFAULT_PROTOCOL_VERSION, open_resp.headers["MCP-Protocol-Version"])

        # AUTH_MODE="bearer" without secret configured fails closed (503).
        misconf = _post_mcp(ping, env_config={"AUTH_MODE": "bearer"})
        self.assertEqual(503, misconf.status)

        # AUTH_MODE="bearer" rejects missing/wrong token (401).
        unauth = _post_mcp(ping, env_config={"AUTH_MODE": "bearer", "MCP_BEARER_TOKEN": "secret-token"})
        self.assertEqual(401, unauth.status)

        wrong = _post_mcp(
            ping,
            headers={"Authorization": "Bearer wrong-token"},
            env_config={"AUTH_MODE": "bearer", "MCP_BEARER_TOKEN": "secret-token"},
        )
        self.assertEqual(401, wrong.status)

        # Valid bearer token succeeds.
        ok = _post_mcp(
            ping,
            headers={"Authorization": "Bearer secret-token"},
            env_config={"AUTH_MODE": "bearer", "MCP_BEARER_TOKEN": "secret-token"},
        )
        self.assertEqual(200, ok.status)


if __name__ == "__main__":
    unittest.main()
