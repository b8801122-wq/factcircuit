"""Stateless & session-compatible MCP Streamable HTTP server for FactCircuit.

Implements the Model Context Protocol (Streamable HTTP transport, JSON-RPC 2.0)
using only the Python standard library so it runs natively both in CPython unit
tests and inside Cloudflare Python Workers.
"""

from __future__ import annotations

from dataclasses import dataclass
import hmac
from importlib.resources import files
import json
from pathlib import Path
from typing import Any, Mapping
import uuid

from newsverify import __version__
from newsverify.cli import benchmark as run_benchmark, run_fixture
from newsverify.comparison import compare as run_compare
from newsverify.early_risk import (
    CLAIM_SCOPES,
    RISK_LEVELS,
    VERDICTS,
    _validate_response as validate_early_risk_response,
    build_packet as build_early_risk_packet,
)
from newsverify.evaluation import evaluate as run_evaluate
from newsverify.local import run_local
from newsverify.trace_demo import run_demo as run_trace_demo

SERVER_NAME = "factcircuit-mcp"
SERVER_TITLE = "FactCircuit Verification MCP Server"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")
DEFAULT_PROTOCOL_VERSION = "2025-06-18"
DEFAULT_MAX_REQUEST_BYTES = 1024 * 1024  # 1 MiB

SERVER_INSTRUCTIONS = (
    "FactCircuit provides deterministic, auditable claim-verification tools: "
    "snapshot provenance replay, bounded policy verification, fixed-target "
    "evaluation scoring, paired bootstrap comparison, policy benchmarking, and "
    "cutoff-isolated early-risk packet/invariant validation. None of these tools "
    "fetch live URLs or call external LLM APIs."
)

# JSON-RPC 2.0 error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

_READ_ONLY_ANNOTATIONS = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}


@dataclass(frozen=True)
class HttpResponse:
    """Runtime-agnostic HTTP response returned by the MCP handler."""

    status: int
    headers: dict[str, str]
    body: str = ""


def _json_safe(value: Any) -> Any:
    """Convert nested tuples/dataclasses into strict JSON-native structures."""
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _load_policy_demo_payload() -> dict[str, Any]:
    """Load the bundled v0.1 policy demo fixture in CPython or Python Workers."""
    local_path = Path(__file__).resolve().parents[1] / "newsverify" / "data" / "demo.json"
    if local_path.is_file():
        return json.loads(local_path.read_text(encoding="utf-8"))
    raw = files("newsverify").joinpath("data/demo.json").read_text(encoding="utf-8")
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Tool Definitions (concise descriptions + explicit inputSchema & outputSchema)
# ---------------------------------------------------------------------------

_MATERIAL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "version_id": {"type": "string", "description": "Unique immutable version ID."},
        "url": {"type": "string", "description": "Source URL identifier (never fetched)."},
        "content": {"type": "string", "description": "Verbatim snapshot text."},
        "retrieved_at": {"type": "string", "description": "ISO-8601 UTC retrieval timestamp."},
        "published_at": {"type": ["string", "null"], "description": "Optional ISO-8601 publish timestamp."},
        "available_at": {"type": ["string", "null"], "description": "ISO-8601 availability timestamp for cutoff."},
        "availability_basis": {"type": ["string", "null"], "description": "Audit note for availability_at."},
        "issuer": {"type": ["string", "null"], "description": "Publisher or record issuer label."},
    },
    "required": ["version_id", "url", "content", "retrieved_at"],
    "additionalProperties": True,
}

_TRACE_CONFIG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "max_rounds": {"type": "integer", "minimum": 1},
        "max_documents": {"type": "integer", "minimum": 1},
        "max_decomposition_calls": {"type": "integer", "minimum": 1},
        "reanalyze_existing_versions": {"type": "boolean"},
        "defer_verification_until_provenance_complete": {"type": "boolean"},
    },
    "additionalProperties": False,
}

_VERIFY_EVIDENCE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "claim_id": {"type": "string"},
        "url": {"type": "string"},
        "publisher_group": {"type": "string"},
        "origin_id": {"type": "string"},
        "published_at": {"type": "string"},
        "retrieved_at": {"type": "string"},
        "content": {"type": "string"},
        "quote": {"type": "string"},
        "stance": {"type": "string", "enum": ["supports", "contradicts", "neutral"]},
    },
    "required": [
        "id", "claim_id", "url", "publisher_group", "origin_id",
        "published_at", "retrieved_at", "content", "quote", "stance",
    ],
    "additionalProperties": True,
}

_VERIFY_CONFIG_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "max_rounds": {"type": "integer", "minimum": 1},
        "max_documents": {"type": "integer", "minimum": 1},
        "max_age_hours": {"type": "number", "minimum": 0},
        "min_independent_sources": {"type": "integer", "minimum": 1},
    },
    "additionalProperties": False,
}

_EARLY_RISK_ASSESSMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "Optional structured assessment to validate against FactCircuit provenance invariants.",
    "properties": {
        "claim_scope": {"type": "string", "enum": sorted(CLAIM_SCOPES)},
        "fact_verdict": {"type": "string", "enum": sorted(VERDICTS)},
        "evidence_passage_ids": {"type": "array", "items": {"type": "string"}},
        "independent_authentication": {"type": "boolean"},
        "fraud_risk": {"type": "string", "enum": sorted(RISK_LEVELS)},
        "risk_signals": {"type": "array", "items": {"type": "string"}},
        "rationale": {"type": "string"},
    },
    "required": [
        "claim_scope", "fact_verdict", "evidence_passage_ids",
        "independent_authentication", "fraud_risk", "risk_signals", "rationale",
    ],
    "additionalProperties": False,
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "factcircuit_trace",
        "title": "Trace Evidence Snapshots",
        "description": (
            "Replay immutable evidence rounds through FactCircuit's provenance harness "
            "with cutoff admission, span/hash audit, and budget enforcement. URLs are never fetched."
        ),
        "annotations": _READ_ONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "object",
                    "description": "Claim target with id, text, as_of (ISO-8601), and optional source_version_id.",
                    "properties": {
                        "id": {"type": "string"},
                        "text": {"type": "string"},
                        "as_of": {"type": "string"},
                        "source_version_id": {"type": ["string", "null"]},
                    },
                    "required": ["id", "text", "as_of"],
                    "additionalProperties": True,
                },
                "rounds": {
                    "type": "array",
                    "description": "Ordered retrieval rounds; each round is a list of MaterialVersion objects.",
                    "items": {"type": "array", "items": _MATERIAL_SCHEMA},
                },
                "config": _TRACE_CONFIG_SCHEMA,
            },
            "required": ["target", "rounds"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "schema_version": {"type": "string"},
                "execution_mode": {"type": "string"},
                "provenance_status": {"type": "string"},
                "fact_status": {"type": "string"},
                "decision_status": {"type": "string"},
                "stop_reason": {"type": "string"},
                "assessment_valid": {"type": "boolean"},
                "target": {"type": "object"},
                "config": {"type": "object"},
                "usage": {"type": "object"},
                "eligible_version_ids": {"type": "array", "items": {"type": "string"}},
                "materials": {"type": "array", "items": {"type": "object"}},
                "observations": {"type": "array", "items": {"type": "object"}},
                "fragments": {"type": "array", "items": {"type": "object"}},
                "relations": {"type": "array", "items": {"type": "object"}},
                "origins": {"type": "array", "items": {"type": "object"}},
                "gaps": {"type": "array", "items": {"type": "object"}},
                "resolutions": {"type": "array", "items": {"type": "object"}},
                "errors": {"type": "array", "items": {"type": "object"}},
            },
            "required": [
                "schema_version", "execution_mode", "provenance_status",
                "fact_status", "stop_reason", "assessment_valid", "usage", "errors",
            ],
            "additionalProperties": True,
        },
    },
    {
        "name": "factcircuit_verify",
        "title": "Verify Annotated Evidence Policy",
        "description": (
            "Run the bounded policy verification loop over annotated evidence rounds, "
            "counting independent supporting/contradicting sources with URL deduplication."
        ),
        "annotations": _READ_ONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "claim": {
                    "type": "object",
                    "description": "Claim object with id, text, and timezone-aware ISO as_of.",
                    "properties": {
                        "id": {"type": "string"},
                        "text": {"type": "string"},
                        "as_of": {"type": "string"},
                    },
                    "required": ["id", "text", "as_of"],
                    "additionalProperties": True,
                },
                "rounds": {
                    "type": "array",
                    "description": "Ordered rounds of annotated Evidence items.",
                    "items": {"type": "array", "items": _VERIFY_EVIDENCE_SCHEMA},
                },
                "config": _VERIFY_CONFIG_SCHEMA,
            },
            "required": ["claim", "rounds"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "schema_version": {"type": "string"},
                "claim": {"type": "object"},
                "config": {"type": "object"},
                "status": {"type": "string", "enum": ["supported", "contradicted", "conflicting", "unresolved"]},
                "stop_reason": {"type": "string"},
                "documents_examined": {"type": "integer"},
                "evidence": {"type": "array", "items": {"type": "object"}},
                "rejected": {"type": "array", "items": {"type": "object"}},
                "independent_source_counts": {"type": "object"},
                "source_groups": {"type": "array", "items": {"type": "object"}},
                "rounds": {"type": "array", "items": {"type": "object"}},
                "limitations": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "schema_version", "status", "stop_reason",
                "documents_examined", "independent_source_counts",
            ],
            "additionalProperties": True,
        },
    },
    {
        "name": "factcircuit_score",
        "title": "Score Predictions Against Gold",
        "description": (
            "Score fixed-target predictions against adjudicated gold labels, returning "
            "VP, FR, TR, SR, EN, CA, HFAR with 95% Wilson intervals, confusion matrix, and NVScore."
        ),
        "annotations": _READ_ONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "gold": {
                    "type": "object",
                    "description": "Gold dataset object (schema_version=1, dataset_kind, cases).",
                },
                "predictions": {
                    "type": "object",
                    "description": "Predictions object (schema_version=1, cases matching gold IDs and cutoffs).",
                },
            },
            "required": ["gold", "predictions"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "schema_version": {"type": "integer"},
                "dataset_kind": {"type": "string"},
                "case_count": {"type": "integer"},
                "event_count": {"type": "integer"},
                "metrics": {"type": "object"},
                "diagnostics": {"type": "object"},
                "confusion_matrix": {"type": "object"},
                "aggregate": {"type": "object"},
                "limitations": {"type": "array", "items": {"type": "string"}},
                "cases": {"type": "array", "items": {"type": "object"}},
            },
            "required": [
                "schema_version", "dataset_kind", "case_count",
                "event_count", "metrics", "diagnostics", "confusion_matrix", "aggregate",
            ],
            "additionalProperties": True,
        },
    },
    {
        "name": "factcircuit_compare",
        "title": "Compare Baseline vs Candidate Runs",
        "description": (
            "Run paired event-cluster bootstrap comparison between baseline and candidate "
            "prediction runs under matching declared model/corpus/budget contracts."
        ),
        "annotations": _READ_ONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "gold": {"type": "object", "description": "Adjudicated gold labels object (schema_version=1)."},
                "baseline": {"type": "object", "description": "Baseline prediction run with run metadata & usage."},
                "candidate": {"type": "object", "description": "Candidate prediction run with matching budget."},
                "bootstrap_samples": {
                    "type": "integer",
                    "minimum": 20,
                    "maximum": 10000,
                    "default": 500,
                    "description": "Event-cluster bootstrap resamples (20-10000, default 500).",
                },
                "seed": {"type": "integer", "default": 0, "description": "Deterministic RNG seed (default 0)."},
            },
            "required": ["gold", "baseline", "candidate"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "dataset_kind": {"type": "string"},
                "declared_budgets_match": {"type": "boolean"},
                "model_id": {"type": "string"},
                "corpus_id": {"type": "string"},
                "per_target_budget": {"type": "object"},
                "baseline_name": {"type": "string"},
                "candidate_name": {"type": "string"},
                "bootstrap_samples": {"type": "integer"},
                "seed": {"type": "integer"},
                "event_count": {"type": "integer"},
                "differences": {"type": "object"},
                "conclusion": {"type": "string"},
                "limitations": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "dataset_kind", "declared_budgets_match", "baseline_name",
                "candidate_name", "bootstrap_samples", "event_count", "differences", "conclusion",
            ],
            "additionalProperties": True,
        },
    },
    {
        "name": "factcircuit_benchmark",
        "title": "Run Policy Benchmark Suite",
        "description": (
            "Evaluate a list of annotated policy cases against expected_status, "
            "comparing the multi-round loop against a single-round baseline."
        ),
        "annotations": _READ_ONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "cases": {
                    "type": "array",
                    "minItems": 1,
                    "description": "Nonempty list of benchmark cases (name, expected_status, claim, rounds).",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "expected_status": {
                                "type": "string",
                                "enum": ["supported", "contradicted", "conflicting", "unresolved"],
                            },
                            "claim": {"type": "object"},
                            "rounds": {"type": "array"},
                            "config": _VERIFY_CONFIG_SCHEMA,
                        },
                        "required": ["name", "expected_status", "claim", "rounds"],
                        "additionalProperties": True,
                    },
                },
            },
            "required": ["cases"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "benchmark_type": {"type": "string"},
                "limitations": {"type": "array", "items": {"type": "string"}},
                "case_count": {"type": "integer"},
                "policy_expectations_matched": {"type": "integer"},
                "all_policy_expectations_matched": {"type": "boolean"},
                "results": {"type": "array", "items": {"type": "object"}},
            },
            "required": [
                "benchmark_type", "case_count",
                "policy_expectations_matched", "all_policy_expectations_matched", "results",
            ],
            "additionalProperties": True,
        },
    },
    {
        "name": "factcircuit_early_risk",
        "title": "Early-Risk Packet & Invariant Validator",
        "description": (
            "Build a cutoff-isolated origin passage packet with exact character offsets. "
            "If assessment is supplied, validate provenance-risk invariants and attach exact spans."
        ),
        "annotations": _READ_ONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "object",
                    "description": "Historical target with text, as_of (ISO-8601), and source_version_id.",
                    "properties": {
                        "id": {"type": "string"},
                        "text": {"type": "string"},
                        "as_of": {"type": "string"},
                        "source_version_id": {"type": "string"},
                    },
                    "required": ["text", "as_of", "source_version_id"],
                    "additionalProperties": True,
                },
                "materials": {
                    "type": "array",
                    "minItems": 1,
                    "description": "Candidate material versions; post-cutoff versions are automatically excluded.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "version_id": {"type": "string"},
                            "url": {"type": "string"},
                            "issuer": {"type": "string"},
                            "content": {"type": "string"},
                            "available_at": {"type": "string"},
                            "availability_basis": {"type": "string"},
                        },
                        "required": ["version_id", "content", "available_at"],
                        "additionalProperties": True,
                    },
                },
                "assessment": _EARLY_RISK_ASSESSMENT_SCHEMA,
            },
            "required": ["target", "materials"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "packet": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "object"},
                        "source_inventory": {"type": "array", "items": {"type": "object"}},
                        "origin_passages": {"type": "array", "items": {"type": "object"}},
                        "packet_scope": {"type": "string"},
                    },
                    "required": ["target", "source_inventory", "origin_passages", "packet_scope"],
                },
                "passage_spans": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "passage_id": {"type": "string"},
                            "version_id": {"type": "string"},
                            "start": {"type": "integer"},
                            "end": {"type": "integer"},
                            "quote": {"type": "string"},
                        },
                        "required": ["passage_id", "version_id", "start", "end", "quote"],
                    },
                },
                "excluded_version_ids": {"type": "array", "items": {"type": "string"}},
                "validation": {
                    "type": ["object", "null"],
                    "properties": {
                        "valid": {"type": "boolean"},
                        "assessment": {"type": "object"},
                        "evidence": {"type": "array", "items": {"type": "object"}},
                    },
                },
            },
            "required": ["packet", "passage_spans", "excluded_version_ids", "validation"],
            "additionalProperties": False,
        },
    },
    {
        "name": "factcircuit_demo",
        "title": "Run Bundled FactCircuit Demo",
        "description": (
            "Run a built-in synthetic demo with zero inputs: 'trace' (3-round provenance "
            "walkthrough, default) or 'policy' (v0.1 annotated-evidence replay)."
        ),
        "annotations": _READ_ONLY_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["trace", "policy"],
                    "default": "trace",
                    "description": "Demo mode: 'trace' (default) or 'policy'.",
                },
            },
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["trace", "policy"]},
                "report": {"type": "object"},
            },
            "required": ["mode", "report"],
            "additionalProperties": False,
        },
    },
]

TOOL_NAMES = frozenset(tool["name"] for tool in TOOLS)


# ---------------------------------------------------------------------------
# Tool Execution
# ---------------------------------------------------------------------------

def _require_object(arguments: Any, label: str = "arguments") -> dict[str, Any]:
    if not isinstance(arguments, dict):
        raise ValueError(f"{label} must be a JSON object")
    return arguments


def _check_allowed_keys(data: dict[str, Any], allowed: set[str], required: set[str]) -> None:
    missing = sorted(required - set(data))
    if missing:
        raise ValueError(f"missing required argument(s): {', '.join(missing)}")
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"unknown argument(s): {', '.join(unknown)}")


def execute_tool(name: str, arguments: Any) -> dict[str, Any]:
    """Execute one registered FactCircuit MCP tool and return a JSON-safe object."""
    args = {} if arguments is None else _require_object(arguments)

    if name == "factcircuit_trace":
        _check_allowed_keys(args, {"target", "rounds", "config"}, {"target", "rounds"})
        payload: dict[str, Any] = {"target": args["target"], "rounds": args["rounds"]}
        if "config" in args:
            payload["config"] = args["config"]
        return _json_safe(run_local(payload))

    if name == "factcircuit_verify":
        _check_allowed_keys(args, {"claim", "rounds", "config"}, {"claim", "rounds"})
        payload = {"claim": args["claim"], "rounds": args["rounds"]}
        if "config" in args:
            payload["config"] = args["config"]
        return _json_safe(run_fixture(payload))

    if name == "factcircuit_score":
        _check_allowed_keys(args, {"gold", "predictions"}, {"gold", "predictions"})
        return _json_safe(run_evaluate(args["gold"], args["predictions"]))

    if name == "factcircuit_compare":
        _check_allowed_keys(
            args,
            {"gold", "baseline", "candidate", "bootstrap_samples", "seed"},
            {"gold", "baseline", "candidate"},
        )
        bootstrap_samples = args.get("bootstrap_samples", 500)
        seed = args.get("seed", 0)
        return _json_safe(
            run_compare(
                args["gold"],
                args["baseline"],
                args["candidate"],
                bootstrap_samples=bootstrap_samples,
                seed=seed,
            )
        )

    if name == "factcircuit_benchmark":
        _check_allowed_keys(args, {"cases"}, {"cases"})
        return _json_safe(run_benchmark({"cases": args["cases"]}))

    if name == "factcircuit_early_risk":
        _check_allowed_keys(args, {"target", "materials", "assessment"}, {"target", "materials"})
        case = {"target": args["target"], "materials": args["materials"]}
        packet, passages = build_early_risk_packet(case)
        eligible_ids = {item["version_id"] for item in packet["source_inventory"]}
        excluded_ids = [
            item.get("version_id")
            for item in args["materials"]
            if isinstance(item, dict)
            and isinstance(item.get("version_id"), str)
            and item["version_id"] not in eligible_ids
        ]
        passage_spans = [
            {
                "passage_id": passage.id,
                "version_id": passage.version_id,
                "start": passage.start,
                "end": passage.end,
                "quote": passage.text,
            }
            for passage in passages.values()
        ]
        validation: dict[str, Any] | None = None
        if "assessment" in args and args["assessment"] is not None:
            assessment = args["assessment"]
            validate_early_risk_response(assessment, passages)
            evidence = [
                {
                    "passage_id": passages[pid].id,
                    "version_id": passages[pid].version_id,
                    "start": passages[pid].start,
                    "end": passages[pid].end,
                    "quote": passages[pid].text,
                }
                for pid in assessment["evidence_passage_ids"]
            ]
            validation = {"valid": True, "assessment": assessment, "evidence": evidence}
        return _json_safe(
            {
                "packet": packet,
                "passage_spans": passage_spans,
                "excluded_version_ids": excluded_ids,
                "validation": validation,
            }
        )

    if name == "factcircuit_demo":
        _check_allowed_keys(args, {"mode"}, set())
        mode = args.get("mode", "trace")
        if mode == "trace":
            report = run_trace_demo()
        elif mode == "policy":
            report = run_fixture(_load_policy_demo_payload())
        else:
            raise ValueError("mode must be 'trace' or 'policy'")
        return _json_safe({"mode": mode, "report": report})

    raise KeyError(f"Unknown tool: {name}")


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 & MCP Method Dispatch
# ---------------------------------------------------------------------------

def _rpc_result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _rpc_error(msg_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": msg_id, "error": error}


def _negotiate_protocol_version(requested: Any) -> str:
    if isinstance(requested, str) and requested in SUPPORTED_PROTOCOL_VERSIONS:
        return requested
    return DEFAULT_PROTOCOL_VERSION


def _handle_jsonrpc_message(
    message: Any,
    session_id: str | None,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Handle one JSON-RPC message.

    Returns ``(response_dict_or_none, updated_session_id, negotiated_version)``.
    """
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return _rpc_error(None, INVALID_REQUEST, "Invalid JSON-RPC 2.0 request"), session_id, None

    method = message.get("method")
    if not isinstance(method, str) or not method:
        return _rpc_error(message.get("id"), INVALID_REQUEST, "Missing JSON-RPC method"), session_id, None

    has_id = "id" in message
    msg_id = message.get("id")
    params = message.get("params")
    if params is not None and not isinstance(params, dict):
        if not has_id:
            return None, session_id, None
        return _rpc_error(msg_id, INVALID_PARAMS, "JSON-RPC params must be an object"), session_id, None
    params = params or {}

    # Notifications have no "id" and expect no JSON-RPC response body.
    if not has_id:
        return None, session_id, None

    if method == "initialize":
        negotiated = _negotiate_protocol_version(params.get("protocolVersion"))
        active_session = session_id or uuid.uuid4().hex
        result = {
            "protocolVersion": negotiated,
            "capabilities": {
                "tools": {"listChanged": False},
            },
            "serverInfo": {
                "name": SERVER_NAME,
                "title": SERVER_TITLE,
                "version": __version__,
            },
            "instructions": SERVER_INSTRUCTIONS,
        }
        return _rpc_result(msg_id, result), active_session, negotiated

    if method == "ping":
        return _rpc_result(msg_id, {}), session_id, None

    if method == "tools/list":
        return _rpc_result(msg_id, {"tools": TOOLS}), session_id, None

    if method == "tools/call":
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            return _rpc_error(msg_id, INVALID_PARAMS, "tools/call requires a nonempty tool name"), session_id, None
        if tool_name not in TOOL_NAMES:
            return _rpc_error(msg_id, INVALID_PARAMS, f"Unknown tool: {tool_name}"), session_id, None
        try:
            structured = execute_tool(tool_name, params.get("arguments"))
        except (ValueError, TypeError, KeyError) as exc:
            error_result = {
                "content": [{"type": "text", "text": str(exc)}],
                "isError": True,
            }
            return _rpc_result(msg_id, error_result), session_id, None
        except Exception:
            error_result = {
                "content": [{"type": "text", "text": "Internal tool execution error."}],
                "isError": True,
            }
            return _rpc_result(msg_id, error_result), session_id, None

        tool_result = {
            "content": [
                {"type": "text", "text": json.dumps(structured, ensure_ascii=False, allow_nan=False)},
            ],
            "structuredContent": structured,
            "isError": False,
        }
        return _rpc_result(msg_id, tool_result), session_id, None

    return _rpc_error(msg_id, METHOD_NOT_FOUND, f"Method not found: {method}"), session_id, None


# ---------------------------------------------------------------------------
# HTTP / Streamable HTTP / CORS / Optional Auth Switch
# ---------------------------------------------------------------------------

def _lowercase_headers(headers: Mapping[str, str]) -> dict[str, str]:
    return {k.lower(): v for k, v in headers.items()}


def _valid_session_id(value: str) -> bool:
    return bool(value) and len(value) <= 256 and all(0x21 <= ord(ch) <= 0x7E for ch in value)


def _cors_headers(request_headers: Mapping[str, str], env_config: Mapping[str, Any]) -> dict[str, str]:
    allowed_raw = str(env_config.get("CORS_ALLOWED_ORIGINS") or "*").strip()
    origin = request_headers.get("origin", "").strip()
    allow_origin = "*"
    if allowed_raw != "*":
        allowed_set = {item.strip() for item in allowed_raw.split(",") if item.strip()}
        if origin and origin in allowed_set:
            allow_origin = origin
        else:
            allow_origin = next(iter(sorted(allowed_set)), "*")

    headers = {
        "Access-Control-Allow-Origin": allow_origin,
        "Access-Control-Allow-Methods": "GET, POST, DELETE, OPTIONS",
        "Access-Control-Allow-Headers": (
            "Content-Type, Accept, Authorization, Mcp-Session-Id, "
            "MCP-Protocol-Version, Last-Event-ID"
        ),
        "Access-Control-Expose-Headers": "Mcp-Session-Id, MCP-Protocol-Version",
        "Access-Control-Max-Age": "86400",
    }
    if allow_origin != "*":
        headers["Vary"] = "Origin"
    return headers


def _check_auth(request_headers: Mapping[str, str], env_config: Mapping[str, Any]) -> HttpResponse | None:
    """Optional env/Secret-driven auth toggle. Default AUTH_MODE is 'none'."""
    mode = str(env_config.get("AUTH_MODE") or "none").strip().lower()
    if mode in {"", "none", "disabled", "off"}:
        return None
    if mode != "bearer":
        return HttpResponse(
            status=500,
            headers={"Content-Type": "application/json; charset=utf-8"},
            body=json.dumps({"error": "Invalid AUTH_MODE configuration."}),
        )
    expected = str(env_config.get("MCP_BEARER_TOKEN") or "").strip()
    if not expected:
        return HttpResponse(
            status=503,
            headers={"Content-Type": "application/json; charset=utf-8"},
            body=json.dumps({"error": "Bearer auth is enabled, but MCP_BEARER_TOKEN secret is not configured."}),
        )
    auth_header = request_headers.get("authorization", "").strip()
    prefix = "Bearer "
    if not auth_header.startswith(prefix):
        return HttpResponse(
            status=401,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "WWW-Authenticate": 'Bearer realm="factcircuit-mcp"',
            },
            body=json.dumps({"error": "Missing or invalid Authorization Bearer token."}),
        )
    provided = auth_header[len(prefix):].strip()
    if not provided or not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
        return HttpResponse(
            status=401,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "WWW-Authenticate": 'Bearer realm="factcircuit-mcp"',
            },
            body=json.dumps({"error": "Unauthorized."}),
        )
    return None


def _wants_sse(accept_header: str) -> bool:
    """Return True only when the client prefers SSE over JSON."""
    if not accept_header:
        return False
    lowered = accept_header.lower()
    return "text/event-stream" in lowered and "application/json" not in lowered and "*/*" not in lowered


def _parse_max_bytes(env_config: Mapping[str, Any]) -> int:
    raw = env_config.get("MAX_REQUEST_BYTES")
    if raw is None or raw == "":
        return DEFAULT_MAX_REQUEST_BYTES
    try:
        value = int(raw)
        return value if value > 0 else DEFAULT_MAX_REQUEST_BYTES
    except (TypeError, ValueError):
        return DEFAULT_MAX_REQUEST_BYTES


def handle_http_request(
    method: str,
    path: str,
    headers: Mapping[str, str],
    body: bytes = b"",
    env_config: Mapping[str, Any] | None = None,
) -> HttpResponse:
    """Process one HTTP request for the FactCircuit Streamable HTTP MCP server."""
    env = dict(env_config or {})
    req_headers = _lowercase_headers(headers)
    cors = _cors_headers(req_headers, env)
    upper_method = method.upper()
    clean_path = path.rstrip("/") or "/"

    if upper_method == "OPTIONS":
        return HttpResponse(status=204, headers=cors, body="")

    # Health and discovery endpoints stay public and lightweight.
    if clean_path in {"/", "/health"}:
        if upper_method != "GET":
            return HttpResponse(
                status=405,
                headers={**cors, "Allow": "GET, OPTIONS", "Content-Type": "application/json; charset=utf-8"},
                body=json.dumps({"error": "Method not allowed."}),
            )
        payload = {
            "status": "ok",
            "server": SERVER_NAME,
            "version": __version__,
            "transport": "streamable-http",
            "endpoint": "/mcp",
            "protocol_versions": list(SUPPORTED_PROTOCOL_VERSIONS),
            "tools": [tool["name"] for tool in TOOLS],
            "auth_mode": str(env.get("AUTH_MODE") or "none").strip().lower(),
        }
        return HttpResponse(
            status=200,
            headers={**cors, "Content-Type": "application/json; charset=utf-8"},
            body=json.dumps(payload, ensure_ascii=False),
        )

    if clean_path != "/mcp":
        return HttpResponse(
            status=404,
            headers={**cors, "Content-Type": "application/json; charset=utf-8"},
            body=json.dumps({"error": "Not found. Use /mcp for Streamable HTTP MCP requests or /health."}),
        )

    # Optional auth check (disabled by default when AUTH_MODE="none").
    auth_failure = _check_auth(req_headers, env)
    if auth_failure is not None:
        return HttpResponse(
            status=auth_failure.status,
            headers={**cors, **auth_failure.headers},
            body=auth_failure.body,
        )

    # Validate MCP-Protocol-Version header when provided by client.
    protocol_header = req_headers.get("mcp-protocol-version", "").strip()
    if protocol_header and protocol_header not in SUPPORTED_PROTOCOL_VERSIONS:
        return HttpResponse(
            status=400,
            headers={**cors, "Content-Type": "application/json; charset=utf-8"},
            body=json.dumps(
                _rpc_error(
                    None,
                    INVALID_REQUEST,
                    f"Unsupported MCP-Protocol-Version: {protocol_header}",
                    {"supported": list(SUPPORTED_PROTOCOL_VERSIONS)},
                )
            ),
        )

    if upper_method == "GET":
        # Stateless Streamable HTTP server does not push unsolicited SSE events.
        return HttpResponse(
            status=405,
            headers={
                **cors,
                "Allow": "POST, DELETE, OPTIONS",
                "Content-Type": "application/json; charset=utf-8",
            },
            body=json.dumps({"error": "GET SSE stream not offered on stateless /mcp endpoint; use POST /mcp."}),
        )

    if upper_method == "DELETE":
        return HttpResponse(status=204, headers=cors, body="")

    if upper_method != "POST":
        return HttpResponse(
            status=405,
            headers={
                **cors,
                "Allow": "POST, DELETE, OPTIONS",
                "Content-Type": "application/json; charset=utf-8",
            },
            body=json.dumps({"error": f"Method {upper_method} not allowed on /mcp."}),
        )

    max_bytes = _parse_max_bytes(env)
    if len(body) > max_bytes:
        return HttpResponse(
            status=413,
            headers={**cors, "Content-Type": "application/json; charset=utf-8"},
            body=json.dumps(
                _rpc_error(None, INVALID_REQUEST, f"Request body exceeds {max_bytes} byte limit.")
            ),
        )

    session_id = req_headers.get("mcp-session-id", "").strip() or None
    if session_id is not None and not _valid_session_id(session_id):
        return HttpResponse(
            status=400,
            headers={**cors, "Content-Type": "application/json; charset=utf-8"},
            body=json.dumps(_rpc_error(None, INVALID_REQUEST, "Invalid Mcp-Session-Id header.")),
        )

    try:
        decoded = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return HttpResponse(
            status=400,
            headers={**cors, "Content-Type": "application/json; charset=utf-8"},
            body=json.dumps(_rpc_error(None, PARSE_ERROR, "Malformed JSON payload.")),
        )

    negotiated_version = protocol_header or DEFAULT_PROTOCOL_VERSION

    if isinstance(decoded, list):
        if not decoded:
            return HttpResponse(
                status=400,
                headers={**cors, "Content-Type": "application/json; charset=utf-8"},
                body=json.dumps(_rpc_error(None, INVALID_REQUEST, "Empty JSON-RPC batch.")),
            )
        responses: list[dict[str, Any]] = []
        active_session = session_id
        for item in decoded:
            resp, active_session, ver = _handle_jsonrpc_message(item, active_session)
            if ver:
                negotiated_version = ver
            if resp is not None:
                responses.append(resp)
        if not responses:
            out_headers = {**cors, "MCP-Protocol-Version": negotiated_version}
            if active_session:
                out_headers["Mcp-Session-Id"] = active_session
            return HttpResponse(status=202, headers=out_headers, body="")
        payload_obj: Any = responses
    else:
        resp, active_session, ver = _handle_jsonrpc_message(decoded, session_id)
        if ver:
            negotiated_version = ver
        if resp is None:
            out_headers = {**cors, "MCP-Protocol-Version": negotiated_version}
            if active_session:
                out_headers["Mcp-Session-Id"] = active_session
            return HttpResponse(status=202, headers=out_headers, body="")
        payload_obj = resp

    serialized = json.dumps(payload_obj, ensure_ascii=False, allow_nan=False)
    out_headers = {**cors, "MCP-Protocol-Version": negotiated_version}
    if active_session:
        out_headers["Mcp-Session-Id"] = active_session

    if _wants_sse(req_headers.get("accept", "")):
        out_headers["Content-Type"] = "text/event-stream; charset=utf-8"
        out_headers["Cache-Control"] = "no-cache"
        sse_body = f"event: message\ndata: {serialized}\n\n"
        return HttpResponse(status=200, headers=out_headers, body=sse_body)

    out_headers["Content-Type"] = "application/json; charset=utf-8"
    return HttpResponse(status=200, headers=out_headers, body=serialized)
