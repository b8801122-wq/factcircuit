"""Stateless & session-compatible MCP Streamable HTTP server for FactCircuit.

Implements the Model Context Protocol (Streamable HTTP transport, JSON-RPC 2.0)
using only the Python standard library so it runs natively both in CPython unit
tests and inside Cloudflare Python Workers.
"""

from __future__ import annotations

import asyncio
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

from .p2_features import (
    AsyncEmbedder,
    AsyncKVStore,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_TRACE_TTL_SECONDS,
    TRACE_KEY_PREFIX,
    TRACE_URI_PREFIX,
    gate_evidence,
    trace_store_action,
)
from .web_tools import (
    AsyncFetcher,
    DEFAULT_COFACTS_API_URL,
    cofacts_lookup,
    fetch_url_snapshot,
)

SERVER_NAME = "factcircuit-mcp"
SERVER_TITLE = "FactCircuit Verification MCP Server"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")
DEFAULT_PROTOCOL_VERSION = "2025-06-18"
DEFAULT_MAX_REQUEST_BYTES = 1024 * 1024  # 1 MiB

SERVER_INSTRUCTIONS = (
    "FactCircuit provides auditable claim-verification tools: deterministic "
    "snapshot provenance replay, bounded policy verification, fixed-target "
    "evaluation scoring, paired bootstrap comparison, policy benchmarking, "
    "cutoff-isolated early-risk validation, Workers AI bge-m3 semantic evidence "
    "gating, Cofacts community fact-check lookup, SSRF-hardened URL snapshots, "
    "and KV-backed audit trace persistence (MCP Resources). Use prompts "
    "'verify_news_claim' or 'audit_early_risk' for guided workflows."
)

# JSON-RPC 2.0 error codes
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

_READ_ONLY_LOCAL_ANNOTATIONS = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": True,
    "openWorldHint": False,
}

_READ_ONLY_WEB_ANNOTATIONS = {
    "readOnlyHint": True,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": True,
}

_STATEFUL_STORE_ANNOTATIONS = {
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": False,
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
        "url": {"type": "string", "description": "Source URL identifier."},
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
        "annotations": _READ_ONLY_LOCAL_ANNOTATIONS,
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
        "annotations": _READ_ONLY_LOCAL_ANNOTATIONS,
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
        "annotations": _READ_ONLY_LOCAL_ANNOTATIONS,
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
        "annotations": _READ_ONLY_LOCAL_ANNOTATIONS,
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
        "annotations": _READ_ONLY_LOCAL_ANNOTATIONS,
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
            "Build a cutoff-isolated origin passage packet (English & CJK) with exact offsets. "
            "If assessment is supplied, validate provenance-risk invariants and attach spans."
        ),
        "annotations": _READ_ONLY_LOCAL_ANNOTATIONS,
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
        "name": "factcircuit_cofacts_lookup",
        "title": "Search Cofacts Fact-Check Database",
        "description": (
            "Query Cofacts (Traditional Chinese collaborative fact-check DB) for matching "
            "rumors/replies and return FactCircuit-ready MaterialVersion snapshots."
        ),
        "annotations": _READ_ONLY_WEB_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 2,
                    "maxLength": 2000,
                    "description": "Claim text, forwarded message, or keywords to search in Cofacts.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 10,
                    "default": 5,
                    "description": "Max matching articles to return (1-10, default 5).",
                },
                "as_of": {
                    "type": "string",
                    "description": "Optional ISO-8601 cutoff; replies after as_of are excluded from eligible_materials.",
                },
                "only_replied": {
                    "type": "boolean",
                    "default": False,
                    "description": "If true, keep only articles with at least one community reply.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "query": {"type": "string"},
                "retrieved_at": {"type": "string"},
                "as_of": {"type": ["string", "null"]},
                "total_count": {"type": "integer"},
                "returned_count": {"type": "integer"},
                "verdict_counts": {"type": "object"},
                "articles": {"type": "array", "items": {"type": "object"}},
                "materials": {"type": "array", "items": _MATERIAL_SCHEMA},
                "eligible_materials": {"type": "array", "items": _MATERIAL_SCHEMA},
                "limitations": {"type": "array", "items": {"type": "string"}},
            },
            "required": [
                "source", "query", "retrieved_at", "total_count", "returned_count",
                "verdict_counts", "articles", "materials", "eligible_materials", "limitations",
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "factcircuit_fetch_snapshot",
        "title": "Fetch Immutable URL Snapshot",
        "description": (
            "Safely fetch a public HTTP(S) URL, follow bounded redirects, canonicalize URL, "
            "extract text/links + SHA-256, and emit a FactCircuit MaterialVersion snapshot."
        ),
        "annotations": _READ_ONLY_WEB_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Public http:// or https:// URL to capture."},
                "version_id": {"type": "string", "description": "Optional custom immutable version ID."},
                "issuer": {"type": "string", "description": "Optional publisher label (defaults to host)."},
                "max_chars": {
                    "type": "integer",
                    "minimum": 200,
                    "maximum": 50000,
                    "default": 12000,
                    "description": "Max extracted text chars (200-50000, default 12000).",
                },
                "extract_links": {
                    "type": "boolean",
                    "default": True,
                    "description": "Extract up to 25 canonical outbound citation links.",
                },
            },
            "required": ["url"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "requested_url": {"type": "string"},
                "final_url": {"type": "string"},
                "canonical_url": {"type": "string"},
                "redirect_chain": {"type": "array", "items": {"type": "string"}},
                "http_status": {"type": ["integer", "null"]},
                "content_type": {"type": ["string", "null"]},
                "accessibility_status": {
                    "type": "string",
                    "enum": ["accessible", "unreadable", "unsupported_content_type", "fetch_failed"],
                },
                "accessibility_note": {"type": "string"},
                "retrieved_at": {"type": "string"},
                "title": {"type": ["string", "null"]},
                "description": {"type": ["string", "null"]},
                "published_at": {"type": ["string", "null"]},
                "content_sha256": {"type": ["string", "null"]},
                "truncated": {"type": "boolean"},
                "extracted_links": {"type": "array", "items": {"type": "string"}},
                "material": {"type": ["object", "null"]},
            },
            "required": [
                "requested_url", "final_url", "canonical_url", "redirect_chain",
                "accessibility_status", "accessibility_note", "retrieved_at",
                "truncated", "extracted_links", "material",
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "factcircuit_gate_evidence",
        "title": "Semantic Evidence Gating (bge-m3)",
        "description": (
            "Filter and rank evidence passages from long snapshots using Workers AI "
            "@cf/baai/bge-m3 + entity/lexical hybrid scoring, cutoff exclusion, and exact offsets."
        ),
        "annotations": _READ_ONLY_LOCAL_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "claim": {"type": "string", "minLength": 2, "description": "Target claim to match passages against."},
                "materials": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 20,
                    "description": "Candidate material versions to slice and rank.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "version_id": {"type": "string"},
                            "content": {"type": "string"},
                            "url": {"type": "string"},
                            "issuer": {"type": "string"},
                            "available_at": {"type": "string"},
                        },
                        "required": ["version_id", "content"],
                        "additionalProperties": True,
                    },
                },
                "as_of": {"type": "string", "description": "Optional ISO-8601 cutoff; excludes later materials."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 25, "default": 6},
                "min_score": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.35},
                "use_ai": {
                    "type": "boolean",
                    "default": True,
                    "description": "Use Workers AI @cf/baai/bge-m3 when bound; falls back to lexical hybrid.",
                },
            },
            "required": ["claim", "materials"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "claim": {"type": "string"},
                "as_of": {"type": ["string", "null"]},
                "model": {"type": "string"},
                "scoring_backend": {"type": "string", "enum": ["workers_ai_bge_m3", "lexical_fallback"]},
                "ai_fallback_reason": {"type": ["string", "null"]},
                "total_candidate_passages": {"type": "integer"},
                "kept_count": {"type": "integer"},
                "min_score": {"type": "number"},
                "top_k": {"type": "integer"},
                "excluded_version_ids": {"type": "array", "items": {"type": "string"}},
                "claim_entities": {"type": "array", "items": {"type": "string"}},
                "selected_passages": {"type": "array", "items": {"type": "object"}},
            },
            "required": [
                "claim", "model", "scoring_backend", "total_candidate_passages",
                "kept_count", "excluded_version_ids", "claim_entities", "selected_passages",
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "factcircuit_trace_store",
        "title": "Persist & Retrieve Audit Traces (KV)",
        "description": (
            "Save, get, list, or delete FactCircuit audit trace records in Cloudflare KV "
            "(also readable via MCP Resource URI factcircuit://traces/{trace_id})."
        ),
        "annotations": _STATEFUL_STORE_ANNOTATIONS,
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["save", "get", "list", "delete"],
                    "description": "KV operation to run.",
                },
                "trace_id": {
                    "type": "string",
                    "description": "Trace ID (optional on save; required on get/delete).",
                },
                "report": {
                    "type": "object",
                    "description": "Audit report object to store (required when action='save').",
                },
                "kind": {"type": "string", "default": "audit_trace", "description": "Optional trace category."},
                "claim_text": {"type": "string", "description": "Optional summary claim text."},
                "verdict": {"type": "string", "description": "Optional summary verdict label."},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Optional tags (max 10)."},
                "ttl_seconds": {"type": "integer", "minimum": 60, "maximum": 31536000},
                "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 20},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["save", "get", "list", "delete"]},
                "storage_available": {"type": "boolean"},
                "trace_id": {"type": ["string", "null"]},
                "resource_uri": {"type": ["string", "null"]},
                "saved_at": {"type": ["string", "null"]},
                "ttl_seconds": {"type": ["integer", "null"]},
                "content_sha256": {"type": ["string", "null"]},
                "metadata": {"type": ["object", "null"]},
                "record": {"type": ["object", "null"]},
                "traces": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["action", "storage_available", "traces"],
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
        "annotations": _READ_ONLY_LOCAL_ANNOTATIONS,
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
# MCP Prompts (guided multi-step verification workflows for Gemini / clients)
# ---------------------------------------------------------------------------

PROMPTS: list[dict[str, Any]] = [
    {
        "name": "verify_news_claim",
        "title": "Verify News Claim (3-Node + FactCircuit Loop)",
        "description": (
            "Guide a structured verification loop: decompose atomic claims, query Cofacts "
            "and capture immutable URL snapshots, then audit provenance with FactCircuit."
        ),
        "arguments": [
            {"name": "claim", "description": "Claim or forwarded message to verify.", "required": True},
            {"name": "source_url", "description": "Optional article or post URL to snapshot.", "required": False},
            {"name": "as_of", "description": "Optional ISO-8601 UTC cutoff timestamp.", "required": False},
        ],
    },
    {
        "name": "audit_early_risk",
        "title": "Audit Historical Provenance & Early Risk",
        "description": (
            "Run a cutoff-isolated early-risk provenance audit with exact passage offsets "
            "and deterministic invariant validation via factcircuit_early_risk."
        ),
        "arguments": [
            {"name": "claim", "description": "Exact historical claim to evaluate.", "required": True},
            {"name": "as_of", "description": "Required ISO-8601 UTC cutoff timestamp.", "required": True},
            {"name": "source_url", "description": "Optional origin URL to snapshot first.", "required": False},
        ],
    },
]

PROMPT_NAMES = frozenset(prompt["name"] for prompt in PROMPTS)


def _render_prompt(name: str, arguments: Any) -> dict[str, Any]:
    args = {} if arguments is None else _require_object(arguments, "arguments")
    if name == "verify_news_claim":
        claim = args.get("claim")
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("verify_news_claim requires a nonempty 'claim' argument")
        source_url = args.get("source_url")
        as_of = args.get("as_of")
        url_step = (
            f"Call `factcircuit_fetch_snapshot` on `{source_url}` to capture an immutable snapshot "
            "and inspect `extracted_links` for upstream primary sources."
            if isinstance(source_url, str) and source_url.strip()
            else "If the claim references any URL, call `factcircuit_fetch_snapshot` to capture immutable snapshots."
        )
        cutoff_line = f"Respect the historical cutoff `as_of`: `{as_of}`." if as_of else "Use the current UTC timestamp as `as_of`."
        text = (
            f"Verify the following claim using FactCircuit's auditable evidence loop:\n\n"
            f"CLAIM: {claim.strip()}\n{cutoff_line}\n\n"
            "Follow these steps in order:\n"
            "1. **Atomic Claim Decomposition**: Separate verifiable factual assertions from subjective opinions. "
            "Preserve exact actors, numbers, units, dates, and negations.\n"
            "2. **Evidence Acquisition**:\n"
            "   - If the claim is Chinese or Taiwan-related, call `factcircuit_cofacts_lookup` to retrieve existing "
            "Cofacts community fact-checks and references.\n"
            f"   - {url_step}\n"
            "   - Treat unreadable/403/410 pages as missing evidence, never as proof of deletion or falsity.\n"
            "3. **Evidence Gating & Provenance Audit**: For long snapshots, call `factcircuit_gate_evidence` "
            "(Workers AI bge-m3 + entity filter) to extract Top-K exact-offset passages before passing "
            "snapshots into `factcircuit_trace` or `factcircuit_verify`. Do not count syndicated copies "
            "sharing the same origin as independent sources.\n"
            "4. **Report & Optional Archival**: State the verdict (`supported`, `contradicted`, `conflicting`, "
            "`unresolved`, or note if purely opinion), cite exact quoted passages with `version_id` and `url`, "
            "list open gaps, and optionally archive the audit trace via `factcircuit_trace_store`."
        )
        return {
            "description": "Guided 3-node + FactCircuit provenance verification workflow.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    if name == "audit_early_risk":
        claim = args.get("claim")
        as_of = args.get("as_of")
        if not isinstance(claim, str) or not claim.strip():
            raise ValueError("audit_early_risk requires a nonempty 'claim' argument")
        if not isinstance(as_of, str) or not as_of.strip():
            raise ValueError("audit_early_risk requires a nonempty 'as_of' ISO-8601 timestamp")
        source_url = args.get("source_url")
        snapshot_hint = (
            f"1. Call `factcircuit_fetch_snapshot` on `{source_url}` to obtain the origin `material`.\n"
            if isinstance(source_url, str) and source_url.strip()
            else "1. Gather the candidate `materials` list with exact `available_at` timestamps.\n"
        )
        text = (
            f"Run a cutoff-isolated early-risk provenance audit:\n\n"
            f"CLAIM: {claim.strip()}\n"
            f"CUTOFF (as_of): {as_of.strip()}\n\n"
            f"{snapshot_hint}"
            "2. Call `factcircuit_early_risk` WITHOUT `assessment` to generate the cutoff-filtered "
            "`origin_passages` and exact `passage_spans`.\n"
            "3. Evaluate ONLY the returned `origin_passages` and `source_inventory` (never post-cutoff facts): "
            "classify `claim_scope` (`source_attribution`, `real_world_provenance`, or `other_factual`), "
            "whether `independent_authentication` exists, `fact_verdict`, `fraud_risk`, and cite `evidence_passage_ids`.\n"
            "4. Re-call `factcircuit_early_risk` WITH your `assessment` object so FactCircuit deterministically "
            "verifies all provenance-risk invariants and attaches exact character spans."
        )
        return {
            "description": "Guided cutoff-isolated early-risk screening with invariant validation.",
            "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
        }

    raise KeyError(f"Unknown prompt: {name}")


# ---------------------------------------------------------------------------
# MCP Resources (KV-backed saved audit traces + server info)
# ---------------------------------------------------------------------------

SERVER_INFO_URI = "factcircuit://server/info"
RESOURCE_TEMPLATES: list[dict[str, Any]] = [
    {
        "uriTemplate": f"{TRACE_URI_PREFIX}{{trace_id}}",
        "name": "FactCircuit Audit Trace",
        "title": "Saved FactCircuit Audit Trace",
        "description": "Immutable JSON audit trace saved in Cloudflare KV via factcircuit_trace_store.",
        "mimeType": "application/json",
    },
]


async def _list_resources(kv_store: AsyncKVStore | None) -> list[dict[str, Any]]:
    resources: list[dict[str, Any]] = [
        {
            "uri": SERVER_INFO_URI,
            "name": "server-info",
            "title": "FactCircuit MCP Server Info",
            "description": "Runtime metadata, active bindings (Workers AI / KV), tools, and prompts.",
            "mimeType": "application/json",
        }
    ]
    if kv_store is not None:
        entries = await kv_store.list_keys(prefix=TRACE_KEY_PREFIX, limit=50)
        for entry in entries:
            tid = entry.name[len(TRACE_KEY_PREFIX):]
            meta = entry.metadata or {}
            verdict = meta.get("verdict") or "recorded"
            claim_preview = meta.get("claim_text") or meta.get("kind") or "Saved audit trace"
            resources.append({
                "uri": f"{TRACE_URI_PREFIX}{tid}",
                "name": tid,
                "title": f"Trace {tid} ({verdict})",
                "description": str(claim_preview)[:160],
                "mimeType": "application/json",
            })
    return resources


async def _read_resource(
    uri: str,
    *,
    env_config: Mapping[str, Any],
    embedder: AsyncEmbedder | None,
    kv_store: AsyncKVStore | None,
) -> dict[str, Any]:
    if uri == SERVER_INFO_URI:
        info = {
            "server": SERVER_NAME,
            "version": __version__,
            "transport": "streamable-http",
            "endpoint": "/mcp",
            "tools": [tool["name"] for tool in TOOLS],
            "prompts": [prompt["name"] for prompt in PROMPTS],
            "resource_templates": [tpl["uriTemplate"] for tpl in RESOURCE_TEMPLATES],
            "capabilities": {
                "workers_ai_bound": embedder is not None,
                "kv_trace_store_bound": kv_store is not None,
                "embedding_model": str(env_config.get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL),
            },
        }
        return {
            "contents": [
                {
                    "uri": SERVER_INFO_URI,
                    "mimeType": "application/json",
                    "text": json.dumps(info, ensure_ascii=False, allow_nan=False),
                }
            ]
        }

    if uri.startswith(TRACE_URI_PREFIX):
        trace_id = uri[len(TRACE_URI_PREFIX):]
        result = await trace_store_action("get", store=kv_store, trace_id=trace_id)
        return {
            "contents": [
                {
                    "uri": uri,
                    "mimeType": "application/json",
                    "text": json.dumps(result["record"], ensure_ascii=False, allow_nan=False),
                }
            ]
        }

    raise ValueError(f"Unknown resource URI: {uri}")


# ---------------------------------------------------------------------------
# Tool Execution (sync + async)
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
    """Execute one deterministic local FactCircuit MCP tool."""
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


def _parse_default_ttl(env_config: Mapping[str, Any]) -> int:
    raw = env_config.get("TRACE_TTL_SECONDS")
    if raw is None or raw == "":
        return DEFAULT_TRACE_TTL_SECONDS
    try:
        value = int(raw)
        return value if value >= 60 else DEFAULT_TRACE_TTL_SECONDS
    except (TypeError, ValueError):
        return DEFAULT_TRACE_TTL_SECONDS


async def execute_tool_async(
    name: str,
    arguments: Any,
    *,
    env_config: Mapping[str, Any] | None = None,
    fetcher: AsyncFetcher | None = None,
    embedder: AsyncEmbedder | None = None,
    kv_store: AsyncKVStore | None = None,
) -> dict[str, Any]:
    """Execute any registered FactCircuit MCP tool (local, web, AI, or KV)."""
    args = {} if arguments is None else _require_object(arguments)
    env = dict(env_config or {})

    if name == "factcircuit_cofacts_lookup":
        _check_allowed_keys(args, {"query", "limit", "as_of", "only_replied"}, {"query"})
        api_url = str(env.get("COFACTS_API_URL") or DEFAULT_COFACTS_API_URL).strip()
        result = await cofacts_lookup(
            args["query"],
            limit=args.get("limit", 5),
            as_of=args.get("as_of"),
            only_replied=args.get("only_replied", False),
            api_url=api_url,
            fetcher=fetcher,
        )
        return _json_safe(result)

    if name == "factcircuit_fetch_snapshot":
        _check_allowed_keys(args, {"url", "version_id", "issuer", "max_chars", "extract_links"}, {"url"})
        result = await fetch_url_snapshot(
            args["url"],
            version_id=args.get("version_id"),
            issuer=args.get("issuer"),
            max_chars=args.get("max_chars", 12000),
            extract_links=args.get("extract_links", True),
            fetcher=fetcher,
        )
        return _json_safe(result)

    if name == "factcircuit_gate_evidence":
        _check_allowed_keys(
            args,
            {"claim", "materials", "as_of", "top_k", "min_score", "use_ai"},
            {"claim", "materials"},
        )
        model = str(env.get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL).strip()
        result = await gate_evidence(
            args["claim"],
            args["materials"],
            as_of=args.get("as_of"),
            top_k=args.get("top_k", 6),
            min_score=args.get("min_score", 0.35),
            use_ai=args.get("use_ai", True),
            model=model,
            embedder=embedder,
        )
        return _json_safe(result)

    if name == "factcircuit_trace_store":
        _check_allowed_keys(
            args,
            {"action", "trace_id", "report", "kind", "claim_text", "verdict", "tags", "ttl_seconds", "limit"},
            {"action"},
        )
        result = await trace_store_action(
            args["action"],
            store=kv_store,
            trace_id=args.get("trace_id"),
            report=args.get("report"),
            kind=args.get("kind", "audit_trace"),
            claim_text=args.get("claim_text"),
            verdict=args.get("verdict"),
            tags=args.get("tags"),
            ttl_seconds=args.get("ttl_seconds"),
            limit=args.get("limit", 20),
            default_ttl=_parse_default_ttl(env),
        )
        return _json_safe(result)

    return execute_tool(name, args)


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


async def _handle_jsonrpc_message_async(
    message: Any,
    session_id: str | None,
    *,
    env_config: Mapping[str, Any],
    fetcher: AsyncFetcher | None,
    embedder: AsyncEmbedder | None,
    kv_store: AsyncKVStore | None,
) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Handle one JSON-RPC message asynchronously.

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
                "prompts": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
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
            structured = await execute_tool_async(
                tool_name,
                params.get("arguments"),
                env_config=env_config,
                fetcher=fetcher,
                embedder=embedder,
                kv_store=kv_store,
            )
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

    if method == "prompts/list":
        return _rpc_result(msg_id, {"prompts": PROMPTS}), session_id, None

    if method == "prompts/get":
        prompt_name = params.get("name")
        if not isinstance(prompt_name, str) or not prompt_name:
            return _rpc_error(msg_id, INVALID_PARAMS, "prompts/get requires a nonempty prompt name"), session_id, None
        if prompt_name not in PROMPT_NAMES:
            return _rpc_error(msg_id, INVALID_PARAMS, f"Unknown prompt: {prompt_name}"), session_id, None
        try:
            prompt_result = _render_prompt(prompt_name, params.get("arguments"))
        except (ValueError, TypeError, KeyError) as exc:
            return _rpc_error(msg_id, INVALID_PARAMS, str(exc)), session_id, None
        return _rpc_result(msg_id, prompt_result), session_id, None

    if method == "resources/list":
        resources = await _list_resources(kv_store)
        return _rpc_result(msg_id, {"resources": resources}), session_id, None

    if method == "resources/templates/list":
        return _rpc_result(msg_id, {"resourceTemplates": RESOURCE_TEMPLATES}), session_id, None

    if method == "resources/read":
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri.strip():
            return _rpc_error(msg_id, INVALID_PARAMS, "resources/read requires a nonempty uri"), session_id, None
        try:
            resource_result = await _read_resource(
                uri.strip(),
                env_config=env_config,
                embedder=embedder,
                kv_store=kv_store,
            )
        except (ValueError, TypeError, KeyError) as exc:
            return _rpc_error(msg_id, INVALID_PARAMS, str(exc)), session_id, None
        return _rpc_result(msg_id, resource_result), session_id, None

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


async def handle_http_request_async(
    method: str,
    path: str,
    headers: Mapping[str, str],
    body: bytes = b"",
    env_config: Mapping[str, Any] | None = None,
    fetcher: AsyncFetcher | None = None,
    embedder: AsyncEmbedder | None = None,
    kv_store: AsyncKVStore | None = None,
) -> HttpResponse:
    """Process one HTTP request asynchronously for the Streamable HTTP MCP server."""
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
            "prompts": [prompt["name"] for prompt in PROMPTS],
            "resource_templates": [tpl["uriTemplate"] for tpl in RESOURCE_TEMPLATES],
            "capabilities": {
                "workers_ai_bound": embedder is not None,
                "kv_trace_store_bound": kv_store is not None,
                "embedding_model": str(env.get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL),
            },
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
            resp, active_session, ver = await _handle_jsonrpc_message_async(
                item,
                active_session,
                env_config=env,
                fetcher=fetcher,
                embedder=embedder,
                kv_store=kv_store,
            )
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
        resp, active_session, ver = await _handle_jsonrpc_message_async(
            decoded,
            session_id,
            env_config=env,
            fetcher=fetcher,
            embedder=embedder,
            kv_store=kv_store,
        )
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


def handle_http_request(
    method: str,
    path: str,
    headers: Mapping[str, str],
    body: bytes = b"",
    env_config: Mapping[str, Any] | None = None,
    fetcher: AsyncFetcher | None = None,
    embedder: AsyncEmbedder | None = None,
    kv_store: AsyncKVStore | None = None,
) -> HttpResponse:
    """Synchronous convenience wrapper for CPython tests and scripts."""
    return asyncio.run(
        handle_http_request_async(
            method=method,
            path=path,
            headers=headers,
            body=body,
            env_config=env_config,
            fetcher=fetcher,
            embedder=embedder,
            kv_store=kv_store,
        )
    )
