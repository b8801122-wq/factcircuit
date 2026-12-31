# FactCircuit Remote MCP Server (Cloudflare Workers)

FactCircuit exposes its deterministic verification, provenance, evaluation, and
early-risk invariant tools as a remote **Model Context Protocol (MCP)** server
running natively on **Cloudflare Python Workers** via **Streamable HTTP**
(`https://factcircuit-mcp.<account>.workers.dev/mcp`).

## Architecture

- **Runtime**: Cloudflare Python Workers (`python_workers` +
  `disable_python_external_sdk`), directly executing the pure standard-library
  `factcircuit` / `newsverify` Python packages with zero third-party runtime
  dependencies.
- **Transport**: MCP **Streamable HTTP** on `/mcp` (supports `2025-11-25`,
  `2025-06-18`, and `2025-03-26`), handling both stateless and
  `Mcp-Session-Id`-tracked clients, `application/json` & `text/event-stream`
  response negotiation, JSON-RPC 2.0 notifications (`202`), batch requests,
  CORS preflight (`OPTIONS`), `GET /mcp` (`405`), and `DELETE /mcp` (`204`).
- **Health endpoint**: `GET /health` returns server metadata, protocol
  versions, active `auth_mode`, and tool names.
- **Bundle isolation**: `wrangler.jsonc` runs `node scripts/build_worker.mjs`
  to stage only `worker.py`, `factcircuit/`, and `newsverify/` (including
  `newsverify/data/demo.json`) into `.wrangler/worker-src/`, keeping
  `reports/`, `experiments/`, `tests/`, and `integrations/` out of the Worker
  bundle (~100 KiB gzipped).

## Exposed MCP Tools

Every tool declares explicit JSON Schema `inputSchema` and `outputSchema`,
returns both `structuredContent` and JSON-serialized `content` text, and is
marked read-only (`factcircuit_cofacts_lookup` and `factcircuit_fetch_snapshot`
are marked `openWorldHint: true`; the remaining 7 tools are offline and
deterministic).

| Tool | Underlying API | Purpose |
| --- | --- | --- |
| `factcircuit_trace` | `newsverify.local.run_local` | Replay immutable evidence rounds with `as_of` cutoff admission, span/hash audit, and budgets. |
| `factcircuit_verify` | `newsverify.cli.run_fixture` | Run the bounded annotated-evidence policy loop with URL canonicalization and independent source counting. |
| `factcircuit_score` | `newsverify.evaluation.evaluate` | Score predictions against adjudicated `gold` (`VP`, `FR`, `TR`, `SR`, `EN`, `CA`, `HFAR`, 95% Wilson CIs, `NVScore`). |
| `factcircuit_compare` | `newsverify.comparison.compare` | Paired event-cluster bootstrap comparison between `baseline` and `candidate` runs under equal budgets. |
| `factcircuit_benchmark` | `newsverify.cli.benchmark` | Run a multi-case policy suite comparing multi-round vs single-pass expectations. |
| `factcircuit_early_risk` | `newsverify.early_risk.build_packet` / `_validate_response` | Build a cutoff-isolated origin passage packet (English & CJK) with exact offsets, and optionally validate an assessment against provenance invariants. |
| `factcircuit_cofacts_lookup` | `factcircuit.web_tools.cofacts_lookup` | Query Cofacts public GraphQL API for community fact-checks and emit FactCircuit-ready `MaterialVersion` snapshots (with optional `as_of` cutoff filtering). |
| `factcircuit_fetch_snapshot` | `factcircuit.web_tools.fetch_url_snapshot` | Safely fetch a public HTTP(S) URL with SSRF protection, bounded redirects, URL canonicalization, HTML text/link extraction, SHA-256 hash, and fail-closed `unreadable` handling. |
| `factcircuit_gate_evidence` | `factcircuit.p2_features.gate_evidence` | Filter and rank passages from long snapshots via Cloudflare Workers AI `@cf/baai/bge-m3` + entity/lexical hybrid scoring (with transparent lexical fallback), cutoff exclusion, and exact offsets. |
| `factcircuit_trace_store` | `factcircuit.p2_features.trace_store_action` | Save, get, list, or delete FactCircuit audit traces in Cloudflare KV (`TRACE_STORE` binding) with SHA-256 integrity hashes and TTL. |
| `factcircuit_demo` | `newsverify.trace_demo.run_demo` / `demo.json` | Zero-input synthetic walkthrough (`mode`: `"trace"` or `"policy"`). |

## Exposed MCP Prompts & Resources

The server exposes `prompts/list` + `prompts/get` for guided workflows and
`resources/list` + `resources/templates/list` + `resources/read` for reading
persisted audit traces:

| Prompt | Arguments | Purpose |
| --- | --- | --- |
| `verify_news_claim` | `claim` (required), `source_url`, `as_of` | 3-node claim decomposition → Cofacts lookup & URL snapshot capture → bge-m3 gating → FactCircuit provenance audit → optional KV archival. |
| `audit_early_risk` | `claim` (required), `as_of` (required), `source_url` | Cutoff-isolated origin passage extraction → assessment → deterministic invariant validation via `factcircuit_early_risk`. |

| Resource URI / Template | Description |
| --- | --- |
| `factcircuit://server/info` | Runtime metadata, active Workers AI / KV bindings, tools, and prompts. |
| `factcircuit://traces/{trace_id}` | Immutable JSON audit trace persisted in Cloudflare KV via `factcircuit_trace_store`. |

## Security, Bindings & Environment Configuration

By default, authentication is **disabled** (`AUTH_MODE = "none"` in
`wrangler.jsonc`) so Gemini or MCP Inspector can connect immediately without
OAuth or token setup. Never commit secrets to `wrangler.jsonc` or source code.

`wrangler.jsonc` declares two Cloudflare bindings without hardcoded account IDs:
- `AI` (`"ai": { "binding": "AI" }`) for Workers AI `@cf/baai/bge-m3`.
- `TRACE_STORE` (`"kv_namespaces": [{ "binding": "TRACE_STORE" }]`) using Wrangler automatic resource provisioning.

| Variable / Secret | Default | Description |
| --- | --- | --- |
| `AUTH_MODE` (var) | `"none"` | Set to `"bearer"` to require `Authorization: Bearer <token>` on `/mcp`. |
| `MCP_BEARER_TOKEN` (secret) | *(unset)* | Required when `AUTH_MODE = "bearer"`; compared in constant time via `hmac.compare_digest`. Fails closed (`503`) if missing while `bearer` is enabled. |
| `CORS_ALLOWED_ORIGINS` (var) | `"*"` | `"*"` or comma-separated allowlist (e.g. `https://gemini.google.com`). |
| `MAX_REQUEST_BYTES` (var) | `"1048576"` | Maximum POST body size in bytes (1 MiB default; returns `413` if exceeded). |
| `COFACTS_API_URL` (var) | `https://api.cofacts.tw/graphql` | Optional override for the Cofacts GraphQL endpoint used by `factcircuit_cofacts_lookup`. |
| `EMBEDDING_MODEL` (var) | `@cf/baai/bge-m3` | Workers AI embedding model used by `factcircuit_gate_evidence`. |
| `TRACE_TTL_SECONDS` (var) | `2592000` | Default KV retention TTL (30 days) for traces saved via `factcircuit_trace_store`. |

To enable Bearer Token authentication later without modifying code:

```bash
# 1. Store the token as a Cloudflare Worker Secret (never in git)
npx wrangler secret put MCP_BEARER_TOKEN

# 2. Switch AUTH_MODE to "bearer" in wrangler.jsonc (or Cloudflare Dashboard -> Variables) and deploy
npx wrangler deploy
```

## Local Development & MCP Inspector Testing

### 1. Run Python unit tests

```bash
python3 -m unittest tests/test_mcp_server.py -v
```

### 2. Start the local Cloudflare Worker

Requires Node.js 20+ (Wrangler runs `node scripts/build_worker.mjs`
automatically). Use `--local` when developing offline without a Cloudflare
login (KV runs locally; `factcircuit_gate_evidence` falls back transparently to
lexical hybrid scoring):

```bash
# Offline local mode (no Cloudflare login required)
npx wrangler dev --local --port 8787

# With remote Workers AI bge-m3 binding (requires `npx wrangler login`)
npx wrangler dev --port 8787
```

Local endpoints:
- Streamable HTTP MCP: `http://127.0.0.1:8787/mcp`
- Health check: `http://127.0.0.1:8787/health`

### 3. Connect with MCP Inspector

In a second terminal:

```bash
npx @modelcontextprotocol/inspector
```

In the MCP Inspector UI:
1. Set **Transport Type** to **Streamable HTTP**.
2. Set **URL** to `http://127.0.0.1:8787/mcp` (or your deployed
   `https://factcircuit-mcp.<account>.workers.dev/mcp`).
3. Click **Connect**, then inspect **Tools -> List Tools** and run
   `factcircuit_demo` (`{"mode": "trace"}`).

## Deployment

### Option A: Wrangler CLI

```bash
npx wrangler login
npx wrangler deploy --dry-run
npx wrangler deploy
```

### Option B: Cloudflare Workers Builds (Git Integration)

1. Open **Cloudflare Dashboard -> Workers & Pages -> Create -> Import a repository**.
2. Connect this GitHub repository.
3. Configure build settings:
   - **Build command**: *(leave empty — `wrangler.jsonc` already defines `build.command`)*
   - **Deploy command**: `npx wrangler deploy`
   - **Root directory**: `/`
4. Click **Save and Deploy**. Future pushes to `main` automatically build and
   publish `https://factcircuit-mcp.<account>.workers.dev/mcp`.

### Option C: GitHub Actions (`.github/workflows/deploy-worker.yml`)

1. In GitHub **Settings -> Secrets and variables -> Actions**, add:
   - `CLOUDFLARE_API_TOKEN` (Workers Scripts: Edit permission)
   - `CLOUDFLARE_ACCOUNT_ID`
2. Go to **Actions -> Deploy Cloudflare MCP Worker -> Run workflow** (supports
   `dry_run: true` to verify bundling without deploying).

## Connecting from Gemini (Custom Connector)

1. Open your Gemini client's custom MCP connector settings.
2. Add a remote **Streamable HTTP** MCP server with URL:
   `https://factcircuit-mcp.<account>.workers.dev/mcp`
3. Leave authentication as **None** (unless you enabled `AUTH_MODE = "bearer"`).
4. Verify Gemini discovers the 7 `factcircuit_*` tools and try invoking
   `factcircuit_demo`.

## Post-Deployment `curl` Verification

Replace `BASE_URL` with `http://127.0.0.1:8787` (local) or
`https://factcircuit-mcp.<account>.workers.dev` (deployed):

```bash
export BASE_URL="https://factcircuit-mcp.<account>.workers.dev"

# 1. Health check
curl -sS "$BASE_URL/health" | python3 -m json.tool

# 2. CORS preflight check
curl -sS -i -X OPTIONS "$BASE_URL/mcp" \
  -H "Origin: https://gemini.google.com"

# 3. MCP initialize (capture Mcp-Session-Id header)
curl -sS -i -X POST "$BASE_URL/mcp" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json, text/event-stream" \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
      "protocolVersion": "2025-06-18",
      "capabilities": {},
      "clientInfo": {"name": "curl-check", "version": "1.0.0"}
    }
  }'

# 4. List tools (stateless call — no session header required)
curl -sS -X POST "$BASE_URL/mcp" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{"jsonrpc": "2.0", "id": 2, "method": "tools/list"}' | python3 -m json.tool

# 5. Call factcircuit_demo
curl -sS -X POST "$BASE_URL/mcp" \
  -H "Content-Type: application/json" \
  -H "Accept: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": 3,
    "method": "tools/call",
    "params": {"name": "factcircuit_demo", "arguments": {"mode": "trace"}}
  }' | python3 -m json.tool
```
