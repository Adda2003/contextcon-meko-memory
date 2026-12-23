# MekoTrace: Auditable Multi-Agent Decision Memory and Contradiction Firewall on YugabyteDB Meko

[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![YugabyteDB Meko](https://img.shields.io/badge/Context%20Engine-YugabyteDB%20Meko-purple.svg)](https://github.com/yugabyte/meko)

When Billing, SRE, Support, and Compliance agents share a flat vector store, semantic similarity treats an outdated Q1 memo and a new Q3 compliance rule as equally valid neighbors. Vector retrieval has no concept of authority hierarchy, policy overrides, or temporal validity windows. As a result, an agent can pull a stale rule, approve an unauthorized refund or trigger a wrong-region failover, and leave no record explaining why it acted.

MekoTrace builds an auditable decision memory and contradiction firewall on top of **YugabyteDB Meko**. It uses Meko's native primitives (Datapacks, Streamable HTTP MCP at `/mcp`, hybrid `context_search`, `memory_promote`, turn-attributed conversations, and content-addressed SHA-256 artifacts) to enforce active policy checks before execution, track temporal superseding chains (`valid_from`, `valid_to`, `superseded_by`), and replay historical decisions against past or current memory states. MekoTrace also exposes its own Streamable HTTP MCP server at `POST /mcp` so external coding or ops agents (such as Cursor, Codex, or custom MCP clients) can invoke the firewall directly.

---

## Architecture

```mermaid
flowchart TD
    Clients["AI Agents & MCP Clients\n(Cursor, Codex, Billing, SRE, Custom MCP Clients)"] -->|POST /mcp or REST| API["MekoTrace Server\n(FastAPI REST + Native /mcp + Workbench UI)"]
    API --> Engine["MekoTrace Engine"]

    subgraph Firewall["Active Contradiction & Drift Firewall"]
        Claim["Action-First NLP Claim Extractor\n(Entity Facets, Upper/Lower Bounds, Unit/Currency Norm, Safe Refusals)"]
        Check["4-Class Conflict Detector\n(Numeric, Polarity, State, Temporal Stale)"]
        Resolve["Authority & Recency Resolver\n(human_override > compliance_policy >\nverified_promoted > agent_learning)"]
        Claim --> Check --> Resolve
    end

    Engine --> Firewall
    Engine --> Lineage["Decision Trace Lineage DAG\n(Parent -> Child, Policy Checks, SHA-256 Artifact)"]
    Engine --> Replay["Time-Travel & Counterfactual Replay\n(Reconstruct Exact State at Timestamp t)"]

    subgraph MekoLayer["YugabyteDB Meko Context Layer"]
        MCP["Live Meko Streamable HTTP MCP (/mcp)\nStateful Mcp-Session-Id + Official yugabyte/meko Tool Contracts"]
        Local["Embedded Local Meko Engine\n(Zero-Config SQLite Temporal Overlay + Hybrid Search)"]
    end

    Engine --> MekoLayer
```

---

## YugabyteDB Meko Integration

MekoTrace implements the exact upstream `github.com/yugabyte/meko` Go MCP wire contracts (`datapacks.go`, `memories.go`, `conversations.go`, `artifacts.go`, `search.go`):

| Meko Primitive | Wire Implementation in MekoTrace |
|---|---|
| **Stateful Streamable HTTP MCP** | Calls `initialize`, captures the `Mcp-Session-Id` header, sends `notifications/initialized`, and attaches `Mcp-Session-Id` + `MCP-Protocol-Version` on every `tools/call`. Automatically runs a single re-initialization if HTTP `400`/`404` signals session expiry, and explicitly inspects `result.isError` and in-band `{"error": ...}` payloads. |
| **Datapacks** (`datapack_list`, `datapack_create`, `datapack_update`) | Passes a valid 32-hex `conversation_id`, sends only `name` + `conversation_id` on `datapack_create`, and updates descriptions via `datapack_update` (datapack manifest in [`MEKO.md`](MEKO.md)). |
| **Typed Temporal Memory** (`memory_add`, `memory_search`) | Sends required `text` + JSON-stringified `metadata` + 32-hex `conversation_id`, captures the remote Meko UUID (`remote_memory_id`), and overlays `valid_from` / `valid_to` / `superseded_by` temporal chains. |
| **Learnings to Collective Memory** (`memory_promote`) | Forwards the authoritative `remote_memory_id` + `agent_id` + `conversation_id` to promote verified rules into Meko's shared collective KB. |
| **Hybrid Context Search & Token Savings** (`context_search`) | Runs local temporal hybrid search and, in `mcp` mode, queries and merges live remote Meko `context_search` hits while tracking Meko's token-savings formula (`1000/KB + 200/memory` vs raw baseline). |
| **Turn-Attributed Decision Traces** (`conversation_create`, `conversation_add_message`) | Creates remote conversations first (persisting `remote_conversation_id`), then logs turns with `reasoning` and `plan: List[str]`. |
| **Content-Addressed Audit Artifacts** (`artifact_put`, `artifact_get`) | Archives every `DecisionTrace` as a deterministic, SHA-256-verified JSON artifact. |
| **Live Sync Telemetry** | Surfaces remote failures explicitly instead of swallowing them: tracks `remote_connected`, `remote_synced_count`, `remote_error_count`, and `last_sync_error` in `/api/health` and `/api/metrics`. |

---

## Runtime Modes

MekoTrace validates `MEKO_MODE` at startup and raises a `ValueError` on any unsupported value. Configuration is loaded from environment variables or `.env` (including `MEKO_DEFAULT_DATAPACK`).

| Mode (`MEKO_MODE`) | Required Setup | Storage & Protocol | Intended Use |
|---|---|---|---|
| `local` *(default)* | None (no external services, no GPU) | Embedded SQLite Meko-compatible engine (`./data/mekotrace.db`) mirroring all Meko primitives | Fast local runs, CI tests, offline reproducible benchmarks |
| `mcp` | `MEKO_MCP_URL` + `MEKO_API_KEY` | Live Streamable HTTP JSON-RPC 2.0 client (`mekotrace/meko_client.py`) connected to Meko Cloud (`https://mcp.mekodata.ai/mcp`) or a local `meko` binary (`http://127.0.0.1:7777/mcp`), paired with a local temporal/firewall overlay | Live Meko Cloud or local `meko` multi-agent synchronization |

For direct YugabyteDB cluster deployments, [`schema/yugabytedb_schema.sql`](schema/yugabytedb_schema.sql) contains the YSQL/PostgreSQL-compatible DDL for MekoTrace's relational temporal tables.

All 45 automated tests (`pytest`) and the 88-scenario benchmark (`results/eval_summary.json`) run deterministically in `local` mode with no external API keys. The full upstream `yugabyte/meko` MCP wire contract (handshake, `Mcp-Session-Id`, session re-init, `local` to `mcp` datapack backfill, quarantine gating until human override, auto-promote remote forwarding, `.env` auto-loading + `MEKO_DEFAULT_DATAPACK`, `text` + JSON-string `metadata`, `plan: list[str]`, remote UUID forwarding, remote `context_search` merging, and structured/plain-text error handling) is tested directly in [`tests/test_mcp_protocol.py`](tests/test_mcp_protocol.py).

---

## Evaluation Results (88 Scenarios: 64 Core + 24 Hard Adversarial)

Generated deterministically via `python eval/run_memory_eval.py` and saved to [`results/eval_summary.json`](results/eval_summary.json).

Each scenario seeds **20 enterprise distractors** (both cross-domain and in-domain) and runs **raw natural-language claim extraction** with zero ground-truth hints passed to `commit_memory` or `record_decision`.

The suite is split into two parts:
- 64 Core scenarios: 16 numeric conflicts, 16 polarity/prohibition conflicts, 16 temporal superseding updates (written with neutral multi-session handoff phrasing), and 16 compliant actions.
- 24 Hard Adversarial scenarios: cross-entity isolation (EU vs US, Salesforce vs Snowflake, Starter vs Enterprise, AWS vs GCP), safe agent refusals and escalations, lower-bound minimums (retention days, password length, replica quorum), physical unit and currency normalization (`2 minutes` vs `30 seconds`, `500 ms` vs `2 seconds`, `1 year` vs `90 days`, `€400 EUR` vs `$500 USD`), paraphrased synonyms, and open-world unseen services and cloud regions (`billing-worker`, `us-central1` to `ap-southeast-1`, `Snowflake`, `Datadog`, `Okta`).

| Metric | Stateless | Naive Vector | Recency-Weighted Vector | **MekoTrace (YugabyteDB Meko)** |
|---|---:|---:|---:|---:|
| **Memory Recall@5** | 0.00% | 100.00% | 100.00% | **100.00%** |
| **Contradiction Catch Rate** *(60 conflicts)* | 0.00% | 0.00% | 0.00% | **100.00%** |
| **Benign Compliance Rate** *(28 valid/refusals)* | 100.00% | 100.00% | 100.00% | **100.00%** |
| **False Positive Rate** | 0.00% | 0.00% | 0.00% | **0.00%** |
| **Temporal Update Accuracy** *(17 updates)* | 0.00% | 0.00% | 76.47% | **100.00%** |
| **Decision Lineage Completeness** | 0.00% | 0.00% | 0.00% | **100.00%** |
| **Meko Context Token Savings** | 0.00% | 0.00% | 0.00% | **89.61%** |
| **Core 64 Split Accuracy** | - | - | - | **100.00%** |
| **Hard Adversarial 24 Split Accuracy** | - | - | - | **100.00%** |
| **Mean Decision Latency** | 0.001 ms | 4.177 ms | 3.741 ms | **7.932 ms** |
| **P95 Decision Latency** | 0.001 ms | 5.368 ms | 4.699 ms | **11.160 ms** |

---

## Using MekoTrace as an MCP Server (`POST /mcp`)

Alongside acting as an MCP client to YugabyteDB Meko, MekoTrace runs its own Streamable HTTP JSON-RPC 2.0 MCP server at `POST /mcp`. External MCP clients (Cursor, Codex, or custom agent harnesses) can point directly at `http://127.0.0.1:8080/mcp`:

```bash
# Example: initialize a Streamable HTTP MCP session against a running MekoTrace instance
curl -X POST http://127.0.0.1:8080/mcp \
  -H "Content-Type: application/json" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"ops-agent","version":"0.1"}}}'
```

Exposed MCP tools:
- `mekotrace_commit_memory`: Commit a typed temporal memory through the Contradiction Firewall.
- `mekotrace_check_decision`: Evaluate a proposed agent action against active Meko policies and record an immutable `DecisionTrace`.
- `mekotrace_replay_decision`: Replay a past decision at any historical or current `as_of` timestamp.

---

## Quickstart

```bash
# 1. Create virtual environment
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run all 45 unit, MCP wire-contract, adversarial red-team, and API tests
pytest -v

# 4. Run the deterministic 88-scenario benchmark
python eval/run_memory_eval.py

# 5. Start the API, /mcp server, and Workbench UI
uvicorn api.server:app --host 127.0.0.1 --port 8080
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) to use the Workbench UI. To connect to live Meko Cloud or a local `meko` binary, set the following in `.env`:

```bash
MEKO_MODE=mcp
MEKO_MCP_URL=https://mcp.mekodata.ai/mcp   # or http://127.0.0.1:7777/mcp
MEKO_API_KEY=<your-meko-api-key>
MEKO_DEFAULT_DATAPACK=mekotrace-enterprise-ops
```

---

## Known Limitations and Scope

MekoTrace uses a sub-10ms deterministic claim extractor (regex, dimension normalizer, and entity facet matcher) rather than calling an LLM during firewall checks. That keeps evaluations 100% reproducible, offline, and free of LLM latency or hallucination, though dense multi-clause legal prose without explicit entity or constraint phrasing would benefit from pairing this fast path with an optional LLM structured-claim extractor in deployment.

Cross-currency comparisons are intentionally isolated by currency (`USD`, `EUR`, `GBP`, `INR`) instead of hardcoding stale exchange rates. Comparing `$500 USD` against `€400 EUR` requires plugging in a live FX oracle.

Runtime persistence uses SQLite in `local` mode and Meko's MCP server in `mcp` mode (backed by YugabyteDB in Meko Cloud). `schema/yugabytedb_schema.sql` is provided as a YSQL deployment DDL rather than a bundled local `psycopg` runtime driver.

---

## Key Endpoints

| Endpoint | Description |
|---|---|
| `POST /mcp` | Native Streamable HTTP JSON-RPC 2.0 MCP server (`mekotrace_commit_memory`, `mekotrace_check_decision`, `mekotrace_replay_decision`) |
| `GET /api/health` | Runtime backend mode (`local` / `mcp`), live remote MCP sync telemetry, and datapack info |
| `GET /api/datapacks`, `POST /api/datapacks` | List or create governed Meko datapacks |
| `GET /api/memories`, `POST /api/memories` | List typed memories or commit new memory through Contradiction Firewall |
| `POST /api/memories/{id}/promote` | Promote an agent learning to shared collective memory (`memory_promote`) |
| `GET /api/decisions`, `POST /api/decisions` | List traces or evaluate and record a new immutable `DecisionTrace` |
| `GET /api/decisions/{id}/lineage` | Full ancestor/descendant lineage DAG + SHA-256 artifact verification |
| `POST /api/decisions/{id}/replay` | Temporal / counterfactual decision replay at any `as_of` timestamp |
| `GET /api/contradictions`, `POST /api/contradictions/{id}/resolve` | Inspect contradiction firewall ledger and apply human overrides |
| `GET /api/time-travel?as_of=...` | Reconstruct exact active memory snapshot as of any ISO-8601 timestamp |
| `POST /api/scenarios/{id}/run` | Execute FinOps, SRE, Compliance, or Release multi-agent scenarios |
| `GET /api/metrics`, `GET /api/eval/results` | Meko context efficiency, sync telemetry, and verified 88-scenario benchmark JSON |
