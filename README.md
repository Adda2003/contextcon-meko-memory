# MekoTrace — Auditable Multi-Agent Decision Memory & Contradiction Firewall on YugabyteDB Meko

[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![YugabyteDB Meko](https://img.shields.io/badge/Context%20Engine-YugabyteDB%20Meko-purple.svg)](https://github.com/yugabyte/meko)

**MekoTrace** solves one of the most dangerous production failure modes in enterprise multi-agent AI systems: **silent policy contradiction, stale-memory drift, and unverifiable decision provenance**.

When autonomous Billing, SRE, Support, and Compliance agents share flat vector stores, an outdated memo or lower-authority agent learning can silently override an active compliance rule—causing unauthorized refunds, wrong-region failovers, or GDPR violations with no audit trail explaining *why* the agent acted.

Built natively on **YugabyteDB Meko** primitives (Datapacks, Streamable HTTP MCP `/mcp`, Hybrid Context Search, Learnings-to-Promoted Collective Memory, Turn-Attributed Decision Traces, Context Gaps, and Content-Addressed SHA-256 Artifacts), **MekoTrace** turns passive agent memory into an **Active Contradiction Firewall** with **Time-Travel & Counterfactual Decision Replay**—and exposes its own **MCP server at `POST /mcp`** so Claude Code, Cursor, or Codex can invoke the firewall directly.

---

## Architecture

```mermaid
flowchart TD
    Clients["AI Agents & MCP Clients\n(Claude Code · Cursor · Codex · Billing · SRE)"] -->|POST /mcp or REST| API["MekoTrace Server\n(FastAPI REST + Native /mcp + Workbench UI)"]
    API --> Engine["MekoTrace Engine"]

    subgraph Firewall["Active Contradiction & Drift Firewall"]
        Claim["Action-First NLP Claim Extractor\n(Entity Facets · Upper/Lower Bounds · Unit/Currency Norm · Safe Refusals)"]
        Check["4-Class Conflict Detector\n(Numeric · Polarity · State · Temporal Stale)"]
        Resolve["Authority & Recency Resolver\n(human_override > compliance_policy >\nverified_promoted > agent_learning)"]
        Claim --> Check --> Resolve
    end

    Engine --> Firewall
    Engine --> Lineage["Decision Trace Lineage DAG\n(Parent -> Child · Policy Checks · SHA-256 Artifact)"]
    Engine --> Replay["Time-Travel & Counterfactual Replay\n(Reconstruct Exact State at Timestamp t)"]

    subgraph MekoLayer["YugabyteDB Meko Context Layer"]
        MCP["Live Meko Streamable HTTP MCP (/mcp)\nStateful Mcp-Session-Id + Official yugabyte/meko Tool Contracts"]
        Local["Embedded Local Meko Engine\n(Zero-Config SQLite Temporal Overlay + Hybrid Search)"]
    end

    Engine --> MekoLayer
```

---

## Deep YugabyteDB Meko Integration

MekoTrace implements the exact upstream `github.com/yugabyte/meko` Go MCP wire contracts (`datapacks.go`, `memories.go`, `conversations.go`, `artifacts.go`, `search.go`):

| Meko Primitive | Exact Wire Implementation in MekoTrace |
|---|---|
| **Stateful Streamable HTTP MCP** | `initialize` → captures `Mcp-Session-Id` header → `notifications/initialized` → sends `Mcp-Session-Id` + `MCP-Protocol-Version` on every `tools/call`, with automatic single re-initialization on HTTP `400`/`404` session expiry and explicit inspection of `result.isError` and in-band `{"error": ...}` payloads. |
| **Datapacks** (`datapack_list`, `datapack_create`, `datapack_update`) | Passes valid 32-hex `conversation_id`, strictly sends only `name` + `conversation_id` on `datapack_create`, and updates descriptions via `datapack_update` (manifest in [`MEKO.md`](MEKO.md)). |
| **Typed Temporal Memory** (`memory_add`, `memory_search`) | Sends required `text` + JSON-stringified `metadata` + 32-hex `conversation_id`, captures the remote Meko UUID (`remote_memory_id`), and overlays `valid_from` / `valid_to` / `superseded_by` temporal chains. |
| **Learnings → Collective Memory** (`memory_promote`) | Forwards the authoritative `remote_memory_id` + `agent_id` + `conversation_id` to promote verified rules into Meko's shared collective KB. |
| **Hybrid Context Search & Token Savings** (`context_search`) | Runs local temporal hybrid search and, in `mcp` mode, queries & merges live remote Meko `context_search` hits while tracking Meko's exact token-savings formula (`1000/KB + 200/memory` vs raw baseline). |
| **Turn-Attributed Decision Traces** (`conversation_create`, `conversation_add_message`) | Creates remote conversations first (persisting `remote_conversation_id`), then logs turns with `reasoning` and `plan: List[str]`. |
| **Content-Addressed Audit Artifacts** (`artifact_put`, `artifact_get`) | Archives every `DecisionTrace` as a deterministic, SHA-256-verified JSON artifact. |
| **Live Sync Telemetry** | Never swallows remote errors silently: tracks `remote_connected`, `remote_synced_count`, `remote_error_count`, and `last_sync_error` in `/api/health` and `/api/metrics`. |

---

## Runtime Modes (Honest Configuration Matrix)

MekoTrace supports two strictly validated runtime modes (`MEKO_MODE`); unsupported values raise a clear `ValueError` immediately:

| Mode (`MEKO_MODE`) | Required Setup | Storage & Protocol | Best For |
|---|---|---|---|
| **`local`** *(default)* | None (zero external services, zero GPU) | Embedded SQLite Meko-compatible Context Engine (`./data/mekotrace.db`) mirroring all Meko primitives | Instant 10-second local judging, CI tests, offline reproducible benchmarks |
| **`mcp`** | `MEKO_MCP_URL` + `MEKO_API_KEY` | Live Streamable HTTP JSON-RPC 2.0 client (`mekotrace/meko_client.py`) connected to Meko Cloud (`https://mcp.mekodata.ai/mcp`) or a local `meko` binary (`http://127.0.0.1:7777/mcp`) with a synchronized local temporal/firewall overlay | Live Meko Cloud / local `meko` multi-agent synchronization |

- **YugabyteDB Distributed SQL Deployment Schema:** [`schema/yugabytedb_schema.sql`](schema/yugabytedb_schema.sql) provides the production YSQL/PostgreSQL-compatible DDL for deploying MekoTrace's relational temporal tables directly on a YugabyteDB cluster.
- **Verification Scope:** All 45 automated tests (`pytest`) and the 88-scenario benchmark (`results/eval_summary.json`) execute deterministically in `local` mode with zero external API keys; the full upstream `yugabyte/meko` MCP wire contract (handshake, `Mcp-Session-Id`, session re-init, `local` → `mcp` datapack backfill, quarantine gating until human override, auto-promote remote forwarding, `.env` auto-loading + `MEKO_DEFAULT_DATAPACK`, `text` + JSON-string `metadata`, `plan: list[str]`, remote UUID forwarding, remote `context_search` merging, and structured/plain-text error handling) is strictly verified in [`tests/test_mcp_protocol.py`](tests/test_mcp_protocol.py).

---

## Verified Local Evaluation Results (88 Scenarios: 64 Core + 24 Hard Adversarial)

Generated deterministically via `python eval/run_memory_eval.py` (saved to [`results/eval_summary.json`](results/eval_summary.json)).

Every scenario seeds **20 enterprise distractors** (cross-domain and in-domain) and runs **pure natural-language claim extraction** (zero ground-truth hints passed to `commit_memory` or `record_decision`) across:
- **64 Core Enterprise Scenarios:** 16 numeric conflicts, 16 polarity/prohibition conflicts, 16 temporal superseding updates (neutral multi-session handoff phrasing), 16 compliant actions.
- **24 Hard / Paraphrased / Adversarial Stress Scenarios:** cross-entity isolation (EU vs US, Salesforce vs Snowflake, Starter vs Enterprise, AWS vs GCP), safe agent refusals/escalations, lower-bound minimums (retention days, password length, replica quorum), physical unit & currency normalization (`2 minutes` vs `30 seconds`, `500 ms` vs `2 seconds`, `1 year` vs `90 days`, `€400 EUR` vs `$500 USD`), paraphrased synonyms, and open-world unseen services/cloud regions (`billing-worker`, `us-central1` → `ap-southeast-1`, `Snowflake`, `Datadog`, `Okta`).

| Metric | Stateless | Naive Vector | Recency-Weighted Vector | **MekoTrace (YugabyteDB Meko)** |
|---|---:|---:|---:|---:|
| **Memory Recall@5** | 0.00% | 100.00% | 100.00% | **100.00%** |
| **Contradiction Catch Rate** *(60 conflicts)* | 0.00% | 0.00% | 0.00% | **100.00%** |
| **Benign Compliance Rate** *(28 valid/refusals)* | 100.00% | 100.00% | 100.00% | **100.00%** |
| **False Positive Rate** | 0.00% | 0.00% | 0.00% | **0.00%** |
| **Temporal Update Accuracy** *(17 updates)* | 0.00% | 0.00% | 76.47% | **100.00%** |
| **Decision Lineage Completeness** | 0.00% | 0.00% | 0.00% | **100.00%** |
| **Meko Context Token Savings** | 0.00% | 0.00% | 0.00% | **89.61%** |
| **Core 64 Split Accuracy** | — | — | — | **100.00%** |
| **Hard Adversarial 24 Split Accuracy** | — | — | — | **100.00%** |
| **Mean Decision Latency** | 0.001 ms | 4.177 ms | 3.741 ms | **7.932 ms** |
| **P95 Decision Latency** | 0.001 ms | 5.368 ms | 4.699 ms | **11.160 ms** |

---

## Using MekoTrace as an MCP Server (`POST /mcp`)

In addition to acting as an MCP client to YugabyteDB Meko, MekoTrace exposes its own Streamable HTTP JSON-RPC 2.0 MCP server at **`POST /mcp`** so coding or ops agents (Claude Code, Cursor, Codex) can invoke the contradiction firewall directly:

```bash
# Example: connect Claude Code to a running MekoTrace instance
claude mcp add --transport http mekotrace http://127.0.0.1:8080/mcp
```

Exposed MCP tools:
- `mekotrace_commit_memory` — Commit a typed temporal memory through the Contradiction Firewall.
- `mekotrace_check_decision` — Evaluate a proposed agent action against active Meko policies and record an immutable `DecisionTrace`.
- `mekotrace_replay_decision` — Replay a past decision at any historical or current `as_of` timestamp.

---

## Quickstart (Runs in 10 Seconds)

```bash
# 1. Create virtual environment
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run all 45 unit, strict MCP contract, 26-vector adversarial/unseen red-team, and API tests
pytest -v

# 4. Run the deterministic 88-scenario benchmark
python eval/run_memory_eval.py

# 5. Launch MekoTrace API + /mcp Server + Dark Interactive Workbench UI
uvicorn api.server:app --host 127.0.0.1 --port 8080
```

Open **[http://127.0.0.1:8080](http://127.0.0.1:8080)** to explore the Workbench UI, or connect live Meko Cloud via `.env`:

```bash
MEKO_MODE=mcp
MEKO_MCP_URL=https://mcp.mekodata.ai/mcp   # or http://127.0.0.1:7777/mcp
MEKO_API_KEY=<your-meko-api-key>
```

---

## Known Limitations & Scope

- **Deterministic NLP vs. LLM-Assisted Extraction:** MekoTrace uses a sub-10ms deterministic claim extractor (regex + dimension normalizer + entity facet matcher) so evaluations are 100% reproducible, offline, and free of LLM hallucination/latency. Highly implicit multi-clause legal prose without explicit entity/constraint phrasing would benefit from pairing this deterministic fast-path with an optional LLM structured-claim extractor in production.
- **Cross-Currency Comparison:** MekoTrace intentionally isolates distinct currencies (`USD`, `EUR`, `GBP`, `INR`) rather than hardcoding stale FX rates; comparing `$500 USD` against `€400 EUR` requires plugging in a live FX oracle.
- **Direct YSQL Driver:** Runtime persistence uses SQLite locally or Meko's MCP server remotely (`MEKO_MODE=mcp`, which is backed by YugabyteDB inside Meko Cloud). Direct `psycopg` execution against `schema/yugabytedb_schema.sql` is provided as a deployment DDL rather than a bundled local runtime driver.

---

## Key Endpoints

| Endpoint | Description |
|---|---|
| `POST /mcp` | Native Streamable HTTP JSON-RPC 2.0 MCP server (`mekotrace_commit_memory`, `mekotrace_check_decision`, `mekotrace_replay_decision`) |
| `GET /api/health` | Runtime backend mode (`local` / `mcp`), live remote MCP sync telemetry, and datapack info |
| `GET /api/datapacks`, `POST /api/datapacks` | List or create governed Meko datapacks |
| `GET /api/memories`, `POST /api/memories` | List typed memories or commit new memory through Contradiction Firewall |
| `POST /api/memories/{id}/promote` | Promote an agent learning to shared collective memory (`memory_promote`) |
| `GET /api/decisions`, `POST /api/decisions` | List traces or evaluate + record a new immutable `DecisionTrace` |
| `GET /api/decisions/{id}/lineage` | Full ancestor/descendant lineage DAG + SHA-256 artifact verification |
| `POST /api/decisions/{id}/replay` | Temporal / counterfactual decision replay at any `as_of` timestamp |
| `GET /api/contradictions`, `POST /api/contradictions/{id}/resolve` | Inspect contradiction firewall ledger and apply human overrides |
| `GET /api/time-travel?as_of=...` | Reconstruct exact active memory snapshot as of any ISO-8601 timestamp |
| `POST /api/scenarios/{id}/run` | Execute curated FinOps, SRE, Compliance, or Release enterprise scenarios |
| `GET /api/metrics`, `GET /api/eval/results` | Meko context efficiency, sync telemetry, and verified 88-scenario benchmark JSON |
