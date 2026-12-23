# MekoTrace: Auditable Multi-Agent Decision Memory and Contradiction Firewall on YugabyteDB Meko

[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![YugabyteDB Meko](https://img.shields.io/badge/Context%20Engine-YugabyteDB%20Meko-purple.svg)](https://github.com/yugabyte/meko)

When Billing, SRE, Support, and Compliance agents share a flat vector store, semantic similarity treats an outdated Q1 memo and a new Q3 compliance rule as equally valid neighbors. Vector retrieval has no concept of authority hierarchy, policy overrides, or temporal validity windows. As a result, an agent can pull a stale rule, approve an unauthorized refund or trigger a wrong-region failover, and leave no record explaining why it acted.

MekoTrace builds an auditable decision memory and two-stage hybrid contradiction firewall on top of **YugabyteDB Meko**. It uses Meko's native primitives (Datapacks, Streamable HTTP MCP at `/mcp`, hybrid `context_search`, `memory_promote`, turn-attributed conversations, and content-addressed SHA-256 artifacts) to enforce active policy checks before execution, track temporal superseding chains (`valid_from`, `valid_to`, `superseded_by`), and replay historical decisions against past or current memory states. MekoTrace also exposes its own Streamable HTTP MCP server at `POST /mcp` so external coding or ops agents (such as Cursor, Codex, or custom MCP clients) can invoke the firewall directly.

---

## Architecture

```mermaid
flowchart TD
    Clients["AI Agents & MCP Clients\n(Cursor, Codex, Billing, SRE, Custom MCP Clients)"] -->|POST /mcp or REST| API["MekoTrace Server\n(FastAPI REST + Native /mcp + Workbench UI)"]
    API --> Engine["MekoTrace Engine"]

    subgraph Firewall["Two-Stage Hybrid Contradiction & Drift Firewall"]
        Claim["Stage 1: Deterministic Pre-Filter\n(Entity Facets, Bounds, Unit/Currency Norm, Safe Refusals,\nNumeric / Polarity / State / Temporal Stale Rules)"]
        LLM["Stage 2: Optional Semantic LLM Arbitrator\n(OpenAI / OpenRouter / Anthropic-Compatible HTTP JSON,\nImplicit, Paraphrased, Multi-Hop & Temporal Conflicts)"]
        Resolve["Authority & Recency Resolver\n(human_override > compliance_policy >\nverified_promoted > agent_learning)"]
        Claim -->|"Unflagged / Non-Blocking Candidates"| LLM
        Claim -->|"Fast-Path Explicit Conflict"| Resolve
        LLM --> Resolve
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

### Two-Stage Hybrid Contradiction Firewall

1. **Stage 1: Deterministic Pre-Filter (`mekotrace/contradiction.py`)**
   - Runs offline with zero API keys in milliseconds per decision.
   - Catches explicit numeric thresholds (upper and lower bounds with unit normalization and currency isolation), polarity reversals, mutually exclusive state/region/version values, and temporal stale references while honoring safe agent refusals and cross-entity boundaries.
   - Short-circuits immediately when an explicit `HIGH` or `CRITICAL` policy violation is detected, avoiding unnecessary LLM calls.
2. **Stage 2: Optional Semantic LLM Verifier and Arbitrator (`mekotrace/semantic_llm.py`)**
   - Activated automatically when `LLM_API_KEY` is set (zero-key graceful fallback to Stage 1 when unset).
   - Supports OpenAI (`/v1/chat/completions`), OpenRouter, and Anthropic (`/v1/messages`) HTTP APIs using only `httpx` (zero extra dependencies), with structured JSON output, candidate-ID allowlisting, confidence gating (`LLM_MIN_CONFIDENCE`), exponential backoff retries on `408/429/5xx` and timeouts, and safe fallback on malformed JSON or upstream API failures.
   - Evaluates shortlisted active memories when Stage 1 finds no explicit slot clash, resolving implicit geographic/residency constraints, separation-of-duties idioms, written-out or ratio-based limits, and paraphrased temporal supersession.
   - Authority hierarchy stays strictly enforced even when the LLM recommends superseding an existing memory: a lower-authority `agent_learning` can never overwrite a `compliance_policy` or `human_override`.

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
| **Live Sync & LLM Telemetry** | Surfaces remote MCP and Stage 2 LLM metrics explicitly instead of swallowing errors: tracks `remote_connected`, `remote_synced_count`, `remote_error_count`, `last_sync_error`, and `semantic_llm` call/retry/fallback stats in `/api/health` and `/api/metrics`. |

---

## Runtime Modes

MekoTrace validates `MEKO_MODE` at startup and raises a `ValueError` on any unsupported value. Configuration is loaded from environment variables or `.env` (including `MEKO_DEFAULT_DATAPACK` and optional `LLM_*` variables).

| Mode (`MEKO_MODE`) | Required Setup | Storage & Protocol | Intended Use |
|---|---|---|---|
| `local` *(default)* | None (no external services, no GPU) | Embedded SQLite Meko-compatible engine (`./data/mekotrace.db`) mirroring all Meko primitives | Fast local runs, CI tests, offline reproducible benchmarks |
| `mcp` | `MEKO_MCP_URL` + `MEKO_API_KEY` | Live Streamable HTTP JSON-RPC 2.0 client (`mekotrace/meko_client.py`) connected to Meko Cloud (`https://mcp.mekodata.ai/mcp`) or a local `meko` binary (`http://127.0.0.1:7777/mcp`), paired with a local temporal/firewall overlay | Live Meko Cloud or local `meko` multi-agent synchronization |

For direct YugabyteDB cluster deployments, [`schema/yugabytedb_schema.sql`](schema/yugabytedb_schema.sql) contains the YSQL/PostgreSQL-compatible DDL for MekoTrace's relational temporal tables.

All 57 automated tests (`pytest`) run deterministically offline with no external API keys. The full upstream `yugabyte/meko` MCP wire contract is tested in [`tests/test_mcp_protocol.py`](tests/test_mcp_protocol.py), and the Stage 2 Semantic LLM layer (OpenAI/OpenRouter/Anthropic wire formats, implicit contradictions, temporal supersession, authority guards, non-contradicting updates, confidence gating, malformed JSON fallback, retries, and error fallback) is tested in [`tests/test_semantic_llm.py`](tests/test_semantic_llm.py).

---

## Honest 120-Scenario Evaluation (64 Core + 24 Hard Adversarial + 32 Unseen Implicit)

Generated deterministically via `python eval/run_memory_eval.py` and saved to [`results/eval_summary.json`](results/eval_summary.json).

Each scenario seeds **20 enterprise distractors** (both cross-domain and in-domain) and runs **raw natural-language claim extraction** with zero ground-truth hints passed to `commit_memory` or `record_decision`.

The suite has three splits:
- **64 Core scenarios**: 16 numeric conflicts, 16 polarity/prohibition conflicts, 16 temporal superseding updates (neutral multi-session handoff phrasing), and 16 compliant actions.
- **24 Hard Adversarial scenarios**: cross-entity isolation (EU vs US, Salesforce vs Snowflake, Starter vs Enterprise, AWS vs GCP), safe agent refusals and escalations, lower-bound minimums (retention days, password length, replica quorum), physical unit and currency normalization (`2 minutes` vs `30 seconds`, `500 ms` vs `2 seconds`, `1 year` vs `90 days`, `€400 EUR` vs `$500 USD`), lexical paraphrases, and open-world unseen services (`billing-worker`, `Snowflake`, `Datadog`, `Okta`).
- **32 Unseen Implicit & Paraphrase scenarios**: 22 implicit/multi-hop/idiomatic conflicts (e.g., EU-resident engineering rule vs Austin, Texas contractor; independent peer review vs self-approving own hotfix PR; 15% annual discount cap vs "three free months on a twelve-month subscription"; late-fee forgiveness paused vs courtesy waiver) plus 10 subtle benign updates and nuanced deferrals. These cases intentionally avoid canonical regex trigger words to measure real Stage 1 limits.

| Metric | Stateless | Naive Vector | Recency-Weighted Vector | **MekoTrace Stage 1 (Deterministic)** |
|---|---:|---:|---:|---:|
| **Memory Recall@5** | 0.00% | 100.00% | 100.00% | **99.14%** |
| **Contradiction Catch Rate** *(82 conflicts)* | 0.00% | 0.00% | 0.00% | **73.17%** *(60/82)* |
| **Benign Compliance Rate** *(38 benign/refusals)* | 100.00% | 100.00% | 100.00% | **100.00%** *(38/38)* |
| **False Positive Rate** | 0.00% | 0.00% | 0.00% | **0.00%** |
| **Temporal Update Accuracy** *(23 updates)* | 0.00% | 0.00% | 65.22% | **73.91%** *(17/23)* |
| **Decision Lineage Completeness** | 0.00% | 0.00% | 0.00% | **100.00%** |
| **Meko Context Token Savings** | 0.00% | 0.00% | 0.00% | **89.58%** |
| **Overall Outcome Accuracy** *(120 scenarios)* | - | - | - | **81.67%** *(98/120)* |
| **Core 64 Split Accuracy** | - | - | - | **100.00%** *(64/64)* |
| **Hard Adversarial 24 Split Accuracy** | - | - | - | **100.00%** *(24/24)* |
| **Unseen Implicit 32 Split Accuracy** | - | - | - | **31.25%** *(10/32; 0/22 implicit conflicts)* |
| **Mean Decision Latency** | 0.002 ms | 11.201 ms | 10.582 ms | **26.190 ms** |
| **P95 Decision Latency** | 0.005 ms | 24.049 ms | 22.873 ms | **49.631 ms** |

### Why Stage 1 Misses 22/82 Conflicts and How Stage 2 Closes the Gap

- **Measured Stage 1 ceiling**: Deterministic slot and regex rules are intentionally high-precision (0.00% FPR on this suite, short-circuiting 60/120 explicit conflicts in milliseconds) and lower-recall on implicit prose (0/22 on the unseen implicit split, giving 73.17% overall catch rate). One arithmetic paraphrase (`IMP-ARITH-01`, "fifteen percent" vs "three free months on a twelve-month subscription") also drops out of local lexical top-5 recall (`99.14%` Recall@5) because it shares almost no surface tokens with the policy.
- **Stage 2 Hybrid Semantic LLM**: Because Stage 1 short-circuits 50.00% of benchmark decisions locally, only unflagged decisions escalate to Stage 2 when `LLM_API_KEY` is configured. Offline runs intentionally report `hybrid_llm_evaluation.status = "skipped_no_api_key"` rather than fabricating mock LLM scores. To run the live Stage 2 comparison against your own OpenAI, OpenRouter, or Anthropic model:

```bash
LLM_API_KEY=<your-key> LLM_MODEL=gpt-4o-mini python eval/run_memory_eval.py --with-llm
```

- **Remaining trade-offs even with Stage 2 enabled**: Live LLM arbitration adds network latency (typically 300-1500 ms per escalated check), incurs token cost, introduces mild nondeterminism on borderline wording, and still depends on top-K retrieval surfacing the relevant policy (which improves when connected to Meko Cloud's dense vector `context_search`). Confidence gating (`LLM_MIN_CONFIDENCE=0.65`, escalating borderline `0.65-0.78` verdicts to `ESCALATED` rather than hard `BLOCKED`) reduces false blocks on ambiguous cases, but does not guarantee zero errors on novel multi-document legal prose.

---

## Live Meko Cloud Verification CLI

Once you have a YugabyteDB Meko Cloud API key, verify live `MEKO_MODE=mcp` connectivity end-to-end (MCP handshake -> datapack creation -> memory write & `memory_promote` -> hybrid recall -> firewall blocking & optional semantic LLM check -> SHA-256 audit artifact & counterfactual replay) in one command:

```bash
MEKO_API_KEY=<your-meko-cloud-key> python scripts/verify_live_meko.py
```

For a local `meko` binary:

```bash
python scripts/verify_live_meko.py --mcp-url http://127.0.0.1:7777/mcp
```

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

# 3. Run all 57 unit, semantic LLM, MCP wire-contract, adversarial, and API tests
pytest -v

# 4. Run the offline 120-scenario deterministic benchmark (add --with-llm with LLM_API_KEY for live Stage 2)
python eval/run_memory_eval.py

# 5. Start the API, /mcp server, and Workbench UI
uvicorn api.server:app --host 127.0.0.1 --port 8080
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) to use the Workbench UI. To connect live Meko Cloud and optional Stage 2 semantic LLM arbitration, set the following in `.env`:

```bash
MEKO_MODE=mcp
MEKO_MCP_URL=https://mcp.mekodata.ai/mcp   # or http://127.0.0.1:7777/mcp
MEKO_API_KEY=<your-meko-api-key>
MEKO_DEFAULT_DATAPACK=mekotrace-enterprise-ops

# Optional Stage 2 Semantic LLM Arbitrator (leave blank for offline deterministic mode)
LLM_API_KEY=<your-openai-openrouter-or-anthropic-key>
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

---

## Known Limitations and Scope

- **Deterministic offline recall ceiling**: Without `LLM_API_KEY`, Stage 1 handles explicit numeric, unit, polarity, and state rules cleanly but misses implicit geographic, arithmetic-ratio, and idiomatic contradictions (73.17% catch rate on the 120-scenario benchmark). Enabling Stage 2 via `LLM_API_KEY` addresses implicit contradictions at the cost of external LLM latency and API spend.
- **Cross-currency isolation**: Currency comparisons (`USD`, `EUR`, `GBP`, `INR`) are intentionally isolated rather than hardcoding stale exchange rates. Comparing `$500 USD` against `€400 EUR` requires plugging in a live FX oracle.
- **Storage driver scope**: Runtime persistence uses SQLite in `local` mode and Meko's MCP server in `mcp` mode (backed by YugabyteDB in Meko Cloud). `schema/yugabytedb_schema.sql` is provided as a YSQL deployment DDL rather than a bundled local `psycopg` runtime driver.

---

## Key Endpoints

| Endpoint | Description |
|---|---|
| `POST /mcp` | Native Streamable HTTP JSON-RPC 2.0 MCP server (`mekotrace_commit_memory`, `mekotrace_check_decision`, `mekotrace_replay_decision`) |
| `GET /api/health` | Runtime backend mode (`local` / `mcp`), live remote MCP sync telemetry, Stage 2 semantic LLM status, and datapack info |
| `GET /api/datapacks`, `POST /api/datapacks` | List or create governed Meko datapacks |
| `GET /api/memories`, `POST /api/memories` | List typed memories or commit new memory through the Hybrid Contradiction Firewall |
| `POST /api/memories/{id}/promote` | Promote an agent learning to shared collective memory (`memory_promote`) |
| `GET /api/decisions`, `POST /api/decisions` | List traces or evaluate and record a new immutable `DecisionTrace` |
| `GET /api/decisions/{id}/lineage` | Full ancestor/descendant lineage DAG + SHA-256 artifact verification |
| `POST /api/decisions/{id}/replay` | Temporal / counterfactual decision replay at any `as_of` timestamp |
| `GET /api/contradictions`, `POST /api/contradictions/{id}/resolve` | Inspect contradiction firewall ledger (with `deterministic` / `semantic_llm` source) and apply human overrides |
| `GET /api/time-travel?as_of=...` | Reconstruct exact active memory snapshot as of any ISO-8601 timestamp |
| `POST /api/scenarios/{id}/run` | Execute FinOps, SRE, Compliance, or Release multi-agent scenarios |
| `GET /api/metrics`, `GET /api/eval/results` | Meko context efficiency, sync telemetry, semantic LLM telemetry, and 120-scenario benchmark JSON |
