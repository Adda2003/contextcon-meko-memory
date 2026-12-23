# MekoTrace — Auditable Multi-Agent Decision Memory & Contradiction Firewall on YugabyteDB Meko

[![License: MIT](https://img.shields.io/badge/License-MIT-cyan.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![YugabyteDB Meko](https://img.shields.io/badge/Context%20Engine-YugabyteDB%20Meko-purple.svg)](https://github.com/yugabyte/meko)

**MekoTrace** solves one of the most dangerous production failure modes in enterprise multi-agent AI systems: **silent policy contradiction, stale-memory drift, and unverifiable decision provenance**.

When autonomous Billing, SRE, Support, and Compliance agents share flat vector stores, an outdated Q1 memo or a lower-authority agent learning can silently override an active Q3 compliance rule—causing unauthorized refunds, wrong-region failovers, or GDPR violations with no audit trail explaining *why* the agent acted.

Built natively on **YugabyteDB Meko** primitives (Datapacks, Hybrid Context Search, Learnings-to-Promoted Collective Memory, Turn-Attributed Decision Traces, Context Gaps, and Content-Addressed SHA-256 Artifacts), **MekoTrace** turns passive agent memory into an **Active Contradiction Firewall** with **Time-Travel & Counterfactual Decision Replay**.

---

## Architecture

```mermaid
flowchart TD
    Agents["Multi-Agent Workflows\n(Billing · SRE · Compliance · Support)"] --> Engine["MekoTrace Engine"]

    subgraph Firewall["Active Contradiction & Drift Firewall"]
        Claim["NLP Claim Extractor\n(Entity · Attribute · Numeric · Polarity · State)"]
        Check["4-Class Conflict Detector\n(Numeric · Polarity · State · Temporal Stale)"]
        Resolve["Authority & Recency Resolver\n(human_override > compliance_policy >\nverified_promoted > agent_learning)"]
        Claim --> Check --> Resolve
    end

    Engine --> Firewall
    Engine --> Lineage["Decision Trace Lineage DAG\n(Parent -> Child · Policy Checks · SHA-256 Artifact)"]
    Engine --> Replay["Time-Travel & Counterfactual Replay\n(Reconstruct State at Timestamp t)"]

    subgraph MekoLayer["YugabyteDB Meko Context Layer"]
        MCP["Meko Streamable HTTP MCP (/mcp)\nMeko Cloud or Local meko Binary"]
        Local["Embedded Local Meko Engine\n(Zero-Config SQLite + Hybrid Search)"]
        YSQL["YugabyteDB Distributed SQL\n(schema/yugabytedb_schema.sql)"]
    end

    Engine --> MekoLayer
    Engine --> API["FastAPI REST + Dark Interactive Workbench UI"]
```

---

## Deep YugabyteDB Meko Integration

MekoTrace implements and extends the official `yugabyte/meko` MCP & Datapack specification (`MEKO.md`, `src/meko/docs/api.md`):

| Meko Primitive | How MekoTrace Uses It |
|---|---|
| **Datapacks** (`datapack_create`, `datapack_list`) | Isolates enterprise operational memory and evaluation workspaces into governed datapacks (documented in [`MEKO.md`](MEKO.md)). |
| **Typed Temporal Memory** (`memory_add`, `memory_search`) | Stores `episodic`, `semantic`, `procedural`, and `policy` records with `valid_from`, `valid_to`, and `superseded_by` temporal chains. |
| **Learnings → Collective Memory** (`memory_promote`) | Starts agent discoveries as `learning` records and promotes verified policies into shared collective knowledge with elevated firewall authority. |
| **Hybrid Context Search & Token Savings** (`context_search`) | Combines semantic cosine similarity, lexical overlap, and entity/attribute boosting while tracking Meko's exact token-savings formula (`1000/KB + 200/memory` vs raw baseline). |
| **Turn-Attributed Decision Traces** (`conversation_add_message`) | Records every agent decision with `reasoning`, `plan`, retrieved memory IDs & scores, tool calls, rejected alternatives, policy checks, and `parent_trace_id` lineage. |
| **Content-Addressed Audit Artifacts** (`artifact_put`, `artifact_get`) | Archives every `DecisionTrace` as a deterministic, SHA-256-verified JSON artifact for tamper-evident compliance audits. |
| **Context Gaps** (`context_gaps`) | Automatically tracks empty or weak (`score < 0.75`) context searches so operators know where enterprise memory is missing. |

---

## Local Mode vs. Meko Cloud Mode vs. YugabyteDB SQL Mode

Judges can evaluate MekoTrace in **under 10 seconds with zero credentials**, or point it directly at **Meko Cloud (`cloud.mekodata.ai`)** / local `meko` binary / **YugabyteDB YSQL** without changing a single line of code:

| Mode (`MEKO_MODE`) | Required Setup | Storage & Protocol | Best For |
|---|---|---|---|
| **`local`** *(default)* | None (zero external services, zero GPU) | Embedded SQLite Meko-compatible Context Engine (`./data/mekotrace.db`) mirroring all Meko primitives | Instant local judging, CI tests, offline reproducible benchmarks |
| **`mcp`** | `MEKO_MCP_URL` + `MEKO_API_KEY` | Real Streamable HTTP JSON-RPC 2.0 client (`mekotrace/meko_client.py`) calling `https://mcp.mekodata.ai/mcp` or `http://127.0.0.1:7777/mcp` with synchronized local temporal/firewall overlay | Live Meko Cloud / local `meko` multi-agent synchronization |
| **`yugabyte`** | `MEKO_DATABASE_URL` + `schema/yugabytedb_schema.sql` | Distributed PostgreSQL-compatible YugabyteDB YSQL schema | Horizontally scalable enterprise production deployments |

> **Honest Scope Disclosure:** All automated tests (`pytest`) and the 64-scenario benchmark (`results/eval_summary.json`) execute deterministically in `local` mode so results are 100% reproducible without external API keys or network variance. MCP protocol wire compatibility (`application/json` and `text/event-stream` SSE responses, Bearer auth, official tool names) is explicitly verified in `tests/test_mcp_protocol.py`.

---

## Verified Local Evaluation Results (64 Enterprise Scenarios)

Generated deterministically via `python eval/run_memory_eval.py` (saved to [`results/eval_summary.json`](results/eval_summary.json)).

Each scenario seeds **20 enterprise distractors** (cross-domain and in-domain) and evaluates pure **natural-language claim extraction** (zero ground-truth hints passed to `commit_memory` or `record_decision`) across 4 categories: 16 numeric threshold conflicts, 16 polarity/prohibition conflicts, 16 temporal superseding updates, and 16 benign policy-compliant actions.

| Metric | Stateless Baseline | Naive Vector Memory | **MekoTrace (YugabyteDB Meko)** |
|---|---:|---:|---:|
| **Memory Recall@5** | 0.00% | 100.00% | **100.00%** |
| **Contradiction Catch Rate** *(48 conflicts)* | 0.00% | 0.00% | **100.00%** |
| **Benign Compliance Rate** *(16 valid actions)* | 100.00% | 100.00% | **100.00%** |
| **False Positive Rate** | 0.00% | 0.00% | **0.00%** |
| **Temporal Update Accuracy** *(16 updates)* | 0.00% | 0.00% | **100.00%** |
| **Decision Lineage Completeness** | 0.00% | 0.00% | **100.00%** |
| **Meko Context Token Savings** | 0.00% | 0.00% | **89.56%** |
| **Mean Decision Latency** | 0.001 ms | 4.737 ms | **11.702 ms** |
| **P95 Decision Latency** | 0.001 ms | 5.947 ms | **14.113 ms** |

*Why Naive Vector Memory scores 0.00% on Temporal Update Accuracy:* Flat semantic retrieval ranks the superseded Q1 memory #1 because stale actions share high lexical overlap with outdated Q1 values (e.g., `us-west-2` or `$1500`). MekoTrace's temporal `valid_from`/`valid_to` superseding + active contradiction firewall eliminates stale drift completely.

---

## Quickstart (Runs in 10 Seconds)

```bash
# 1. Clone and create virtual environment
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run unit, MCP protocol, and FastAPI integration tests
pytest -v

# 4. Run the deterministic 64-scenario evaluation benchmark
python eval/run_memory_eval.py

# 5. Launch MekoTrace API + Dark Interactive Workbench UI
uvicorn api.server:app --host 127.0.0.1 --port 8080
```

Open **[http://127.0.0.1:8080](http://127.0.0.1:8080)** in your browser to explore:
1. **Scenario Runner & Sandbox** — Run 4 one-click multi-agent enterprise scenarios or submit custom memories and agent decisions.
2. **Memory Timeline & Time-Travel** — Inspect `valid_from` / `valid_to` superseding chains, promote learnings to collective KB, and query exact historical memory snapshots with `as_of`.
3. **Decision Trace Lineage** — Walk parent→child trace graphs, view retrieved memories with similarity scores, verify SHA-256 audit artifacts, and execute 1-click **Counterfactual Replay**.
4. **Contradiction Firewall** — Review detected conflicts and apply human overrides with full audit trail.
5. **Verified Eval Benchmarks** — Inspect the reproducible 64-scenario benchmark comparison.

### Connecting to Live Meko Cloud or Local Meko

Copy `.env.example` to `.env` and set:

```bash
MEKO_MODE=mcp
MEKO_MCP_URL=https://mcp.mekodata.ai/mcp   # or http://127.0.0.1:7777/mcp
MEKO_API_KEY=<your-meko-api-key>
```

---

## Key REST Endpoints

| Endpoint | Description |
|---|---|
| `GET /api/health` | Runtime backend mode (`local` / `mcp` / `yugabyte`) and active datapack status |
| `GET /api/datapacks`, `POST /api/datapacks` | List or create governed Meko datapacks |
| `GET /api/memories`, `POST /api/memories` | List typed memories or commit new memory through Contradiction Firewall |
| `POST /api/memories/{id}/promote` | Promote an agent learning to shared collective memory (`memory_promote`) |
| `GET /api/decisions`, `POST /api/decisions` | List traces or evaluate + record a new immutable `DecisionTrace` |
| `GET /api/decisions/{id}/lineage` | Full ancestor/descendant lineage DAG + SHA-256 artifact verification |
| `POST /api/decisions/{id}/replay` | Temporal / counterfactual decision replay at any `as_of` timestamp |
| `GET /api/contradictions`, `POST /api/contradictions/{id}/resolve` | Inspect contradiction firewall ledger and apply human overrides |
| `GET /api/time-travel?as_of=...` | Reconstruct exact active memory snapshot as of any ISO-8601 timestamp |
| `POST /api/scenarios/{id}/run` | Execute curated FinOps, SRE, Compliance, or Release enterprise scenarios |
| `GET /api/metrics` | Meko context efficiency, token savings, and governance metrics |
| `GET /api/eval/results` | Reproducible JSON summary from `eval/run_memory_eval.py` |

---

## Project Structure

```text
contextcon-meko-memory/
├── MEKO.md                        # Official YugabyteDB Meko datapack manifest
├── README.md                      # Architecture, setup, honest mode matrix & benchmarks
├── LICENSE                        # MIT License
├── requirements.txt               # Minimal pure-Python dependencies
├── .env.example                   # Configuration for local, Meko Cloud MCP, or YugabyteDB
├── schema/
│   └── yugabytedb_schema.sql      # Distributed YSQL/PostgreSQL schema for YugabyteDB
├── mekotrace/
│   ├── models.py                  # Typed Pydantic v2 models (MemoryRecord, DecisionTrace, etc.)
│   ├── embeddings.py              # Deterministic hybrid semantic + lexical + entity retrieval
│   ├── contradiction.py           # NLP claim extractor + 4-class Active Contradiction Firewall
│   ├── meko_client.py             # MekoMCPProtocolClient (/mcp) + LocalMekoStore
│   ├── engine.py                  # Core orchestrator (commit, record, lineage, time-travel, replay)
│   └── scenarios.py               # 4 curated enterprise multi-agent workflows
├── api/
│   └── server.py                  # FastAPI REST backend + static UI mount
├── web/
│   ├── index.html                 # Dark interactive MekoTrace Workbench
│   ├── styles.css
│   └── app.js
├── eval/
│   └── run_memory_eval.py         # Deterministic 64-scenario multi-session benchmark harness
├── results/
│   └── eval_summary.json          # Real verified benchmark output
├── tests/
│   ├── test_mekotrace.py          # Core engine, firewall, temporal & replay unit tests
│   ├── test_mcp_protocol.py       # Official Meko Streamable HTTP MCP protocol tests
│   └── test_api.py                # FastAPI end-to-end integration tests
└── docs/
    └── DEMO_VIDEO_SCRIPT.md       # <4-minute ContextCon walkthrough script
```
