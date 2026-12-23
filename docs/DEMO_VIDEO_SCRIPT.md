# MekoTrace: ContextCon Demo Video Script (~3 min 45 sec)

**Target Runtime:** 3 minutes 45 seconds (under ContextCon's 5-minute limit)
**Capture Setup:** 1920x1080 dark-mode browser at `http://127.0.0.1:8080`, plus a terminal split for `pytest`, `eval/run_memory_eval.py`, and `scripts/verify_live_meko.py`.

---

## Scene 1: The Problem with Shared Flat Vector Memory (0:00-0:35)
- **Visual:** Open the MekoTrace Workbench on the `Scenario Runner & Sandbox` tab. Highlight the top status bar (`Mode: Local Meko Engine` or `Mode: Meko MCP` + LLM arbitrator status, active datapack `mekotrace-enterprise-ops`).
- **Voiceover:**
  > "When Billing, SRE, Support, and Compliance agents share a flat vector store, semantic similarity treats an outdated Q1 memo and a new Q3 policy as neighbors. Vector search does not know which rule has higher authority or which one was superseded. A Billing agent can still approve an unauthorized $1,200 refund after Compliance dropped the cap to $500, with no audit trail showing why it acted.
  >
  > I built **MekoTrace** on **YugabyteDB Meko** to add temporal validity chains, a two-stage hybrid contradiction firewall, and counterfactual decision replay."

## Scene 2: Live FinOps Policy Conflict and Two-Stage Hybrid Firewall (0:35-1:30)
- **Visual:** Click **Run Scenario** on **FinOps Refund Policy Conflict & Override**. Show the result banner: `early_feb_1200: executed`, `sept_1200_blocked: blocked`, `sept_350_compliant: executed`, `outcome_changed: true`.
- **Action:** Switch to the **Contradiction Firewall** tab to show the CRITICAL numeric threshold alert (`$1200 usd` vs `$500 usd` compliance policy), the `deterministic` detection badge, and the auto-resolved superseding link from Q1 to Q3.
- **Voiceover:**
  > "Here is the FinOps refund scenario. In February, a Q1 policy allowed auto-refunds up to $1,500, so the Billing agent's $1,200 refund executed cleanly. In September, Compliance writes a higher-authority rule capping EU-West auto-refunds at $500 and promotes it into Meko's shared collective memory via `memory_promote`.
  >
  > MekoTrace stamps `valid_to` on the superseded Q1 rule and links the two versions. Its Stage 1 deterministic pre-filter catches explicit numeric, polarity, and state clashes in milliseconds with zero API cost. When `LLM_API_KEY` is configured, Stage 2 escalates unflagged candidates to an OpenAI, OpenRouter, or Anthropic-compatible semantic LLM arbitrator to catch implicit, paraphrased, and multi-hop policy violations."

## Scene 3: Time-Travel State and Counterfactual Decision Replay (1:30-2:25)
- **Visual:**
  1. Open **Memory Timeline & Time-Travel**. Enter `2026-02-15T00:00:00+00:00` in `as_of` and click **Inspect As-Of**. Only the Q1 `$1,500` rule appears. Click **Live State**: Q1 is marked `SUPERSEDED`, and Q3 is marked `ACTIVE` / promoted KB.
  2. Open **Decision Trace Lineage**. Click the blocked trace to show the parent-child lineage chain, retrieved Meko memories with similarity scores, policy checks, reasoning steps, and the verified SHA-256 artifact hash.
  3. Select the February trace, enter `2026-09-15T00:00:00+00:00`, and click **Replay Selected**. The banner shows `Original: EXECUTED`, `Replayed: BLOCKED (OUTCOME SHIFTED)`.
- **Voiceover:**
  > "Because memories are temporally versioned, jumping back to February 15 shows the exact Q1 state the Billing agent had at the time. Switching back to live state shows Q1 superseded and Q3 active.
  >
  > In Decision Trace Lineage, every decision records its parent trace, retrieved memories, policy checks, and a content-addressed SHA-256 JSON artifact stored via Meko's `artifact_put`. Using Counterfactual Replay, we can re-evaluate February's $1,200 refund against September's policies and verify immediately that the outcome flips from `EXECUTED` to `BLOCKED`."

## Scene 4: YugabyteDB Meko MCP Architecture and Honest 120-Scenario Benchmark (2:25-3:20)
- **Visual:** Open **Verified Eval Benchmarks** showing the 120-scenario comparison table. Briefly show `mekotrace/meko_client.py` (stateful `Mcp-Session-Id` Streamable HTTP MCP client), `mekotrace/semantic_llm.py` (Stage 2 LLM verifier/arbitrator with structured JSON + retries + fallback), and `api/server.py` (`POST /mcp`).
- **Voiceover:**
  > "Under the hood, MekoTrace speaks YugabyteDB Meko's exact Streamable HTTP MCP contract at `/mcp`, handling `Mcp-Session-Id` sessions, remote UUID forwarding on `memory_promote`, `plan` arrays on `conversation_add_message`, and live sync telemetry. MekoTrace also exposes its own `POST /mcp` server endpoint for external agents.
  >
  > On our 120-scenario benchmark (64 core workflows, 24 hard adversarial cases, and 32 unseen implicit paraphrase cases), we report deterministic Stage 1 limits honestly instead of claiming fake 100% accuracy. Stage 1 handles 100% of explicit core and adversarial rules, but catches 73.17% of conflicts overall (0 of 22 implicit semantic or geographic cases) with 99.14% Recall@5 and 73.91% temporal update accuracy vs 65.22% for recency-weighted vector search. That exact gap is why Stage 2 escalates unflagged candidates to the semantic LLM arbitrator when `LLM_API_KEY` is configured."

## Scene 5: Live Meko Cloud Smoke Test, Tests, and Wrap-Up (3:20-3:45)
- **Visual:** Switch to the terminal showing `pytest -v` (54/54 passing) and `python scripts/verify_live_meko.py` verifying live Meko Cloud write, recall, conflict resolution, and audit replay.
- **Voiceover:**
  > "All 54 unit, semantic LLM, MCP wire-contract, adversarial, and API tests pass locally in under three seconds with zero external setup, and `scripts/verify_live_meko.py` checks live Meko Cloud end-to-end in a single command. Thanks for watching."
