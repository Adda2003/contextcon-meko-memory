# MekoTrace: ContextCon Demo Video Script (~3 min 40 sec)

**Target Runtime:** 3 minutes 40 seconds (under ContextCon's 5-minute limit)
**Capture Setup:** 1920x1080 dark-mode browser at `http://127.0.0.1:8080`, plus a terminal split for `pytest` and eval output.

---

## Scene 1: The Problem with Shared Flat Vector Memory (0:00-0:35)
- **Visual:** Open the MekoTrace Workbench on the `Scenario Runner & Sandbox` tab. Highlight the top status bar (`Mode: Local Meko Engine`, active datapack `mekotrace-enterprise-ops`).
- **Voiceover:**
  > "When Billing, SRE, Support, and Compliance agents share a flat vector store, semantic similarity treats an outdated Q1 memo and a new Q3 policy as neighbors. Vector search does not know which rule has higher authority or which one was superseded. A Billing agent can still approve an unauthorized $1,200 refund after Compliance dropped the cap to $500, with no audit trail showing why it acted.
  >
  > I built **MekoTrace** on **YugabyteDB Meko** to add temporal validity chains, an active contradiction firewall, and counterfactual decision replay."

## Scene 2: Live FinOps Policy Conflict and Contradiction Firewall (0:35-1:30)
- **Visual:** Click **Run Scenario** on **FinOps Refund Policy Conflict & Override**. Show the result banner: `early_feb_1200: executed`, `sept_1200_blocked: blocked`, `sept_350_compliant: executed`, `outcome_changed: true`.
- **Action:** Switch to the **Contradiction Firewall** tab to show the CRITICAL numeric threshold alert (`$1200 usd` vs `$500 usd` compliance policy) and the auto-resolved superseding link from Q1 to Q3.
- **Voiceover:**
  > "Here is the FinOps refund scenario. In February, a Q1 policy allowed auto-refunds up to $1,500, so the Billing agent's $1,200 refund executed cleanly. In September, Compliance writes a higher-authority rule capping EU-West auto-refunds at $500 and promotes it into Meko's shared collective memory via `memory_promote`.
  >
  > MekoTrace stamps `valid_to` on the superseded Q1 rule and links the two versions. When the Billing agent tries another $1,200 auto-refund in September, the firewall catches the numeric violation and blocks it before execution, while a compliant $350 refund right after still goes through."

## Scene 3: Time-Travel State and Counterfactual Decision Replay (1:30-2:25)
- **Visual:**
  1. Open **Memory Timeline & Time-Travel**. Enter `2026-02-15T00:00:00+00:00` in `as_of` and click **Inspect As-Of**. Only the Q1 `$1,500` rule appears. Click **Live State**: Q1 is marked `SUPERSEDED`, and Q3 is marked `ACTIVE` / promoted KB.
  2. Open **Decision Trace Lineage**. Click the blocked trace to show the parent-child lineage chain, retrieved Meko memories with similarity scores, policy checks, reasoning steps, and the verified SHA-256 artifact hash.
  3. Select the February trace, enter `2026-09-15T00:00:00+00:00`, and click **Replay Selected**. The banner shows `Original: EXECUTED`, `Replayed: BLOCKED (OUTCOME SHIFTED)`.
- **Voiceover:**
  > "Because memories are temporally versioned, jumping back to February 15 shows the exact Q1 state the Billing agent had at the time. Switching back to live state shows Q1 superseded and Q3 active.
  >
  > In Decision Trace Lineage, every decision records its parent trace, retrieved memories, policy checks, and a content-addressed SHA-256 JSON artifact stored via Meko's `artifact_put`. Using Counterfactual Replay, we can re-evaluate February's $1,200 refund against September's policies and verify immediately that the outcome flips from `EXECUTED` to `BLOCKED`."

## Scene 4: YugabyteDB Meko MCP Architecture and 88-Scenario Benchmark (2:25-3:20)
- **Visual:** Open **Verified Eval Benchmarks** showing the 4-system comparison table. Briefly show `mekotrace/meko_client.py` (stateful `Mcp-Session-Id` Streamable HTTP MCP client calling `/mcp` with the 11 official `yugabyte/meko` tools) and `api/server.py` (`POST /mcp` exposing MekoTrace as an MCP server for Cursor, Codex, or custom MCP clients).
- **Voiceover:**
  > "Under the hood, MekoTrace speaks YugabyteDB Meko's exact Streamable HTTP MCP contract at `/mcp`, handling `Mcp-Session-Id` sessions, remote UUID forwarding on `memory_promote`, `plan` arrays on `conversation_add_message`, and live sync telemetry. MekoTrace also exposes its own `POST /mcp` server endpoint so external coding or ops agents like Cursor or Codex can call the firewall directly.
  >
  > On our deterministic 88-scenario benchmark (64 core workflows plus 24 hard adversarial cases covering cross-entity isolation, safe refusals, lower-bound minimums, unit and currency normalization, and unseen services), a recency-weighted vector baseline catches 0.00% of contradictions and gets 76.47% on temporal updates. MekoTrace reaches **100.00% Recall@5**, **100.00% Contradiction Catch Rate** with **0.00% false positives**, **100.00% Benign Compliance**, **100.00% Temporal Update Accuracy**, **100.00% Decision Lineage Completeness**, and **89.61% Meko context token savings** at **7.932 ms** mean latency."

## Scene 5: Tests and Wrap-Up (3:20-3:40)
- **Visual:** Switch to the terminal showing `pytest -v` (45/45 passing) and display the repository URL.
- **Voiceover:**
  > "All 45 unit, MCP wire-contract, adversarial, and API tests pass locally in a few seconds with zero external setup, and switching to live Meko Cloud takes three lines in `.env`. Thanks for watching."
