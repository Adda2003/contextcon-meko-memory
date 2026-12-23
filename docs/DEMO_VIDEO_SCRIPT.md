# MekoTrace — ContextCon Demo Video Script (~3 min 45 sec)

**Target Runtime:** 3 minutes 45 seconds (comfortably under ContextCon's 5-minute limit)
**Resolution:** 1920x1080, dark-mode browser window at `http://127.0.0.1:8080` + terminal split for `pytest` / eval output.

---

## Scene 1: The Enterprise Multi-Agent Failure Mode (0:00 – 0:35)
- **Visual:** Show MekoTrace Workbench landing screen (`Scenario Runner & Sandbox` tab) and the clean top KPI strip (`Mode: Local Meko Engine`, active Meko Datapack `mekotrace-enterprise-ops`).
- **Voiceover:**
  > "Enterprise AI agents no longer work alone. Billing, SRE, Support, and Compliance agents act across sessions—and when they share flat vector memory, silent contradictions happen every day. An outdated Q1 memo lets a Billing agent issue an unauthorized $1,200 refund even after Q3 Compliance capped refunds at $500. Worse, nobody can audit *why* the agent acted.
  >
  > Today I'm showing **MekoTrace**—an auditable multi-agent decision memory and active contradiction firewall built on **YugabyteDB Meko**."

## Scene 2: Live FinOps Policy Conflict & Contradiction Firewall (0:35 – 1:30)
- **Visual:** Click **"Run Scenario"** on **FinOps Refund Policy Conflict & Override**. Point to the green result banner showing `early_feb_1200: executed`, `sept_1200_blocked: blocked`, `sept_350_compliant: executed`, `outcome_changed: true`.
- **Action:** Switch to the **Contradiction Firewall** tab to show the CRITICAL numeric threshold alert (`$1200 usd` vs `$500 usd` compliance policy) and the auto-resolved superseding link from Q1 to Q3.
- **Voiceover:**
  > "Watch what happens in one click. In February, a Q1 rule allowed $1,500 auto-refunds, so the Billing agent's $1,200 refund executed cleanly. In September, Compliance commits a higher-authority policy capping EU-West auto-refunds at $500 and promotes it into Meko's shared collective memory.
  >
  > MekoTrace automatically stamps `valid_to` on the superseded Q1 rule and links its lineage. When the Billing agent later tries a $1,200 auto-refund, MekoTrace's **Contradiction Firewall** intercepts it before execution—while still allowing a compliant $350 credit right afterward."

## Scene 3: Time-Travel State & Counterfactual Decision Replay (1:30 – 2:25)
- **Visual:**
  1. Switch to **Memory Timeline & Time-Travel** tab. Enter `2026-02-15T00:00:00+00:00` in the `as_of` box and click **"Inspect As-Of"** → only the Q1 `$1,500` rule appears. Click **"Live State"** → Q1 shows `SUPERSEDED`, Q3 shows `ACTIVE · promoted KB`.
  2. Switch to **Decision Trace Lineage** tab. Click the blocked trace to inspect its **Parent → Child Lineage Chain**, **Retrieved Meko Memories with similarity scores**, **Policy Checks**, **Reasoning Steps**, and **Verified SHA-256 Artifact Hash**.
  3. Click the February trace, enter `2026-09-15T00:00:00+00:00`, and click **"Replay Selected"** → banner highlights `Original: EXECUTED → Replayed: BLOCKED (OUTCOME SHIFTED)`.
- **Voiceover:**
  > "Every memory in MekoTrace is temporally versioned. Time-traveling to February shows the exact Q1 state the agent saw. Returning to live state shows the promoted Q3 policy.
  >
  > In the Decision Trace Lineage tab, every decision is stored as an immutable trace linked to its parent decision, retrieved Meko memories, policy checks, and a content-addressed SHA-256 audit artifact via Meko's `artifact_put`. And with **Counterfactual Replay**, we can replay February's $1,200 refund against September's policy state and immediately prove the outcome flips from `EXECUTED` to `BLOCKED`."

## Scene 4: Deep YugabyteDB Meko MCP Architecture & Verified 88-Scenario Benchmark (2:25 – 3:25)
- **Visual:** Switch to the **Verified Eval Benchmarks** tab showing the 88-scenario 4-system comparison table, then briefly flash `mekotrace/meko_client.py` (stateful `Mcp-Session-Id` Streamable HTTP MCP client calling `/mcp` with exact `yugabyte/meko` tool contracts) and `api/server.py` (`POST /mcp` exposing MekoTrace itself as an MCP server for Claude Code / Cursor).
- **Voiceover:**
  > "Under the hood, MekoTrace speaks YugabyteDB Meko's exact Streamable HTTP MCP protocol at `/mcp`—complete with `Mcp-Session-Id` session management, remote UUID tracking for `memory_promote`, `plan` arrays on `conversation_add_message`, and live sync telemetry. Even better, MekoTrace exposes its own `/mcp` server endpoint so Claude Code or Cursor can call our contradiction firewall directly.
  >
  > On our deterministic 88-scenario benchmark—64 core workflows plus 24 hard adversarial stress tests covering cross-entity isolation, safe agent refusals, lower-bound retention rules, time/currency normalization, and unseen services—even a strong recency-weighted vector baseline catches 0% of contradictions and misses 23.5% of temporal updates. MekoTrace achieves **100% Recall@5**, **100% Contradiction Catch Rate** with **0% false positives**, **100% Temporal Update Accuracy**, **100% Decision Lineage Completeness**, and **89.6% Meko context token savings** at **under 10 milliseconds** mean latency."

## Scene 5: Wrap-Up (3:25 – 3:45)
- **Visual:** Terminal showing `pytest -v` (all tests passing) and GitHub repo URL.
- **Voiceover:**
  > "MekoTrace brings enterprise governance, active contradiction protection, and counterfactual auditability to multi-agent systems on YugabyteDB Meko. Everything is open-source, tested, and ready to run in ten seconds. Thanks for watching!"
