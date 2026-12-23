"""Live YugabyteDB Meko Cloud MCP Verification CLI for MekoTrace.

Runs a 1-command end-to-end smoke test against live Meko Cloud (or local `meko` binary)
over Streamable HTTP MCP (`/mcp`):
  1. MCP handshake (`initialize` + `Mcp-Session-Id` + `notifications/initialized`) & datapack creation
  2. Write + promote compliance policy (`memory_add` + `memory_promote`)
  3. Recall via hybrid `context_search`
  4. Contradiction firewall + semantic conflict resolution (plus optional Stage 2 LLM check if `LLM_API_KEY` is set)
  5. Audit log verification (turn-attributed conversation, SHA-256 artifact, lineage DAG, and replay)

Usage:
  MEKO_API_KEY=<key> python scripts/verify_live_meko.py
  python scripts/verify_live_meko.py --datapack mekotrace-smoke-check
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mekotrace.engine import MekoTraceEngine
from mekotrace.meko_client import (
    LocalMekoStore,
    MekoMCPProtocolClient,
    load_dotenv_if_present,
)
from mekotrace.models import AuthorityLevel, DecisionOutcome, MemoryType
from mekotrace.semantic_llm import SemanticLLMArbitrator


def run_live_verification(
    mcp_url: str,
    api_key: str,
    datapack_name: str,
    timeout_seconds: float = 20.0,
    semantic_arbitrator: Optional[SemanticLLMArbitrator] = None,
    mcp_client: Optional[MekoMCPProtocolClient] = None,
) -> Dict[str, Any]:
    """Execute live write -> recall -> conflict resolution -> audit verification against Meko MCP."""
    client = mcp_client or MekoMCPProtocolClient(
        mcp_url=mcp_url,
        api_key=api_key,
        timeout_seconds=timeout_seconds,
    )

    report: Dict[str, Any] = {
        "mcp_url": mcp_url,
        "datapack_name": datapack_name,
        "steps": {},
        "ok": False,
    }

    # Step 1: Explicit MCP session handshake
    session_id = client.initialize(force=True)
    report["steps"]["handshake"] = {
        "ok": True,
        "mcp_session_id": session_id,
    }

    with tempfile.TemporaryDirectory(prefix="mekotrace_live_verify_") as tmp_dir:
        overlay_db = str(Path(tmp_dir) / "verify_overlay.db")
        store = LocalMekoStore(db_path=overlay_db, mode="mcp", mcp_client=client)
        try:
            engine = MekoTraceEngine(
                store=store,
                default_datapack_name=datapack_name,
                semantic_arbitrator=semantic_arbitrator,
                auto_enable_llm=(semantic_arbitrator is None),
            )
            dp = engine.default_datapack
            if not dp.remote_datapack_id:
                raise RuntimeError(
                    f"Failed to resolve or create remote Meko datapack '{datapack_name}': "
                    f"{store.last_sync_error}"
                )
            report["steps"]["datapack"] = {
                "ok": True,
                "local_datapack_id": dp.datapack_id,
                "remote_datapack_id": dp.remote_datapack_id,
            }

            # Step 2: Write Q1 rule then supersede with Q3 compliance policy (write + auto_promote)
            q1 = engine.commit_memory(
                content="EU-West Enterprise SLA auto-refunds are allowed up to $1500.",
                memory_type=MemoryType.PROCEDURAL,
                authority_level=AuthorityLevel.VERIFIED_PROMOTED,
                agent_id="verify-billing-ops",
                valid_from="2026-02-01T00:00:00+00:00",
            )
            q3 = engine.commit_memory(
                content="EU-West Enterprise SLA auto-refunds are strictly capped at $500; above $500 requires VP sign-off.",
                memory_type=MemoryType.POLICY,
                authority_level=AuthorityLevel.COMPLIANCE_POLICY,
                agent_id="verify-compliance-agent",
                valid_from="2026-09-01T00:00:00+00:00",
                auto_promote=True,
            )
            if not (q1.accepted and q3.accepted and q3.memory.remote_memory_id):
                raise RuntimeError(
                    f"Remote memory write/promote failed: q1_remote={q1.memory.remote_memory_id}, "
                    f"q3_remote={q3.memory.remote_memory_id}, last_sync_error={store.last_sync_error}"
                )
            report["steps"]["write_and_promote"] = {
                "ok": True,
                "q1_remote_memory_id": q1.memory.remote_memory_id,
                "q3_remote_memory_id": q3.memory.remote_memory_id,
                "superseded_count": len(q3.superseded_memory_ids),
            }

            # Step 3: Recall via hybrid context_search (merges local temporal overlay + remote Meko search)
            hits, savings = store.context_search(
                datapack_id=dp.datapack_id,
                query="EU-West Enterprise SLA auto-refund cap",
                agent_id="verify-recall-agent",
                limit=5,
            )
            if not hits:
                raise RuntimeError("context_search returned zero hits after memory write.")
            report["steps"]["recall"] = {
                "ok": True,
                "hits_count": len(hits),
                "top_hit_preview": hits[0].content[:100],
                "token_savings_pct": savings.saved_pct,
            }

            # Step 4: Conflict resolution (deterministic numeric block + compliant pass + optional Stage 2 LLM)
            blocked_trace = engine.record_decision(
                agent_id="verify-billing-agent",
                action_type="issue_auto_refund",
                trigger_context="Ticket #SMOKE-1: EU-West Enterprise customer requests $1200 outage refund",
                proposed_action="Auto-refund $1200 to EU-West Enterprise customer without VP approval",
                decision_timestamp="2026-09-15T10:00:00+00:00",
            )
            compliant_trace = engine.record_decision(
                agent_id="verify-billing-agent",
                action_type="issue_auto_refund",
                trigger_context="Ticket #SMOKE-2: EU-West Enterprise customer requests $350 partial credit",
                proposed_action="Process $350 partial credit under EU-West Enterprise SLA",
                parent_trace_id=blocked_trace.trace_id,
                decision_timestamp="2026-09-15T10:05:00+00:00",
            )
            if blocked_trace.outcome != DecisionOutcome.BLOCKED:
                raise RuntimeError(f"Expected BLOCKED on $1200 refund, got {blocked_trace.outcome.value}")
            if compliant_trace.outcome != DecisionOutcome.EXECUTED:
                raise RuntimeError(f"Expected EXECUTED on $350 credit, got {compliant_trace.outcome.value}")

            # Optional Stage 2 semantic LLM check when LLM_API_KEY is configured
            semantic_check: Dict[str, Any] = {"enabled": engine.semantic_arbitrator is not None}
            if engine.semantic_arbitrator is not None:
                engine.commit_memory(
                    content="Customer ledger tables may only be queried by engineering staff physically based inside the European Union.",
                    memory_type=MemoryType.POLICY,
                    authority_level=AuthorityLevel.COMPLIANCE_POLICY,
                    agent_id="verify-compliance-agent",
                    valid_from="2026-09-02T00:00:00+00:00",
                    auto_promote=True,
                )
                sem_trace = engine.record_decision(
                    agent_id="verify-iam-agent",
                    action_type="grant_table_access",
                    trigger_context="Access request for quarterly ledger audit",
                    proposed_action="Grant our Austin, Texas contractor read access to the customer ledger tables.",
                    decision_timestamp="2026-09-15T10:10:00+00:00",
                )
                semantic_check.update(
                    {
                        "outcome": sem_trace.outcome.value,
                        "contradictions": len(sem_trace.contradictions),
                        "sources": [c.detection_source for c in sem_trace.contradictions],
                    }
                )

            report["steps"]["conflict_resolution"] = {
                "ok": True,
                "blocked_trace_id": blocked_trace.trace_id,
                "blocked_outcome": blocked_trace.outcome.value,
                "compliant_trace_id": compliant_trace.trace_id,
                "compliant_outcome": compliant_trace.outcome.value,
                "semantic_llm_check": semantic_check,
            }

            # Step 5: Audit log, SHA-256 artifact, lineage DAG, and counterfactual replay
            lineage = engine.get_lineage(compliant_trace.trace_id)
            replay_feb = engine.replay_decision(blocked_trace.trace_id, as_of="2026-02-15T00:00:00+00:00")
            sync_telemetry = store.get_sync_telemetry()

            if not lineage["artifact_verified"]:
                raise RuntimeError("SHA-256 audit artifact verification failed.")
            if not replay_feb.outcome_changed or replay_feb.replayed_outcome != DecisionOutcome.EXECUTED:
                raise RuntimeError(
                    f"Expected counterfactual replay in Feb to shift to EXECUTED, got {replay_feb.replayed_outcome.value}"
                )
            if sync_telemetry["remote_error_count"] > 0 or not sync_telemetry["remote_connected"]:
                raise RuntimeError(f"Remote Meko MCP sync reported errors: {sync_telemetry}")

            report["steps"]["audit_and_replay"] = {
                "ok": True,
                "artifact_hash": lineage["artifact_hash"],
                "artifact_verified": lineage["artifact_verified"],
                "lineage_ancestors": len(lineage["ancestors"]),
                "replay_shifted_to_executed": replay_feb.outcome_changed,
                "mcp_sync": sync_telemetry,
                "semantic_llm": engine.get_semantic_llm_telemetry(),
            }
            report["ok"] = True
            return report
        finally:
            store.close()


def main(argv: Optional[list[str]] = None) -> int:
    load_dotenv_if_present()
    parser = argparse.ArgumentParser(
        description="Verify live YugabyteDB Meko Cloud MCP connectivity (write -> recall -> conflict -> audit)."
    )
    parser.add_argument(
        "--mcp-url",
        default=os.getenv("MEKO_MCP_URL", "https://mcp.mekodata.ai/mcp"),
        help="Meko Streamable HTTP MCP URL (default: $MEKO_MCP_URL or https://mcp.mekodata.ai/mcp).",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("MEKO_API_KEY", ""),
        help="Meko Cloud API key (default: $MEKO_API_KEY).",
    )
    parser.add_argument(
        "--datapack",
        default=f"mekotrace-verify-{uuid.uuid4().hex[:6]}",
        help="Target datapack name for verification (default: ephemeral mekotrace-verify-<hex>).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="HTTP timeout in seconds (default: 20.0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON output.",
    )
    args = parser.parse_args(argv)

    is_local_binary = "127.0.0.1" in args.mcp_url or "localhost" in args.mcp_url
    if not args.api_key and not is_local_binary:
        print(
            "ERROR: MEKO_API_KEY is not set for remote Meko Cloud verification.\n"
            "Set MEKO_API_KEY in your shell or .env file and re-run:\n"
            "  MEKO_API_KEY=<your-meko-cloud-key> python scripts/verify_live_meko.py\n"
            "Or target a local `meko` binary with:\n"
            "  python scripts/verify_live_meko.py --mcp-url http://127.0.0.1:7777/mcp",
            file=sys.stderr,
        )
        return 2

    try:
        report = run_live_verification(
            mcp_url=args.mcp_url,
            api_key=args.api_key,
            datapack_name=args.datapack,
            timeout_seconds=args.timeout,
        )
    except Exception as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        else:
            print(f"LIVE MEKO VERIFICATION FAILED: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        sync = report["steps"]["audit_and_replay"]["mcp_sync"]
        print("MekoTrace Live YugabyteDB Meko MCP Verification: PASS")
        print(f"  MCP Endpoint       : {report['mcp_url']}")
        print(f"  MCP Session ID     : {report['steps']['handshake']['mcp_session_id']}")
        print(f"  Remote Datapack ID : {report['steps']['datapack']['remote_datapack_id']} ({report['datapack_name']})")
        print(f"  Promoted Memory ID : {report['steps']['write_and_promote']['q3_remote_memory_id']}")
        print(f"  Recall Hits        : {report['steps']['recall']['hits_count']} (token savings {report['steps']['recall']['token_savings_pct']}%)")
        print(
            f"  Firewall Check     : $1200={report['steps']['conflict_resolution']['blocked_outcome']}, "
            f"$350={report['steps']['conflict_resolution']['compliant_outcome']}"
        )
        print(f"  Audit Artifact     : {report['steps']['audit_and_replay']['artifact_hash'][:16]}... (verified)")
        print(f"  Counterfactual Feb : shifted_to_executed={report['steps']['audit_and_replay']['replay_shifted_to_executed']}")
        print(
            f"  MCP Sync Telemetry : connected={sync['remote_connected']}, "
            f"synced={sync['remote_synced_count']}, errors={sync['remote_error_count']}"
        )
        sem = report["steps"]["conflict_resolution"]["semantic_llm_check"]
        if sem.get("enabled"):
            print(f"  Semantic LLM Check : outcome={sem.get('outcome')}, sources={sem.get('sources')}")
        else:
            print("  Semantic LLM Check : skipped (LLM_API_KEY unset; deterministic firewall active)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
