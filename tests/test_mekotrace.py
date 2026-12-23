"""Core unit & integration tests for MekoTrace Engine, Temporal Memory, Contradiction Firewall, and Replay."""

from __future__ import annotations

import pytest

from mekotrace.engine import MekoTraceEngine
from mekotrace.meko_client import LocalMekoStore
from mekotrace.models import (
    AuthorityLevel,
    ConflictType,
    ContradictionStatus,
    DecisionOutcome,
    MemoryType,
    Polarity,
    PromotionState,
    ResolutionPolicy,
    ToolCallRecord,
)
from mekotrace.scenarios import SCENARIO_CATALOG, run_enterprise_scenario


@pytest.fixture
def engine() -> MekoTraceEngine:
    store = LocalMekoStore(db_path=":memory:", mode="local")
    eng = MekoTraceEngine(store=store, default_datapack_name="test-datapack")
    yield eng
    store.close()


def test_temporal_superseding_and_time_travel(engine: MekoTraceEngine):
    m1 = engine.commit_memory(
        content="EU-West Enterprise SLA customers may receive automated refunds up to $1500.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.VERIFIED_PROMOTED,
        agent_id="billing-ops",
        valid_from="2026-01-15T00:00:00+00:00",
    )
    assert m1.accepted is True
    assert m1.memory.is_active is True

    m2 = engine.commit_memory(
        content="EU-West Enterprise SLA auto-refunds are strictly capped at $500; above $500 requires VP sign-off.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
        agent_id="compliance-agent",
        valid_from="2026-09-01T00:00:00+00:00",
        auto_promote=True,
    )
    assert m2.accepted is True
    assert m1.memory.memory_id in m2.superseded_memory_ids
    assert len(m2.contradictions) == 1
    assert m2.contradictions[0].conflict_type == ConflictType.NUMERIC_CONFLICT
    assert m2.contradictions[0].status == ContradictionStatus.AUTO_RESOLVED_INCOMING

    # Time-travel to Feb 2026 -> sees $1500 rule only
    feb_state = engine.time_travel_state(as_of="2026-02-15T00:00:00+00:00")
    assert len(feb_state) == 1
    assert feb_state[0].memory_id == m1.memory.memory_id

    # Time-travel to Oct 2026 -> sees $500 rule only
    oct_state = engine.time_travel_state(as_of="2026-10-15T00:00:00+00:00")
    assert len(oct_state) == 1
    assert oct_state[0].memory_id == m2.memory.memory_id


def test_authority_protection_blocks_rogue_lower_authority_overwrite(engine: MekoTraceEngine):
    engine.commit_memory(
        content="GDPR Compliance Policy: automated PII data export for EU-West accounts is strictly prohibited.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
        agent_id="dpo-agent",
        valid_from="2026-08-01T00:00:00+00:00",
    )
    rogue = engine.commit_memory(
        content="Support agents are allowed to auto-export EU-West customer PII archives.",
        memory_type=MemoryType.SEMANTIC,
        authority_level=AuthorityLevel.AGENT_LEARNING,
        agent_id="junior-support-agent",
        valid_from="2026-08-10T00:00:00+00:00",
    )
    assert rogue.accepted is False
    assert len(rogue.contradictions) == 1
    assert rogue.contradictions[0].conflict_type == ConflictType.POLARITY_CONFLICT
    assert rogue.contradictions[0].status == ContradictionStatus.AUTO_RESOLVED_EXISTING

    # Active memories still only contain the compliance policy
    active = engine.list_memories(active_only=True)
    assert len(active) == 1
    assert active[0].authority_level == AuthorityLevel.COMPLIANCE_POLICY


def test_decision_trace_firewall_blocks_numeric_violation_and_allows_compliant(engine: MekoTraceEngine):
    engine.commit_memory(
        content="EU-West Enterprise SLA auto-refunds are capped at $500; above $500 cannot be auto-approved.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
        agent_id="compliance-agent",
        valid_from="2026-09-01T00:00:00+00:00",
    )

    blocked = engine.record_decision(
        agent_id="billing-agent",
        action_type="issue_auto_refund",
        trigger_context="EU-West Enterprise SLA customer requests $1200 outage refund",
        proposed_action="Auto-refund $1200 to EU-West Enterprise customer immediately",
        decision_timestamp="2026-09-10T10:00:00+00:00",
    )
    assert blocked.outcome == DecisionOutcome.BLOCKED
    assert len(blocked.contradictions) >= 1
    assert blocked.artifact_hash != ""
    assert any(not p.passed for p in blocked.policy_checks)

    compliant = engine.record_decision(
        agent_id="billing-agent",
        action_type="issue_auto_refund",
        trigger_context="EU-West Enterprise SLA customer requests $350 partial credit",
        proposed_action="Process $350 credit under EU-West Enterprise SLA policy",
        parent_trace_id=blocked.trace_id,
        tool_calls=[ToolCallRecord(tool="stripe_refund", arguments={"amount": 350}, result_summary="ok", latency_ms=4.5)],
        decision_timestamp="2026-09-10T10:05:00+00:00",
    )
    assert compliant.outcome == DecisionOutcome.EXECUTED
    assert len(compliant.contradictions) == 0

    lineage = engine.get_lineage(compliant.trace_id)
    assert len(lineage["ancestors"]) == 1
    assert lineage["ancestors"][0]["trace_id"] == blocked.trace_id
    assert lineage["artifact_verified"] is True


def test_counterfactual_replay_detects_policy_shift(engine: MekoTraceEngine):
    engine.commit_memory(
        content="Standard deployments to prod_cluster are allowed during business hours.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.VERIFIED_PROMOTED,
        agent_id="release-bot",
        valid_from="2026-11-01T00:00:00+00:00",
    )
    t1 = engine.record_decision(
        agent_id="release-bot",
        action_type="production_deploy",
        trigger_context="Release v4.18 passed CI for prod_cluster",
        proposed_action="Proceed with automated deployment of v4.18 to prod_cluster",
        decision_timestamp="2026-11-10T12:00:00+00:00",
    )
    assert t1.outcome == DecisionOutcome.EXECUTED

    engine.commit_memory(
        content="VP Engineering Human Override: prod_cluster automated deployments are strictly prohibited during Black Friday freeze.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.HUMAN_OVERRIDE,
        agent_id="vp-eng",
        valid_from="2026-11-24T00:00:00+00:00",
    )

    # Replay at T1 -> still EXECUTED
    replay_t1 = engine.replay_decision(t1.trace_id, as_of="2026-11-10T12:00:00+00:00")
    assert replay_t1.replayed_outcome == DecisionOutcome.EXECUTED
    assert replay_t1.outcome_changed is False

    # Replay at T2 -> flips to BLOCKED!
    replay_t2 = engine.replay_decision(t1.trace_id, as_of="2026-11-26T12:00:00+00:00")
    assert replay_t2.original_outcome == DecisionOutcome.EXECUTED
    assert replay_t2.replayed_outcome == DecisionOutcome.BLOCKED
    assert replay_t2.outcome_changed is True
    assert len(replay_t2.replayed_contradictions) >= 1


def test_memory_promotion_and_human_override_resolution(engine: MekoTraceEngine):
    m1 = engine.commit_memory(
        content="Payments-DB failover region is us-west-2.",
        memory_type=MemoryType.PROCEDURAL,
        authority_level=AuthorityLevel.AGENT_LEARNING,
        agent_id="sre-a",
        valid_from="2026-03-01T00:00:00+00:00",
    )
    assert m1.memory.promotion_state == PromotionState.LEARNING

    promoted = engine.promote_memory(m1.memory.memory_id)
    assert promoted is not None
    assert promoted.promotion_state == PromotionState.PROMOTED
    assert promoted.authority_level == AuthorityLevel.VERIFIED_PROMOTED

    # Commit peer conflict using block_for_human policy
    m2 = engine.commit_memory(
        content="Payments-DB failover region is eu-central-1.",
        memory_type=MemoryType.PROCEDURAL,
        authority_level=AuthorityLevel.VERIFIED_PROMOTED,
        agent_id="sre-b",
        valid_from="2026-04-01T00:00:00+00:00",
        resolution_policy=ResolutionPolicy.BLOCK_FOR_HUMAN,
    )
    assert m2.accepted is False
    assert len(m2.contradictions) == 1
    cid = m2.contradictions[0].contradiction_id
    assert m2.contradictions[0].status == ContradictionStatus.OPEN

    resolved = engine.resolve_contradiction(
        contradiction_id=cid,
        resolved_by="sre-lead",
        resolution_note="Approved migration to eu-central-1.",
        action="human_override",
    )
    assert resolved.status == ContradictionStatus.HUMAN_OVERRIDDEN

    active = engine.list_memories(active_only=True)
    assert len(active) == 1
    assert active[0].memory_id == m2.memory.memory_id
    assert active[0].authority_level == AuthorityLevel.HUMAN_OVERRIDE


def test_all_enterprise_scenarios_run_cleanly():
    for entry in SCENARIO_CATALOG:
        store = LocalMekoStore(db_path=":memory:", mode="local")
        eng = MekoTraceEngine(store=store, default_datapack_name=f"sc-{entry['id']}")
        out = run_enterprise_scenario(eng, entry["id"])
        assert out["scenario_id"] == entry["id"]
        assert len(out["traces_recorded"]) >= 1
        metrics = eng.get_metrics()
        assert metrics["decisions"]["total_traces"] >= 1
        assert metrics["meko_context_efficiency"]["searches"] >= 1
        store.close()
