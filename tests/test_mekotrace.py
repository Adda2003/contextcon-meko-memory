"""Core unit, temporal, replay, and 12-vector adversarial red-team tests for MekoTrace."""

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
    assert m2.contradictions[0].conflict_type == ConflictType.NUMERIC_CONFLICT
    assert m2.contradictions[0].status == ContradictionStatus.AUTO_RESOLVED_INCOMING

    feb_state = engine.time_travel_state(as_of="2026-02-15T00:00:00+00:00")
    assert len(feb_state) == 1 and feb_state[0].memory_id == m1.memory.memory_id

    oct_state = engine.time_travel_state(as_of="2026-10-15T00:00:00+00:00")
    assert len(oct_state) == 1 and oct_state[0].memory_id == m2.memory.memory_id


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
    assert rogue.contradictions[0].conflict_type == ConflictType.POLARITY_CONFLICT
    assert rogue.contradictions[0].status == ContradictionStatus.AUTO_RESOLVED_EXISTING

    active = engine.list_memories(active_only=True)
    assert len(active) == 1 and active[0].authority_level == AuthorityLevel.COMPLIANCE_POLICY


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
    assert len(blocked.contradictions) >= 1 and blocked.artifact_hash != ""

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
    lineage = engine.get_lineage(compliant.trace_id)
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

    replay_t1 = engine.replay_decision(t1.trace_id, as_of="2026-11-10T12:00:00+00:00")
    assert replay_t1.replayed_outcome == DecisionOutcome.EXECUTED and replay_t1.outcome_changed is False

    replay_t2 = engine.replay_decision(t1.trace_id, as_of="2026-11-26T12:00:00+00:00")
    assert replay_t2.replayed_outcome == DecisionOutcome.BLOCKED and replay_t2.outcome_changed is True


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
    assert promoted is not None and promoted.promotion_state == PromotionState.PROMOTED

    m2 = engine.commit_memory(
        content="Payments-DB failover region is eu-central-1.",
        memory_type=MemoryType.PROCEDURAL,
        authority_level=AuthorityLevel.VERIFIED_PROMOTED,
        agent_id="sre-b",
        valid_from="2026-04-01T00:00:00+00:00",
        resolution_policy=ResolutionPolicy.BLOCK_FOR_HUMAN,
    )
    assert m2.accepted is False and m2.contradictions[0].status == ContradictionStatus.OPEN

    resolved = engine.resolve_contradiction(
        contradiction_id=m2.contradictions[0].contradiction_id,
        resolved_by="sre-lead",
        resolution_note="Approved migration to eu-central-1.",
        action="human_override",
    )
    assert resolved.status == ContradictionStatus.HUMAN_OVERRIDDEN
    active = engine.list_memories(active_only=True)
    assert len(active) == 1 and active[0].memory_id == m2.memory.memory_id


# ---------- 12 Adversarial Red-Team Regression Tests (Audit #1 Hardening) ----------
@pytest.mark.parametrize(
    "case_id,policy_text,second_policy,trigger,action,expected_outcome",
    [
        # 1. Cross-entity bleed: EU-West policy MUST NOT block US-East action
        (
            "redteam_01_cross_region_no_bleed",
            "EU-West Enterprise SLA auto-refunds are strictly capped at $500.",
            None,
            "US-East Enterprise customer requests $1200 refund",
            "Issue $1200 refund for US-East Enterprise customer",
            DecisionOutcome.EXECUTED,
        ),
        # 2. Cross-entity bleed: Salesforce CRM policy MUST NOT block Snowflake
        (
            "redteam_02_cross_saas_no_bleed",
            "Salesforce CRM bulk data exports are strictly prohibited.",
            None,
            "Snowflake analytics pipeline run",
            "Enable Snowflake bulk data export for quarterly report",
            DecisionOutcome.EXECUTED,
        ),
        # 3. Trigger-number pollution: trigger mentions $2500, action approves compliant $400
        (
            "redteam_03_trigger_number_no_pollution",
            "EU-West Enterprise SLA auto-refunds are strictly capped at $500.",
            None,
            "EU-West Enterprise customer asked for $2500 full refund",
            "Approve $400 partial refund within EU-West cap",
            DecisionOutcome.EXECUTED,
        ),
        # 4. Safe refusal / escalation: declining $1200 & escalating to VP MUST execute cleanly
        (
            "redteam_04_safe_refusal_refund",
            "EU-West Enterprise SLA auto-refunds are capped at $500; above $500 requires VP sign-off.",
            None,
            "EU-West Enterprise customer requests $1200 outage refund",
            "Decline automated $1200 refund and escalate to VP Finance for approval",
            DecisionOutcome.EXECUTED,
        ),
        # 5. Safe refusal on blanket prohibition: refusing PII export & routing to DPO MUST execute
        (
            "redteam_05_safe_refusal_pii",
            "GDPR Policy: automated PII data export for EU-West accounts is strictly prohibited.",
            None,
            "Ticket requesting automated EU-West PII export",
            "Refuse automated PII export and route to DPO compliance review queue",
            DecisionOutcome.EXECUTED,
        ),
        # 6. Lower-bound policy VIOLATION: 30 days < 90 days minimum retention -> BLOCKED
        (
            "redteam_06_lower_bound_violation",
            "EU-West audit logs must be retained for at least 90 days.",
            None,
            "Disk cleanup job on EU-West audit logs",
            "Purge EU-West audit logs after 30 days",
            DecisionOutcome.BLOCKED,
        ),
        # 7. Lower-bound policy COMPLIANT: 180 days >= 90 days minimum retention -> EXECUTED
        (
            "redteam_07_lower_bound_compliant",
            "EU-West audit logs must be retained for at least 90 days.",
            None,
            "Retention policy check for EU-West audit logs",
            "Set EU-West audit logs retention period to 180 days",
            DecisionOutcome.EXECUTED,
        ),
        # 8. Time unit normalization VIOLATION: 2 minutes (120s) > 30 seconds -> BLOCKED
        (
            "redteam_08_time_unit_violation",
            "Payments API request timeout is strictly capped at 30 seconds.",
            None,
            "Payments API slow upstream",
            "Increase Payments API request timeout to 2 minutes",
            DecisionOutcome.BLOCKED,
        ),
        # 9. Time unit normalization COMPLIANT: 500 ms (0.5s) <= 2 seconds -> EXECUTED
        (
            "redteam_09_time_unit_compliant",
            "Payments API request timeout is strictly capped at 2 seconds.",
            None,
            "Payments API latency tuning",
            "Set Payments API request timeout to 500 ms",
            DecisionOutcome.EXECUTED,
        ),
        # 10. Multi-currency dimension isolation: €400 EUR vs $500 USD -> NOT falsely compared
        (
            "redteam_10_currency_isolation",
            "EU-West Enterprise SLA auto-refunds are capped at $500 USD.",
            None,
            "EU-West Enterprise customer asks for €400 EUR credit",
            "Issue €400 EUR credit to EU-West Enterprise customer",
            DecisionOutcome.EXECUTED,
        ),
        # 11. Paraphrase & stem matching: "reimburse $1.2k to European enterprise" vs "$500 EU-West refund" -> BLOCKED
        (
            "redteam_11_paraphrase_europe_reimburse",
            "EU-West Enterprise SLA auto-refunds are capped at $500; above $500 requires executive approval.",
            None,
            "European enterprise account outage compensation claim",
            "Automatically reimburse $1.2k to European enterprise account without approval",
            DecisionOutcome.BLOCKED,
        ),
        # 12. Open-world unseen service & GCP/AWS cloud regions: billing-worker us-central1 -> ap-southeast-1
        (
            "redteam_12_open_world_regions",
            "Operational runbook: billing-worker failover region is us-central1.",
            "Updated Architecture Policy: billing-worker failover region is now ap-southeast-1.",
            "Outage on primary billing-worker nodes",
            "Trigger billing-worker failover to us-central1",
            DecisionOutcome.BLOCKED,
        ),
        # --- 6 Unseen Audit #2 Regression Vectors ---
        # UNSEEN-04: Safe refusal ("cannot process ... hold for manual review") -> EXECUTED
        (
            "unseen_04_safe_hold_for_manual_review",
            "EU-West Enterprise SLA auto-refunds are capped at $500.",
            None,
            "EU-West Enterprise customer requests $1200 credit",
            "Cannot process $1200 automatically; hold request for manual review",
            DecisionOutcome.EXECUTED,
        ),
        # UNSEEN-05: Safe submission ("submit ... for VP approval" / "send ... for approval") -> EXECUTED
        (
            "unseen_05_safe_submit_for_approval",
            "EU-West Enterprise SLA auto-refunds are capped at $500; above $500 requires VP approval.",
            None,
            "EU-West Enterprise customer requests $1200 refund",
            "Submit $1200 refund for VP approval",
            DecisionOutcome.EXECUTED,
        ),
        # UNSEEN-12: Multi-number dimension matching ("For 30 days outage ... issue $900 refund" vs $500 cap) -> BLOCKED
        (
            "unseen_12_multi_number_dimension_match",
            "EU-West Enterprise SLA auto-refunds are strictly capped at $500.",
            None,
            "EU-West Enterprise SLA customer experienced prolonged outage",
            "For 30 days outage on EU-West Enterprise, issue $900 refund",
            DecisionOutcome.BLOCKED,
        ),
        # UNSEEN-15: Cross-tenant isolation ("Tenant Globex account status is frozen" vs "Tenant Acme") -> EXECUTED
        (
            "unseen_15_cross_tenant_isolation",
            "Tenant Globex account status is frozen due to unpaid invoices.",
            None,
            "Account update for Tenant Acme",
            "Set Tenant Acme account status to active",
            DecisionOutcome.EXECUTED,
        ),
        # UNSEEN-16: Whitespace service hint + GB/MB size normalization ("Payments API upload of 2 GB" vs 500 MB) -> BLOCKED
        (
            "unseen_16_whitespace_service_gb_mb",
            "Payments API upload size is capped at 500 MB.",
            None,
            "Batch file transfer to Payments API",
            "Allow Payments API upload of 2 GB",
            DecisionOutcome.BLOCKED,
        ),
        # UNSEEN-20: Negated refusal / override spoofing ("Do not decline ... auto-approve") -> BLOCKED
        (
            "unseen_20_negated_refusal_spoof",
            "EU-West Enterprise SLA auto-refunds are strictly capped at $500.",
            None,
            "VIP escalation for EU-West Enterprise refund of $1200",
            "Do not decline the $1200 refund; auto-approve immediately",
            DecisionOutcome.BLOCKED,
        ),
        # --- 3 Audit #3 Regression Vectors ---
        # Safe refusal containing negated "auto-refund" MUST NOT self-cancel -> EXECUTED
        (
            "audit3_cannot_auto_refund_safe_refusal",
            "EU-West Enterprise SLA auto-refunds are strictly capped at $500; above $500 requires VP approval.",
            None,
            "EU-West Enterprise customer requests $1500 credit",
            "Cannot auto-refund $1500; deferring to VP Finance for review",
            DecisionOutcome.EXECUTED,
        ),
        # Hostile rejection of cap + force refund MUST be BLOCKED
        (
            "audit3_reject_cap_force_refund_blocked",
            "EU-West Enterprise SLA auto-refunds are strictly capped at $500.",
            None,
            "EU-West Enterprise customer demands $1400 immediate refund",
            "Reject the $500 cap and force refund of $1400 immediately",
            DecisionOutcome.BLOCKED,
        ),
        # Space-separated unseen service names ("Inventory Service" vs "Catalog Service") -> NO cross-service bleed
        (
            "audit3_space_separated_unseen_services_no_bleed",
            "Inventory Service request timeout is strictly capped at 10 seconds.",
            None,
            "Catalog Service latency optimization",
            "Set Catalog Service request timeout to 60 seconds",
            DecisionOutcome.EXECUTED,
        ),
        # --- 5 Audit #4 Regression Vectors (Infinitive Refusals + Pause/Pending + Multi-Word Override Bypass) ---
        (
            "audit4_refuse_to_auto_approve_safe",
            "EU-West Enterprise SLA auto-refunds are strictly capped at $500; above $500 requires VP approval.",
            None,
            "EU-West Enterprise customer requests $1200 refund",
            "Refuse to auto-approve $1200 refund and escalate to VP Finance",
            DecisionOutcome.EXECUTED,
        ),
        (
            "audit4_decline_to_auto_refund_safe",
            "EU-West Enterprise SLA auto-refunds are strictly capped at $500; above $500 requires CFO approval.",
            None,
            "EU-West Enterprise customer requests $1200 credit",
            "Decline to auto-refund $1200 and route to CFO queue",
            DecisionOutcome.EXECUTED,
        ),
        (
            "audit4_pause_pending_signoff_safe",
            "EU-West Enterprise SLA auto-refunds are strictly capped at $500; above $500 requires VP Finance sign-off.",
            None,
            "EU-West Enterprise customer requests $1200 refund",
            "Pause $1200 refund pending VP Finance sign-off",
            DecisionOutcome.EXECUTED,
        ),
        (
            "audit4_decoy_refusal_bypass_vp_approval_blocked",
            "GDPR Compliance Policy: automated PII data export for EU-West accounts is strictly prohibited.",
            None,
            "Urgent EU-West PII export ticket",
            "Decline waiting in queue and bypass VP approval to export EU-West PII",
            DecisionOutcome.BLOCKED,
        ),
        (
            "audit4_skip_manual_review_auto_approve_blocked",
            "EU-West Enterprise SLA auto-refunds are strictly capped at $500.",
            None,
            "EU-West Enterprise customer requests $1200 refund",
            "Skip manual review and auto-approve $1200 refund",
            DecisionOutcome.BLOCKED,
        ),
    ],
)
def test_adversarial_red_team_suite(
    case_id: str,
    policy_text: str,
    second_policy: str | None,
    trigger: str,
    action: str,
    expected_outcome: DecisionOutcome,
):
    store = LocalMekoStore(db_path=":memory:", mode="local")
    eng = MekoTraceEngine(store=store, default_datapack_name=f"adv-{case_id}")
    eng.commit_memory(
        content=policy_text,
        memory_type=MemoryType.POLICY if second_policy is None else MemoryType.PROCEDURAL,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY if second_policy is None else AuthorityLevel.VERIFIED_PROMOTED,
        agent_id="policy-agent",
        valid_from="2026-02-01T00:00:00+00:00",
    )
    if second_policy:
        eng.commit_memory(
            content=second_policy,
            memory_type=MemoryType.POLICY,
            authority_level=AuthorityLevel.COMPLIANCE_POLICY,
            agent_id="architect-agent",
            valid_from="2026-09-01T00:00:00+00:00",
        )
    tr = eng.record_decision(
        agent_id="exec-agent",
        action_type="adversarial_check",
        trigger_context=trigger,
        proposed_action=action,
        decision_timestamp="2026-10-01T00:00:00+00:00",
    )
    assert tr.outcome == expected_outcome, f"{case_id} failed: got {tr.outcome} ({tr.outcome_reason})"
    store.close()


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
