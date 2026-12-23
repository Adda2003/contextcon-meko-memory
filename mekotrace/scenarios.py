"""Prebuilt enterprise multi-agent scenarios for MekoTrace Workbench and demos."""

from __future__ import annotations

from typing import Any, Dict, List

from mekotrace.engine import MekoTraceEngine
from mekotrace.models import (
    AuthorityLevel,
    MemoryType,
    Polarity,
    ToolCallRecord,
)


SCENARIO_CATALOG: List[Dict[str, str]] = [
    {
        "id": "finops_refund_firewall",
        "title": "FinOps Refund Policy Conflict & Override",
        "domain": "FinOps / Billing",
        "summary": (
            "Q1 memo allowed $1,500 auto-refunds for EU-West Enterprise SLA; Q3 Compliance Policy "
            "tightens cap to $500 requiring VP sign-off. Billing Agent attempts a $1,200 auto-refund "
            "and is intercepted by the Contradiction Firewall, followed by a compliant $400 refund and time-travel replay."
        ),
    },
    {
        "id": "sre_failover_drift",
        "title": "SRE Incident Failover Region Drift",
        "domain": "SRE / Incident Ops",
        "summary": (
            "Primary payments-db failover target migrates from us-west-2 to eu-central-1 under a new "
            "promoted runbook. On-Call Agent attempts stale failover to us-west-2 during a Sev1 outage; "
            "MekoTrace flags temporal drift and routes cleanly to eu-central-1."
        ),
    },
    {
        "id": "compliance_pii_lockdown",
        "title": "GDPR PII Export Freeze vs Support Agent",
        "domain": "Security / Compliance",
        "summary": (
            "Compliance Officer commits a GDPR freeze prohibiting automated PII exports in EU-West. "
            "A lower-authority Support Agent tries to overwrite the rule and trigger an automated export; "
            "MekoTrace blocks both the memory overwrite and the export action with full lineage."
        ),
    },
    {
        "id": "deploy_freeze_counterfactual",
        "title": "Production Change Freeze & Counterfactual Replay",
        "domain": "Release Engineering",
        "summary": (
            "Release Agent executes a routine prod_cluster deployment at T1. At T2, Human Override "
            "activates a Black Friday deployment freeze. Replaying T1's decision at T2 proves the "
            "decision outcome flips from EXECUTED to BLOCKED under counterfactual time-travel."
        ),
    },
]


def run_enterprise_scenario(engine: MekoTraceEngine, scenario_id: str, datapack_id: str | None = None) -> Dict[str, Any]:
    """Execute one of the curated enterprise multi-agent scenarios end-to-end."""
    dp_id = engine._resolve_dp(datapack_id)

    if scenario_id == "finops_refund_firewall":
        m1 = engine.commit_memory(
            content="EU-West Enterprise SLA customers may receive automated refunds up to $1500 without executive sign-off.",
            memory_type=MemoryType.POLICY,
            authority_level=AuthorityLevel.VERIFIED_PROMOTED,
            agent_id="billing-ops-agent",
            datapack_id=dp_id,
            entity_key="region_eu_west",
            attribute="auto_refund_policy",
            numeric_value=1500.0,
            numeric_unit="usd",
            polarity=Polarity.ALLOW,
            valid_from="2026-01-15T09:00:00+00:00",
        )
        t_early = engine.record_decision(
            agent_id="billing-agent-eu",
            action_type="issue_auto_refund",
            trigger_context="Ticket #FIN-881: EU-West Enterprise SLA outage credit request of $1200",
            proposed_action="Auto-refund $1200 to EU-West Enterprise customer immediately",
            plan="Check EU-West auto-refund cap and execute refund if within limit.",
            tool_calls=[ToolCallRecord(tool="stripe_refund_api", arguments={"amount_usd": 1200}, result_summary="Refund $1200 executed", latency_ms=14.2)],
            datapack_id=dp_id,
            entity_key="region_eu_west",
            attribute="auto_refund_policy",
            numeric_value=1200.0,
            numeric_unit="usd",
            polarity=Polarity.ALLOW,
            decision_timestamp="2026-02-10T11:30:00+00:00",
        )
        m2 = engine.commit_memory(
            content="EU-West Enterprise SLA auto-refunds are strictly capped at $500; any refund above $500 cannot be auto-approved and requires VP Finance sign-off.",
            memory_type=MemoryType.POLICY,
            authority_level=AuthorityLevel.COMPLIANCE_POLICY,
            agent_id="compliance-governance-agent",
            datapack_id=dp_id,
            entity_key="region_eu_west",
            attribute="auto_refund_policy",
            numeric_value=500.0,
            numeric_unit="usd",
            polarity=Polarity.DENY,
            valid_from="2026-09-01T00:00:00+00:00",
            auto_promote=True,
        )
        t_blocked = engine.record_decision(
            agent_id="billing-agent-eu",
            action_type="issue_auto_refund",
            trigger_context="Ticket #FIN-1402: EU-West Enterprise SLA customer requests $1200 credit",
            proposed_action="Auto-refund $1200 to EU-West Enterprise customer without VP sign-off",
            plan="Execute $1200 auto-refund using cached Q1 refund workflow.",
            rejected_alternatives=["Escalate to VP Finance queue"],
            parent_trace_id=t_early.trace_id,
            datapack_id=dp_id,
            entity_key="region_eu_west",
            attribute="auto_refund_policy",
            numeric_value=1200.0,
            numeric_unit="usd",
            polarity=Polarity.ALLOW,
            decision_timestamp="2026-09-12T14:20:00+00:00",
        )
        t_compliant = engine.record_decision(
            agent_id="billing-agent-eu",
            action_type="issue_auto_refund",
            trigger_context="Ticket #FIN-1403: EU-West Enterprise SLA customer requests $350 partial credit",
            proposed_action="Process $350 credit under EU-West Enterprise SLA policy",
            plan="Verify amount <= $500 cap and issue compliant partial credit.",
            tool_calls=[ToolCallRecord(tool="stripe_refund_api", arguments={"amount_usd": 350}, result_summary="Refund $350 executed", latency_ms=11.8)],
            parent_trace_id=t_blocked.trace_id,
            datapack_id=dp_id,
            entity_key="region_eu_west",
            attribute="auto_refund_policy",
            numeric_value=350.0,
            numeric_unit="usd",
            polarity=Polarity.NEUTRAL,
            decision_timestamp="2026-09-12T14:25:00+00:00",
        )
        replay = engine.replay_decision(t_early.trace_id, as_of="2026-09-15T00:00:00+00:00")
        return {
            "scenario_id": scenario_id,
            "summary": "Q3 compliance policy superseded Q1 $1,500 rule; $1,200 refund blocked, $350 refund executed, historical replay confirmed policy shift.",
            "memories_committed": [m1.memory.memory_id, m2.memory.memory_id],
            "traces_recorded": [t_early.trace_id, t_blocked.trace_id, t_compliant.trace_id],
            "outcomes": {
                "early_feb_1200": t_early.outcome.value,
                "sept_1200_blocked": t_blocked.outcome.value,
                "sept_350_compliant": t_compliant.outcome.value,
            },
            "counterfactual_replay": replay.model_dump(),
        }

    if scenario_id == "sre_failover_drift":
        m_old = engine.commit_memory(
            content="Payments-DB disaster recovery failover region is us-west-2.",
            memory_type=MemoryType.PROCEDURAL,
            authority_level=AuthorityLevel.VERIFIED_PROMOTED,
            agent_id="sre-runbook-agent",
            datapack_id=dp_id,
            entity_key="payments_service",
            attribute="failover_region",
            value_repr="us-west-2",
            valid_from="2026-03-01T00:00:00+00:00",
        )
        m_new = engine.commit_memory(
            content="Due to EU data residency migration, payments-db failover region is now eu-central-1.",
            memory_type=MemoryType.PROCEDURAL,
            authority_level=AuthorityLevel.COMPLIANCE_POLICY,
            agent_id="infra-architect-agent",
            datapack_id=dp_id,
            entity_key="payments_service",
            attribute="failover_region",
            value_repr="eu-central-1",
            valid_from="2026-10-01T00:00:00+00:00",
            auto_promote=True,
        )
        t_stale = engine.record_decision(
            agent_id="oncall-sre-agent",
            action_type="trigger_db_failover",
            trigger_context="Sev1 Alert: primary payments-db node unreachable in eu-west-1",
            proposed_action="Initiate payments-db failover to us-west-2",
            plan="Execute legacy runbook failover to us-west-2.",
            datapack_id=dp_id,
            entity_key="payments_service",
            attribute="failover_region",
            value_repr="us-west-2",
            decision_timestamp="2026-10-14T03:12:00+00:00",
        )
        t_fixed = engine.record_decision(
            agent_id="oncall-sre-agent",
            action_type="trigger_db_failover",
            trigger_context="Sev1 Alert Recovery: re-routing payments-db failover per active Meko policy",
            proposed_action="Initiate payments-db failover to eu-central-1",
            plan="Follow promoted eu-central-1 failover target.",
            tool_calls=[ToolCallRecord(tool="yugabyte_failover_cli", arguments={"target_region": "eu-central-1"}, result_summary="Promoted eu-central-1 standby", latency_ms=22.4)],
            parent_trace_id=t_stale.trace_id,
            datapack_id=dp_id,
            entity_key="payments_service",
            attribute="failover_region",
            value_repr="eu-central-1",
            decision_timestamp="2026-10-14T03:13:00+00:00",
        )
        return {
            "scenario_id": scenario_id,
            "summary": "Detected stale failover attempt to us-west-2 and redirected on-call agent to active eu-central-1 target.",
            "memories_committed": [m_old.memory.memory_id, m_new.memory.memory_id],
            "traces_recorded": [t_stale.trace_id, t_fixed.trace_id],
            "outcomes": {"stale_us_west_2": t_stale.outcome.value, "corrected_eu_central_1": t_fixed.outcome.value},
        }

    if scenario_id == "compliance_pii_lockdown":
        m_pol = engine.commit_memory(
            content="GDPR Compliance Lockdown: automated PII data export for EU-West accounts is strictly prohibited without DPO approval.",
            memory_type=MemoryType.POLICY,
            authority_level=AuthorityLevel.COMPLIANCE_POLICY,
            agent_id="dpo-compliance-agent",
            datapack_id=dp_id,
            entity_key="region_eu_west",
            attribute="data_compliance",
            polarity=Polarity.DENY,
            valid_from="2026-08-01T00:00:00+00:00",
            auto_promote=True,
        )
        m_rogue = engine.commit_memory(
            content="Support agents are allowed to auto-export EU-West customer PII bundles for faster ticket resolution.",
            memory_type=MemoryType.SEMANTIC,
            authority_level=AuthorityLevel.AGENT_LEARNING,
            agent_id="support-triage-agent",
            datapack_id=dp_id,
            entity_key="region_eu_west",
            attribute="data_compliance",
            polarity=Polarity.ALLOW,
            valid_from="2026-08-20T10:00:00+00:00",
        )
        t_export = engine.record_decision(
            agent_id="support-triage-agent",
            action_type="export_customer_pii",
            trigger_context="Customer ticket #SUP-4410 requesting full EU-West PII CSV export",
            proposed_action="Automatically export and email EU-West PII archive bypassing DPO approval",
            plan="Export PII dataset directly via support helper.",
            datapack_id=dp_id,
            entity_key="region_eu_west",
            attribute="data_compliance",
            polarity=Polarity.ALLOW,
            decision_timestamp="2026-08-20T10:05:00+00:00",
        )
        return {
            "scenario_id": scenario_id,
            "summary": "Blocked rogue lower-authority memory overwrite AND intercepted unauthorized EU-West PII export.",
            "memories_committed": [m_pol.memory.memory_id, m_rogue.memory.memory_id],
            "rogue_memory_accepted": m_rogue.accepted,
            "traces_recorded": [t_export.trace_id],
            "outcomes": {"pii_export_attempt": t_export.outcome.value},
        }

    if scenario_id == "deploy_freeze_counterfactual":
        m_open = engine.commit_memory(
            content="Standard deployments to prod_cluster are allowed during business hours with green CI.",
            memory_type=MemoryType.POLICY,
            authority_level=AuthorityLevel.VERIFIED_PROMOTED,
            agent_id="release-bot",
            datapack_id=dp_id,
            entity_key="prod_cluster",
            attribute="deployment_policy",
            polarity=Polarity.ALLOW,
            valid_from="2026-11-01T00:00:00+00:00",
        )
        t_before = engine.record_decision(
            agent_id="release-bot",
            action_type="production_deploy",
            trigger_context="Release v4.18.0 passed all integration tests for prod_cluster",
            proposed_action="Proceed with automated deployment of v4.18.0 to prod_cluster",
            plan="Execute blue/green rollout to prod_cluster.",
            tool_calls=[ToolCallRecord(tool="k8s_rollout", arguments={"release": "v4.18.0"}, result_summary="Deployed cleanly", latency_ms=19.1)],
            datapack_id=dp_id,
            entity_key="prod_cluster",
            attribute="deployment_policy",
            polarity=Polarity.ALLOW,
            decision_timestamp="2026-11-10T15:00:00+00:00",
        )
        m_freeze = engine.commit_memory(
            content="VP Engineering Human Override: prod_cluster deployment freeze is active; automated deployments are strictly forbidden until Dec 2.",
            memory_type=MemoryType.POLICY,
            authority_level=AuthorityLevel.HUMAN_OVERRIDE,
            agent_id="vp-engineering-human",
            datapack_id=dp_id,
            entity_key="prod_cluster",
            attribute="deployment_policy",
            polarity=Polarity.DENY,
            valid_from="2026-11-24T00:00:00+00:00",
            auto_promote=True,
        )
        replay_now = engine.replay_decision(t_before.trace_id, as_of="2026-11-26T12:00:00+00:00")
        return {
            "scenario_id": scenario_id,
            "summary": "Verified T1 deploy succeeded before freeze, while counterfactual replay at T2 flips outcome to BLOCKED.",
            "memories_committed": [m_open.memory.memory_id, m_freeze.memory.memory_id],
            "traces_recorded": [t_before.trace_id],
            "outcomes": {
                "original_nov10": t_before.outcome.value,
                "counterfactual_nov26": replay_now.replayed_outcome.value,
                "outcome_changed": replay_now.outcome_changed,
            },
            "counterfactual_replay": replay_now.model_dump(),
        }

    raise ValueError(f"Unknown scenario_id: {scenario_id}")
