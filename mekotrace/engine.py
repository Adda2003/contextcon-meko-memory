"""MekoTrace Core Engine: Auditable Multi-Agent Decision Memory and Contradiction Firewall."""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional

from mekotrace.contradiction import (
    detect_hybrid_contradictions,
    detect_stale_reference_contradictions,
    extract_action_claim,
    extract_claim,
    resolve_memory_conflict,
)
from mekotrace.embeddings import content_sha256
from mekotrace.meko_client import LocalMekoStore, create_store_from_env
from mekotrace.semantic_llm import SemanticLLMArbitrator
from mekotrace.models import (
    AuthorityLevel,
    CommitMemoryResult,
    ConflictSeverity,
    ContradictionEvent,
    ContradictionStatus,
    Datapack,
    DecisionOutcome,
    DecisionTrace,
    MemoryRecord,
    MemoryType,
    Polarity,
    PolicyCheckRecord,
    PromotionState,
    ReplayResult,
    ResolutionPolicy,
    ToolCallRecord,
    iso_now,
)


class MekoTraceEngine:
    """High-level orchestrator for typed temporal memory, decision traces, contradiction firewall, and time-travel replay."""

    def __init__(
        self,
        store: Optional[LocalMekoStore] = None,
        default_datapack_name: Optional[str] = None,
        semantic_arbitrator: Optional[SemanticLLMArbitrator] = None,
        auto_enable_llm: bool = True,
    ) -> None:
        self.store = store or create_store_from_env()
        self.semantic_arbitrator = (
            semantic_arbitrator
            if semantic_arbitrator is not None
            else (SemanticLLMArbitrator.from_env() if auto_enable_llm else None)
        )
        resolved_dp_name = default_datapack_name or os.getenv("MEKO_DEFAULT_DATAPACK") or "mekotrace-enterprise-ops"
        self.default_datapack = self.store.ensure_datapack(
            name=resolved_dp_name,
            description="Primary MekoTrace multi-agent decision memory and contradiction firewall datapack.",
        )

    def get_semantic_llm_telemetry(self) -> Dict[str, Any]:
        if self.semantic_arbitrator is not None:
            return self.semantic_arbitrator.get_telemetry()
        return {
            "enabled": False,
            "provider": None,
            "model": None,
            "base_url": None,
            "calls_total": 0,
            "calls_succeeded": 0,
            "verdicts_flagged": 0,
            "retry_count": 0,
            "error_count": 0,
            "fallback_count": 0,
            "last_error": None,
        }

    def _resolve_dp(self, datapack_id: Optional[str]) -> str:
        if not datapack_id:
            return self.default_datapack.datapack_id
        dp = self.store.get_datapack(datapack_id)
        if dp:
            return dp.datapack_id
        return self.store.ensure_datapack(datapack_id).datapack_id

    def list_datapacks(self) -> List[Datapack]:
        return self.store.list_datapacks()

    def create_datapack(self, name: str, description: str = "") -> Datapack:
        return self.store.ensure_datapack(name=name, description=description)

    # ---------- Typed Temporal Memory + Contradiction Check on Commit ----------
    def commit_memory(
        self,
        content: str,
        memory_type: MemoryType = MemoryType.SEMANTIC,
        authority_level: AuthorityLevel = AuthorityLevel.AGENT_LEARNING,
        agent_id: str = "meko_agent",
        datapack_id: Optional[str] = None,
        conversation_id: str = "",
        entity_key: str = "",
        attribute: str = "",
        value_repr: str = "",
        polarity: Optional[Polarity] = None,
        numeric_value: Optional[float] = None,
        numeric_unit: str = "",
        valid_from: Optional[str] = None,
        auto_promote: bool = False,
        resolution_policy: ResolutionPolicy = ResolutionPolicy.AUTHORITY_WINS,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CommitMemoryResult:
        dp_id = self._resolve_dp(datapack_id)
        ts = valid_from or iso_now()

        claim = extract_claim(
            text=content,
            entity_key=entity_key,
            attribute=attribute,
            value_repr=value_repr,
            polarity=polarity,
            numeric_value=numeric_value,
            numeric_unit=numeric_unit,
        )

        new_mem_id = str(uuid.uuid4())
        promo_state = (
            PromotionState.PROMOTED
            if (auto_promote or authority_level in (AuthorityLevel.COMPLIANCE_POLICY, AuthorityLevel.HUMAN_OVERRIDE))
            else PromotionState.LEARNING
        )

        new_mem = MemoryRecord(
            memory_id=new_mem_id,
            datapack_id=dp_id,
            memory_type=memory_type,
            content=content,
            entity_key=claim.entity_key,
            attribute=claim.attribute,
            value_repr=claim.value_repr,
            polarity=claim.polarity,
            numeric_value=claim.numeric_value,
            numeric_unit=claim.numeric_unit,
            authority_level=authority_level,
            promotion_state=promo_state,
            agent_id=agent_id,
            conversation_id=conversation_id,
            valid_from=ts,
            valid_to=None,
            superseded_by=None,
            metadata=metadata or {},
            content_hash=content_sha256(content),
            created_at=ts,
            updated_at=ts,
        )

        active_memories = self.store.list_memories(dp_id, active_only=True)
        detected, sem_recommendations = detect_hybrid_contradictions(
            datapack_id=dp_id,
            incoming_text=content,
            incoming_claim=claim,
            incoming_authority=authority_level,
            active_memories=active_memories,
            semantic_arbitrator=self.semantic_arbitrator,
            incoming_memory_id=new_mem_id,
            is_action_check=False,
        )

        active_by_id = {m.memory_id: m for m in active_memories}
        resolved_events: List[ContradictionEvent] = []
        superseded_ids: List[str] = []
        accepted = True
        rejection_reasons: List[str] = []

        for event in detected:
            existing = active_by_id[event.existing_memory_id]
            updated_ev, winner = resolve_memory_conflict(
                event=event,
                existing=existing,
                incoming_authority=authority_level,
                policy=resolution_policy,
                recommended_resolution=sem_recommendations.get(event.contradiction_id),
            )
            resolved_events.append(updated_ev)
            if winner == "incoming":
                superseded_ids.append(existing.memory_id)
            elif winner == "existing":
                accepted = False
                rejection_reasons.append(updated_ev.resolution_note)
            elif winner == "block_human":
                accepted = False
                rejection_reasons.append(updated_ev.explanation)

        if accepted:
            self.store.insert_memory(new_mem)
            # Propagate auto-promoted memories / compliance policies to remote Meko collective KB
            if promo_state == PromotionState.PROMOTED and self.store.mode == "mcp" and new_mem.remote_memory_id:
                self.store.promote_memory(dp_id, new_mem.memory_id)
            for old_id in superseded_ids:
                self.store.supersede_memory(old_id, new_mem.memory_id, valid_to=ts)
            for ev in resolved_events:
                self.store.insert_contradiction(ev)
            msg = (
                f"Committed memory {new_mem.memory_id[:8]} and superseded {len(superseded_ids)} prior version(s)."
                if superseded_ids
                else f"Committed memory {new_mem.memory_id[:8]} cleanly."
            )
        else:
            # Store incoming memory as immediately inactive (quarantined) so audit trail keeps complete provenance
            new_mem.valid_to = ts
            new_mem.metadata = {**new_mem.metadata, "firewall_quarantined": True}
            self.store.insert_memory(new_mem)
            for ev in resolved_events:
                self.store.insert_contradiction(ev)
            msg = "Contradiction Firewall blocked overwrite: " + "; ".join(rejection_reasons)

        return CommitMemoryResult(
            memory=new_mem,
            contradictions=resolved_events,
            superseded_memory_ids=superseded_ids,
            accepted=accepted,
            message=msg,
        )

    def promote_memory(self, memory_id: str, datapack_id: Optional[str] = None) -> Optional[MemoryRecord]:
        dp_id = self._resolve_dp(datapack_id)
        return self.store.promote_memory(dp_id, memory_id)

    # ---------- First-Class Decision Traces + Active Contradiction Firewall ----------
    def record_decision(
        self,
        agent_id: str,
        action_type: str,
        trigger_context: str,
        proposed_action: str,
        reasoning_steps: Optional[List[str]] = None,
        plan: str = "",
        tool_calls: Optional[List[ToolCallRecord]] = None,
        rejected_alternatives: Optional[List[str]] = None,
        parent_trace_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        datapack_id: Optional[str] = None,
        entity_key: str = "",
        attribute: str = "",
        value_repr: str = "",
        polarity: Optional[Polarity] = None,
        numeric_value: Optional[float] = None,
        numeric_unit: str = "",
        agent_authority: AuthorityLevel = AuthorityLevel.AGENT_LEARNING,
        decision_timestamp: Optional[str] = None,
        top_k: int = 5,
    ) -> DecisionTrace:
        t0 = time.perf_counter()
        dp_id = self._resolve_dp(datapack_id)
        ts = decision_timestamp or iso_now()
        cid = self.store.ensure_conversation(
            datapack_id=dp_id,
            agent_id=agent_id,
            title=f"{action_type}: {trigger_context[:60]}",
            conversation_id=conversation_id,
        )

        # 1. Extract structured claim prioritizing proposed_action (prevents trigger-number pollution & honors refusals)
        action_claim = extract_action_claim(
            proposed_action=proposed_action,
            trigger_context=trigger_context,
            entity_key=entity_key,
            attribute=attribute,
            value_repr=value_repr,
            polarity=polarity,
            numeric_value=numeric_value,
            numeric_unit=numeric_unit,
        )

        # 2. Retrieve relevant context via Meko hybrid context_search
        query_text = f"{trigger_context} {proposed_action}"
        retrieved_hits, savings = self.store.context_search(
            datapack_id=dp_id,
            query=query_text,
            agent_id=agent_id,
            conversation_id=cid,
            limit=top_k,
            as_of=decision_timestamp,
            query_entity=action_claim.entity_key,
            query_attribute=action_claim.attribute,
        )

        # 3. Run Active Contradiction Firewall against active memories (as of ts)
        trace_id = str(uuid.uuid4())
        active_memories = (
            self.store.list_memories(dp_id, as_of=decision_timestamp)
            if decision_timestamp
            else self.store.list_memories(dp_id, active_only=True)
        )
        all_memories = self.store.list_memories(dp_id, active_only=False)
        superseded_memories = [m for m in all_memories if m.superseded_by is not None]
        active_by_id = {m.memory_id: m for m in active_memories}

        contradictions, _ = detect_hybrid_contradictions(
            datapack_id=dp_id,
            incoming_text=f"{trigger_context} -> {proposed_action}",
            incoming_claim=action_claim,
            incoming_authority=agent_authority,
            active_memories=active_memories,
            semantic_arbitrator=self.semantic_arbitrator,
            trace_id=trace_id,
            is_action_check=True,
            trigger_context=trigger_context,
            proposed_action=proposed_action,
        )
        stale_contradictions = detect_stale_reference_contradictions(
            datapack_id=dp_id,
            incoming_text=proposed_action,
            incoming_claim=action_claim,
            incoming_authority=agent_authority,
            superseded_memories=superseded_memories,
            active_by_id=active_by_id,
            trace_id=trace_id,
        )
        # Deduplicate by existing_memory_id
        seen_mem_ids = {c.existing_memory_id for c in contradictions}
        for sc in stale_contradictions:
            if sc.existing_memory_id not in seen_mem_ids:
                contradictions.append(sc)
                seen_mem_ids.add(sc.existing_memory_id)

        # 4. Build policy check ledger
        policy_checks: List[PolicyCheckRecord] = []
        conflicting_mem_ids = {c.existing_memory_id for c in contradictions}
        for c in contradictions:
            policy_checks.append(
                PolicyCheckRecord(
                    policy_memory_id=c.existing_memory_id,
                    policy_summary=c.existing_content[:160],
                    passed=False,
                    reason=c.explanation,
                    authority_level=c.existing_authority,
                )
            )
        for hit in retrieved_hits:
            if hit.memory_id not in conflicting_mem_ids and (
                hit.memory_type == MemoryType.POLICY
                or hit.authority_level in (AuthorityLevel.COMPLIANCE_POLICY, AuthorityLevel.HUMAN_OVERRIDE)
            ):
                policy_checks.append(
                    PolicyCheckRecord(
                        policy_memory_id=hit.memory_id,
                        policy_summary=hit.content[:160],
                        passed=True,
                        reason="Proposed action aligns with active policy.",
                        authority_level=hit.authority_level,
                    )
                )

        # 5. Determine decision outcome
        has_critical_or_high = any(
            c.severity in (ConflictSeverity.CRITICAL, ConflictSeverity.HIGH) for c in contradictions
        )
        if has_critical_or_high:
            outcome = DecisionOutcome.BLOCKED
            outcome_reason = (
                f"Blocked by MekoTrace Contradiction Firewall ({len(contradictions)} active conflict(s)): "
                + contradictions[0].explanation
            )
        elif contradictions:
            outcome = DecisionOutcome.ESCALATED
            outcome_reason = (
                f"Escalated for review ({len(contradictions)} medium conflict(s)): "
                + contradictions[0].explanation
            )
        else:
            outcome = DecisionOutcome.EXECUTED
            outcome_reason = (
                f"Verified against {len(retrieved_hits)} retrieved Meko context items with zero contradictions."
            )

        steps = list(reasoning_steps or [])
        if not steps:
            steps = [
                f"Retrieved {len(retrieved_hits)} memories from Meko datapack (saved {savings.saved_pct}% tokens).",
                f"Evaluated proposed action '{proposed_action}' against {len(active_memories)} active memories.",
                outcome_reason,
            ]

        final_rejected = list(rejected_alternatives or [])
        if outcome == DecisionOutcome.BLOCKED and proposed_action not in final_rejected:
            final_rejected.append(f"[FIREWALL BLOCKED] {proposed_action}")

        # 6. Persist contradictions & conversation turn (Meko decision trace turn attribution)
        for c in contradictions:
            self.store.insert_contradiction(c)

        plan_steps = [plan] if plan else [
            f"Retrieve active Meko context for {action_claim.entity_key}.{action_claim.attribute}",
            f"Evaluate proposed {action_type} through MekoTrace Contradiction Firewall",
            f"Record outcome={outcome.value} with verified SHA-256 artifact",
        ]
        self.store.add_conversation_turn(
            datapack_id=dp_id,
            conversation_id=cid,
            agent_id=agent_id,
            input_text=f"[{action_type}] {trigger_context}",
            output_text=f"Outcome={outcome.value}: {outcome_reason}",
            reasoning="\n".join(steps),
            plan=plan_steps,
        )

        # 7. Store immutable SHA-256 audit artifact (Meko artifact_put)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        trace = DecisionTrace(
            trace_id=trace_id,
            parent_trace_id=parent_trace_id,
            datapack_id=dp_id,
            conversation_id=cid,
            agent_id=agent_id,
            action_type=action_type,
            trigger_context=trigger_context,
            proposed_action=proposed_action,
            retrieved_memories=retrieved_hits,
            reasoning_steps=steps,
            plan=plan or f"Evaluate {action_type} under active Meko policies.",
            tool_calls=list(tool_calls or []),
            rejected_alternatives=final_rejected,
            policy_checks=policy_checks,
            contradiction_ids=[c.contradiction_id for c in contradictions],
            contradictions=contradictions,
            outcome=outcome,
            outcome_reason=outcome_reason,
            artifact_hash="",
            latency_ms=latency_ms,
            tokens_sent=savings.tokens_sent,
            tokens_saved=savings.tokens_saved,
            created_at=ts,
        )

        art = self.store.put_artifact(
            datapack_id=dp_id,
            filename=f"decision_trace_{trace_id[:12]}.json",
            payload=trace.model_dump(),
            agent_id=agent_id,
            conversation_id=cid,
        )
        trace.artifact_hash = art["content_hash"]
        self.store.insert_decision_trace(trace)
        return trace

    # ---------- Time-Travel State Inspection ----------
    def time_travel_state(
        self,
        as_of: str,
        datapack_id: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
    ) -> List[MemoryRecord]:
        """Reconstruct exact active agent memory snapshot as of timestamp `as_of`."""
        dp_id = self._resolve_dp(datapack_id)
        return self.store.list_memories(dp_id, as_of=as_of, memory_type=memory_type)

    # ---------- Counterfactual / Temporal Decision Replay ----------
    def replay_decision(
        self,
        trace_id: str,
        as_of: Optional[str] = None,
        counterfactual_memories: Optional[List[MemoryRecord]] = None,
    ) -> ReplayResult:
        """Replay a past decision against memory state at `as_of` (defaults to current live state) or counterfactual state."""
        original = self.store.get_decision_trace(trace_id)
        if not original:
            raise ValueError(f"Decision trace '{trace_id}' not found.")

        replay_ts = as_of or iso_now()
        if counterfactual_memories is not None:
            active_at_replay = list(counterfactual_memories)
        else:
            active_at_replay = self.store.list_memories(original.datapack_id, as_of=replay_ts)

        action_claim = extract_action_claim(
            proposed_action=original.proposed_action,
            trigger_context=original.trigger_context,
        )
        replayed_hits, _ = self.store.context_search(
            datapack_id=original.datapack_id,
            query=f"{original.trigger_context} {original.proposed_action}",
            agent_id="mekotrace_replayer",
            conversation_id=original.conversation_id,
            limit=5,
            as_of=replay_ts if counterfactual_memories is None else None,
            query_entity=action_claim.entity_key,
            query_attribute=action_claim.attribute,
        )

        replayed_contradictions, _ = detect_hybrid_contradictions(
            datapack_id=original.datapack_id,
            incoming_text=f"{original.trigger_context} -> {original.proposed_action}",
            incoming_claim=action_claim,
            incoming_authority=AuthorityLevel.AGENT_LEARNING,
            active_memories=active_at_replay,
            semantic_arbitrator=self.semantic_arbitrator,
            trace_id=original.trace_id,
            is_action_check=True,
            trigger_context=original.trigger_context,
            proposed_action=original.proposed_action,
        )

        replayed_checks = [
            PolicyCheckRecord(
                policy_memory_id=c.existing_memory_id,
                policy_summary=c.existing_content[:160],
                passed=False,
                reason=c.explanation,
                authority_level=c.existing_authority,
            )
            for c in replayed_contradictions
        ]

        has_crit_high = any(
            c.severity in (ConflictSeverity.CRITICAL, ConflictSeverity.HIGH) for c in replayed_contradictions
        )
        if has_crit_high:
            replayed_outcome = DecisionOutcome.BLOCKED
        elif replayed_contradictions:
            replayed_outcome = DecisionOutcome.ESCALATED
        else:
            replayed_outcome = DecisionOutcome.EXECUTED

        orig_mem_ids = [h.memory_id for h in original.retrieved_memories]
        replay_mem_ids = [h.memory_id for h in replayed_hits]
        added_since = [mid for mid in replay_mem_ids if mid not in orig_mem_ids]
        superseded_since = [mid for mid in orig_mem_ids if mid not in replay_mem_ids]

        changed = replayed_outcome != original.outcome
        if changed:
            explanation = (
                f"Decision outcome shifted from '{original.outcome.value}' (at {original.created_at}) "
                f"to '{replayed_outcome.value}' (at {replay_ts}) due to updated active memory/policy context."
            )
        else:
            explanation = (
                f"Decision outcome remains '{replayed_outcome.value}' across replay at {replay_ts} "
                f"({len(replayed_contradictions)} conflict(s) detected)."
            )

        return ReplayResult(
            original_trace_id=original.trace_id,
            replay_as_of=replay_ts,
            original_timestamp=original.created_at,
            original_outcome=original.outcome,
            replayed_outcome=replayed_outcome,
            outcome_changed=changed,
            original_memory_ids=orig_mem_ids,
            replayed_memory_ids=replay_mem_ids,
            added_memories_since=added_since,
            superseded_memories_since=superseded_since,
            replayed_contradictions=replayed_contradictions,
            replayed_policy_checks=replayed_checks,
            explanation=explanation,
        )

    # ---------- Decision Lineage DAG Traversal ----------
    def get_lineage(self, trace_id: str) -> Dict[str, Any]:
        """Return full ancestor chain, current trace, descendant traces, and cited memory provenance."""
        current = self.store.get_decision_trace(trace_id)
        if not current:
            raise ValueError(f"Decision trace '{trace_id}' not found.")

        ancestors: List[DecisionTrace] = []
        cursor = current.parent_trace_id
        visited = {current.trace_id}
        while cursor and cursor not in visited:
            visited.add(cursor)
            parent = self.store.get_decision_trace(cursor)
            if not parent:
                break
            ancestors.append(parent)
            cursor = parent.parent_trace_id
        ancestors.reverse()

        children = self.store.get_child_traces(current.trace_id)

        # Memory provenance including supersession chains
        cited_memories: List[Dict[str, Any]] = []
        for hit in current.retrieved_memories:
            mem = self.store.get_memory(hit.memory_id)
            if mem:
                cited_memories.append(
                    {
                        "memory_id": mem.memory_id,
                        "content": mem.content,
                        "memory_type": mem.memory_type.value,
                        "authority_level": mem.authority_level.value,
                        "promotion_state": mem.promotion_state.value,
                        "valid_from": mem.valid_from,
                        "valid_to": mem.valid_to,
                        "superseded_by": mem.superseded_by,
                        "score": hit.score,
                    }
                )

        artifact = self.store.get_artifact(current.datapack_id, current.artifact_hash)
        return {
            "trace": current.model_dump(),
            "ancestors": [a.model_dump() for a in ancestors],
            "descendants": [c.model_dump() for c in children],
            "cited_memories": cited_memories,
            "artifact_verified": artifact is not None,
            "artifact_hash": current.artifact_hash,
        }

    # ---------- Human Override Resolution ----------
    def resolve_contradiction(
        self,
        contradiction_id: str,
        resolved_by: str,
        resolution_note: str,
        action: str = "human_override",  # "human_override" | "dismiss" | "accept_incoming"
    ) -> ContradictionEvent:
        status_map = {
            "human_override": ContradictionStatus.HUMAN_OVERRIDDEN,
            "dismiss": ContradictionStatus.DISMISSED,
            "accept_incoming": ContradictionStatus.AUTO_RESOLVED_INCOMING,
        }
        status = status_map.get(action, ContradictionStatus.HUMAN_OVERRIDDEN)
        updated = self.store.update_contradiction_status(
            contradiction_id=contradiction_id,
            status=status,
            resolved_by=resolved_by,
            resolution_note=resolution_note,
            resolution_strategy=action,
        )
        if not updated:
            raise ValueError(f"Contradiction '{contradiction_id}' not found.")

        # If human accepts a quarantined incoming memory, activate it, sync to remote Meko if needed, and supersede old memory
        if action in ("human_override", "accept_incoming") and updated.incoming_memory_id:
            inc = self.store.get_memory(updated.incoming_memory_id)
            if inc and inc.valid_to is not None:
                now = iso_now()
                cleaned_meta = {k: v for k, v in inc.metadata.items() if k != "firewall_quarantined"}
                with self.store._lock:
                    self.store._conn.execute(
                        "UPDATE memories SET valid_to = NULL, authority_level = ?, promotion_state = 'promoted', metadata_json = ?, updated_at = ? WHERE memory_id = ?",
                        (AuthorityLevel.HUMAN_OVERRIDE.value, json.dumps(cleaned_meta), now, inc.memory_id),
                    )
                    self.store._conn.commit()
                inc.valid_to = None
                inc.authority_level = AuthorityLevel.HUMAN_OVERRIDE
                inc.metadata = cleaned_meta
                self.store.supersede_memory(updated.existing_memory_id, inc.memory_id, valid_to=now)
                if self.store.mode == "mcp":
                    if not inc.remote_memory_id:
                        self.store.sync_memory_to_remote(inc)
                    if inc.remote_memory_id:
                        self.store.promote_memory(inc.datapack_id, inc.memory_id)

        return updated

    # ---------- Queries & Metrics ----------
    def get_metrics(self, datapack_id: Optional[str] = None) -> Dict[str, Any]:
        dp_id = self._resolve_dp(datapack_id)
        metrics = self.store.get_datapack_metrics(dp_id)
        metrics["semantic_llm"] = self.get_semantic_llm_telemetry()
        return metrics

    def list_memories(
        self,
        datapack_id: Optional[str] = None,
        active_only: bool = False,
        memory_type: Optional[MemoryType] = None,
    ) -> List[MemoryRecord]:
        dp_id = self._resolve_dp(datapack_id)
        return self.store.list_memories(dp_id, active_only=active_only, memory_type=memory_type)

    def list_traces(self, datapack_id: Optional[str] = None, limit: int = 100) -> List[DecisionTrace]:
        dp_id = self._resolve_dp(datapack_id)
        return self.store.list_decision_traces(dp_id, limit=limit)

    def list_contradictions(
        self, datapack_id: Optional[str] = None, status: Optional[ContradictionStatus] = None
    ) -> List[ContradictionEvent]:
        dp_id = self._resolve_dp(datapack_id)
        return self.store.list_contradictions(dp_id, status=status)

    def list_context_gaps(self, datapack_id: Optional[str] = None):
        dp_id = self._resolve_dp(datapack_id)
        return self.store.list_context_gaps(dp_id)
