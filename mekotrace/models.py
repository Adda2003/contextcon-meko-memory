"""Typed domain models for MekoTrace aligned with YugabyteDB Meko primitives."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_now() -> str:
    return utc_now().isoformat()


class MemoryType(str, Enum):
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PROCEDURAL = "procedural"
    POLICY = "policy"


class AuthorityLevel(str, Enum):
    AGENT_LEARNING = "agent_learning"
    VERIFIED_PROMOTED = "verified_promoted"
    COMPLIANCE_POLICY = "compliance_policy"
    HUMAN_OVERRIDE = "human_override"


AUTHORITY_RANK: Dict[AuthorityLevel, int] = {
    AuthorityLevel.AGENT_LEARNING: 1,
    AuthorityLevel.VERIFIED_PROMOTED: 2,
    AuthorityLevel.COMPLIANCE_POLICY: 3,
    AuthorityLevel.HUMAN_OVERRIDE: 4,
}


class PromotionState(str, Enum):
    LEARNING = "learning"
    KEPT = "kept"
    PROMOTED = "promoted"


class Polarity(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    NEUTRAL = "neutral"


class ConflictType(str, Enum):
    NUMERIC_CONFLICT = "numeric_conflict"
    POLARITY_CONFLICT = "polarity_conflict"
    STATE_VALUE_CONFLICT = "state_value_conflict"
    TEMPORAL_STALE_ACTION = "temporal_stale_action"
    SEMANTIC_CONFLICT = "semantic_conflict"


class ConflictSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ContradictionStatus(str, Enum):
    OPEN = "open"
    AUTO_RESOLVED_EXISTING = "auto_resolved_existing"
    AUTO_RESOLVED_INCOMING = "auto_resolved_incoming"
    HUMAN_OVERRIDDEN = "human_overridden"
    DISMISSED = "dismissed"


class DecisionOutcome(str, Enum):
    EXECUTED = "executed"
    BLOCKED = "blocked"
    ESCALATED = "escalated"
    OVERRIDDEN = "overridden"


class ResolutionPolicy(str, Enum):
    AUTHORITY_WINS = "authority_wins"
    RECENCY_WINS = "recency_wins"
    BLOCK_FOR_HUMAN = "block_for_human"


class Datapack(BaseModel):
    datapack_id: str
    datapack_name: str
    description: str = ""
    backend_mode: str = "local"
    remote_datapack_id: Optional[str] = None
    created_at: str = Field(default_factory=iso_now)
    updated_at: str = Field(default_factory=iso_now)


class MemoryRecord(BaseModel):
    memory_id: str
    datapack_id: str
    memory_type: MemoryType = MemoryType.SEMANTIC
    content: str
    entity_key: str = ""
    attribute: str = ""
    value_repr: str = ""
    polarity: Polarity = Polarity.NEUTRAL
    numeric_value: Optional[float] = None
    numeric_unit: str = ""
    authority_level: AuthorityLevel = AuthorityLevel.AGENT_LEARNING
    promotion_state: PromotionState = PromotionState.LEARNING
    agent_id: str = "meko_agent"
    conversation_id: str = ""
    valid_from: str = Field(default_factory=iso_now)
    valid_to: Optional[str] = None
    superseded_by: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    content_hash: str = ""
    remote_memory_id: Optional[str] = None
    created_at: str = Field(default_factory=iso_now)
    updated_at: str = Field(default_factory=iso_now)

    @property
    def is_active(self) -> bool:
        return self.valid_to is None and self.superseded_by is None


class RetrievedMemoryHit(BaseModel):
    memory_id: str
    content: str
    memory_type: MemoryType
    authority_level: AuthorityLevel
    promotion_state: PromotionState
    score: float
    raw_similarity_score: float
    source: str = "memory"  # "memory" | "knowledge_base" | "conversation"
    valid_from: str = ""
    valid_to: Optional[str] = None
    entity_key: str = ""
    attribute: str = ""


class ToolCallRecord(BaseModel):
    tool: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    result_summary: str = ""
    latency_ms: float = 0.0
    ok: bool = True


class PolicyCheckRecord(BaseModel):
    policy_memory_id: str
    policy_summary: str
    passed: bool
    reason: str
    authority_level: AuthorityLevel = AuthorityLevel.COMPLIANCE_POLICY


class ContradictionEvent(BaseModel):
    contradiction_id: str
    datapack_id: str
    conflict_type: ConflictType
    severity: ConflictSeverity
    existing_memory_id: str
    existing_content: str = ""
    existing_authority: AuthorityLevel = AuthorityLevel.AGENT_LEARNING
    incoming_memory_id: Optional[str] = None
    incoming_content: str = ""
    incoming_authority: AuthorityLevel = AuthorityLevel.AGENT_LEARNING
    trace_id: Optional[str] = None
    entity_key: str = ""
    attribute: str = ""
    explanation: str
    detection_source: str = "deterministic"  # "deterministic" | "semantic_llm"
    confidence: float = 1.0
    status: ContradictionStatus = ContradictionStatus.OPEN
    resolution_strategy: str = ""
    resolved_by: str = ""
    resolution_note: str = ""
    created_at: str = Field(default_factory=iso_now)
    resolved_at: Optional[str] = None


class DecisionTrace(BaseModel):
    trace_id: str
    parent_trace_id: Optional[str] = None
    datapack_id: str
    conversation_id: str = ""
    agent_id: str
    action_type: str
    trigger_context: str
    proposed_action: str
    retrieved_memories: List[RetrievedMemoryHit] = Field(default_factory=list)
    reasoning_steps: List[str] = Field(default_factory=list)
    plan: str = ""
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    rejected_alternatives: List[str] = Field(default_factory=list)
    policy_checks: List[PolicyCheckRecord] = Field(default_factory=list)
    contradiction_ids: List[str] = Field(default_factory=list)
    contradictions: List[ContradictionEvent] = Field(default_factory=list)
    outcome: DecisionOutcome = DecisionOutcome.EXECUTED
    outcome_reason: str = ""
    artifact_hash: str = ""
    latency_ms: float = 0.0
    tokens_sent: int = 0
    tokens_saved: int = 0
    created_at: str = Field(default_factory=iso_now)


class ReplayResult(BaseModel):
    original_trace_id: str
    replay_as_of: str
    original_timestamp: str
    original_outcome: DecisionOutcome
    replayed_outcome: DecisionOutcome
    outcome_changed: bool
    original_memory_ids: List[str] = Field(default_factory=list)
    replayed_memory_ids: List[str] = Field(default_factory=list)
    added_memories_since: List[str] = Field(default_factory=list)
    superseded_memories_since: List[str] = Field(default_factory=list)
    replayed_contradictions: List[ContradictionEvent] = Field(default_factory=list)
    replayed_policy_checks: List[PolicyCheckRecord] = Field(default_factory=list)
    explanation: str = ""


class ContextGap(BaseModel):
    gap_id: str
    datapack_id: str
    query_key: str
    query_text: str
    quality: str  # "empty" | "weak"
    tool: str
    top_score: float = 0.0
    ask_count: int = 1
    state: str = "open"  # "open" | "taught" | "dismissed"
    taught_memory_id: Optional[str] = None
    last_at: str = Field(default_factory=iso_now)


class TokenSavingsSummary(BaseModel):
    tokens_sent: int = 0
    tokens_saved: int = 0
    tokens_if_raw: int = 10000
    saved_pct: float = 0.0


class CommitMemoryResult(BaseModel):
    memory: MemoryRecord
    contradictions: List[ContradictionEvent] = Field(default_factory=list)
    superseded_memory_ids: List[str] = Field(default_factory=list)
    accepted: bool = True
    message: str = ""
