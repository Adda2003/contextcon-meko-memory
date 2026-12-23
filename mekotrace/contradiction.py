"""Active Contradiction & Drift Firewall for MekoTrace.

Detects semantic, numerical, polarity, state-value, and temporal staleness contradictions
when committing new memories or evaluating proposed agent decisions against active context.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import List, Optional, Tuple

from mekotrace.embeddings import hybrid_score, normalize_token, tokenize
from mekotrace.models import (
    AUTHORITY_RANK,
    AuthorityLevel,
    ConflictSeverity,
    ConflictType,
    ContradictionEvent,
    ContradictionStatus,
    MemoryRecord,
    MemoryType,
    Polarity,
    ResolutionPolicy,
    iso_now,
)


DENY_PATTERNS = re.compile(
    r"\b(cannot|can't|must not|never|prohibited|forbidden|disallowed|blocked|banned|"
    r"denied|not allowed|do not|don't|freeze|frozen|suspend|suspended|disable|disabled|"
    r"revoke|revoked|reject|rejected|no auto|without vp|require[sd]? (?:vp|cfo|human|manual|security) "
    r"(?:sign-?off|approval))\b",
    re.IGNORECASE,
)

ALLOW_PATTERNS = re.compile(
    r"\b(allowed|permitted|authorized|auto-?approve[sd]?|auto-?refund|enable[sd]?|"
    r"can automatically|may automatically|unrestricted|bypass approval|skip approval|"
    r"grant(?:ed)? access|proceed without|override enabled|activate[sd]?)\b",
    re.IGNORECASE,
)

NUMERIC_PATTERN = re.compile(
    r"(?:\$\s*(\d[\d,]*(?:\.\d+)?)\s*(k|m)?\b)|"
    r"\b(\d[\d,]*(?:\.\d+)?)\s*(usd|dollars?|%|pct|percent|ms|seconds?|sec|s|minutes?|min|hours?|hr|days?|gb|mb|requests?|rpm|rps)\b",
    re.IGNORECASE,
)

# Recognize common structured target states (regions, statuses, tiers, environments, models)
REGION_PATTERN = re.compile(r"\b(us-east-1|us-west-2|eu-west-1|eu-central-1|ap-south-1|ap-northeast-1)\b", re.IGNORECASE)
STATUS_PATTERN = re.compile(
    r"\b(frozen|active|deprecated|quarantined|read-only|maintenance|archived|decommissioned|production|staging)\b",
    re.IGNORECASE,
)
VERSION_PATTERN = re.compile(r"\b(v\d+(?:\.\d+)*|tls\s*1\.[0-3]|postgres\s*\d+)\b", re.IGNORECASE)


@dataclass
class ExtractedClaim:
    entity_key: str
    attribute: str
    value_repr: str
    polarity: Polarity
    numeric_value: Optional[float]
    numeric_unit: str
    is_upper_bound: bool = False  # e.g. "max $500", "capped at $500", "above $500 requires approval"


UPPER_BOUND_RE = re.compile(
    r"\b(cap(?:ped)?|limit(?:ed)?|max(?:imum)?|at most|up to|no more than|above|exceed(?:ing|s)?|over)\b",
    re.IGNORECASE,
)

ENTITY_HINTS = [
    (re.compile(r"\b(eu-west(?:-1)?|eu_west|emea|european)\b", re.I), "region_eu_west"),
    (re.compile(r"\b(eu-central(?:-1)?|eu_central|dach)\b", re.I), "region_eu_central"),
    (re.compile(r"\b(us-east(?:-1)?|us_east)\b", re.I), "region_us_east"),
    (re.compile(r"\b(us-west(?:-2)?|us_west)\b", re.I), "region_us_west"),
    (re.compile(r"\b(ap-south(?:-1)?|ap_south)\b", re.I), "region_ap_south"),
    (re.compile(r"\b(payments?-?db|billing-?db|ledger-?db|checkout-?service|payments?-?api|pci\s+vault|pci\s+card|stripe\s+payout)\b", re.I), "payments_service"),
    (re.compile(r"\b(auth-?service|identity-?provider|sso-?gateway|iam)\b", re.I), "auth_service"),
    (re.compile(r"\b(prod(?:uction)?[\s_\-]+cluster|primary[\s_\-]+cluster|yugabyte(?:db)?[\s_\-]+(?:cluster|prod|standby)|staging[\s_\-]+cluster|database[\s_\-]+engine)\b", re.I), "prod_cluster"),
    (re.compile(r"\b(tenant\s+[a-z0-9\-]+|account\s+#?[a-z0-9\-]+|customer\s+[a-z0-9\-]+)\b", re.I), None),
    (re.compile(r"\b(enterprise\s+sla|enterprise\s+tier|enterprise\s+customer|enterprise\s+renewal|enterprise\s+sev1|enterprise\s+admin|enterprise)\b", re.I), "tier_enterprise"),
    (re.compile(r"\b(starter\s+tier|starter\s+renewal|starter\s+queue|free\s+tier|smb\s+customer|smb\s+renewal)\b", re.I), "tier_starter"),
]

ATTR_HINTS = [
    (re.compile(r"\b(auto-?refund|refund|reimburse|credit\s+memo|payout|chargeback|service\s+credit|partial\s+credit)\b", re.I), "auto_refund_policy"),
    (re.compile(r"\b(discount|rebate|price\s+override)\b", re.I), "discount_limit"),
    (re.compile(r"\b(failover|fallback|dr\s+region|dr\s+target|standby\s+region|primary\s+region|secondary\s+region)\b", re.I), "failover_region"),
    (re.compile(r"\b(deploy(?:ment)?|release|rollout|change\s+freeze|hotfix|canary|schema\s+drop)\b", re.I), "deployment_policy"),
    (re.compile(r"\b(pii|gdpr|hipaa|export|data\s+residency|redaction|pan\s+logging|anonymized\s+metrics)\b", re.I), "data_compliance"),
    (re.compile(r"\b(retention|ttl|log\s+archive|audit\s+logs|cache\s+retention)\b", re.I), "retention_window"),
    (re.compile(r"\b(timeout|retry|rate\s+limit|quota|rps|rpm|token\s+ttl)\b", re.I), "runtime_threshold"),
    (re.compile(r"\b(api\s+key|secret|credential|rotation|tls|postgres\d*|database\s+engine|port\s+exposure|role\s+elevation|webhook)\b", re.I), "security_policy"),
    (re.compile(r"\b(sla|escalat(?:e|ion)|response\s+time|sev1)\b", re.I), "support_sla"),
    (re.compile(r"\b(account\s+status|billing\s+state|compliance\s+state|shard\s+state|cluster\s+state|invoice\s+waiver|frozen\s+account)\b", re.I), "account_status"),
]


def extract_numeric(text: str) -> Tuple[Optional[float], str]:
    m = NUMERIC_PATTERN.search(text)
    if not m:
        return None, ""
    if m.group(1):
        val = float(m.group(1).replace(",", ""))
        mult = (m.group(2) or "").lower()
        if mult == "k":
            val *= 1_000.0
        elif mult == "m":
            val *= 1_000_000.0
        return val, "usd"
    val = float(m.group(3).replace(",", ""))
    unit = (m.group(4) or "").lower()
    if unit in ("dollar", "dollars", "usd"):
        unit = "usd"
    elif unit in ("percent", "%", "pct"):
        unit = "pct"
    elif unit in ("sec", "second", "seconds", "s"):
        unit = "sec"
    elif unit in ("min", "minute", "minutes"):
        unit = "min"
    elif unit in ("hr", "hour", "hours"):
        unit = "hour"
    elif unit in ("day", "days"):
        unit = "day"
    return val, unit


def extract_claim(
    text: str,
    entity_key: str = "",
    attribute: str = "",
    value_repr: str = "",
    polarity: Optional[Polarity] = None,
    numeric_value: Optional[float] = None,
    numeric_unit: str = "",
) -> ExtractedClaim:
    # 1. Entity key
    resolved_entity = entity_key.strip().lower()
    if not resolved_entity:
        for pat, label in ENTITY_HINTS:
            m = pat.search(text)
            if m:
                resolved_entity = label if label else re.sub(r"[^a-z0-9]+", "_", m.group(0).lower()).strip("_")
                break
        if not resolved_entity:
            toks = tokenize(text)
            resolved_entity = "_".join(toks[:2]) if toks else "general"

    # 2. Attribute
    resolved_attr = attribute.strip().lower()
    if not resolved_attr:
        for pat, label in ATTR_HINTS:
            if pat.search(text):
                resolved_attr = label
                break
        if not resolved_attr:
            resolved_attr = "general_rule"

    # 3. Numeric
    num_val, num_unit = numeric_value, numeric_unit
    if num_val is None:
        num_val, num_unit = extract_numeric(text)

    # 4. Polarity
    resolved_pol = polarity
    if resolved_pol is None or resolved_pol == Polarity.NEUTRAL:
        has_deny = bool(DENY_PATTERNS.search(text))
        has_allow = bool(ALLOW_PATTERNS.search(text))
        if has_deny and not has_allow:
            resolved_pol = Polarity.DENY
        elif has_allow and not has_deny:
            resolved_pol = Polarity.ALLOW
        elif has_deny and has_allow:
            # Phrases like "cannot auto-refund" or "no auto-approve above $500" are restrictive (DENY)
            if re.search(r"\b(cannot|can't|must not|never|no auto|prohibited|forbidden|without|require)\b", text, re.I):
                resolved_pol = Polarity.DENY
            else:
                resolved_pol = Polarity.ALLOW
        else:
            resolved_pol = Polarity.NEUTRAL

    # 5. Value representation (most specific first: failover region -> version -> status -> numeric)
    resolved_val = value_repr.strip().lower()
    if not resolved_val:
        if resolved_attr == "failover_region":
            regions = REGION_PATTERN.findall(text.lower())
            if regions:
                # Use the last region mentioned (usually the target: "failover to eu-central-1")
                resolved_val = regions[-1]
        if not resolved_val:
            ver = VERSION_PATTERN.search(text.lower())
            if ver:
                resolved_val = re.sub(r"\s+", "", ver.group(1))
        if not resolved_val:
            st = STATUS_PATTERN.search(text.lower())
            if st:
                resolved_val = st.group(1)
        if not resolved_val and num_val is not None:
            resolved_val = f"{num_val:g}{num_unit}"

    is_upper = bool(UPPER_BOUND_RE.search(text))
    return ExtractedClaim(
        entity_key=resolved_entity,
        attribute=resolved_attr,
        value_repr=resolved_val,
        polarity=resolved_pol,
        numeric_value=num_val,
        numeric_unit=num_unit,
        is_upper_bound=is_upper,
    )


def _severity_for(existing: MemoryRecord, conflict_type: ConflictType) -> ConflictSeverity:
    if existing.authority_level in (AuthorityLevel.HUMAN_OVERRIDE, AuthorityLevel.COMPLIANCE_POLICY):
        return ConflictSeverity.CRITICAL
    if existing.memory_type == MemoryType.POLICY or existing.authority_level == AuthorityLevel.VERIFIED_PROMOTED:
        return ConflictSeverity.HIGH
    if conflict_type == ConflictType.TEMPORAL_STALE_ACTION:
        return ConflictSeverity.HIGH
    return ConflictSeverity.MEDIUM


def detect_memory_contradictions(
    datapack_id: str,
    incoming_text: str,
    incoming_claim: ExtractedClaim,
    incoming_authority: AuthorityLevel,
    active_memories: List[MemoryRecord],
    incoming_memory_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    is_action_check: bool = False,
) -> List[ContradictionEvent]:
    """Compare an incoming memory or proposed agent action against active memories."""
    events: List[ContradictionEvent] = []

    for mem in active_memories:
        if incoming_memory_id and mem.memory_id == incoming_memory_id:
            continue
        if not mem.is_active:
            continue

        # Check scope alignment: same entity+attribute OR strong semantic overlap on same attribute
        same_entity = (
            bool(incoming_claim.entity_key)
            and bool(mem.entity_key)
            and normalize_token(incoming_claim.entity_key) == normalize_token(mem.entity_key)
        )
        same_attr = (
            bool(incoming_claim.attribute)
            and bool(mem.attribute)
            and normalize_token(incoming_claim.attribute) == normalize_token(mem.attribute)
        )
        sim, raw_cos = hybrid_score(
            incoming_text,
            mem.content,
            doc_entity=mem.entity_key,
            doc_attribute=mem.attribute,
            query_entity=incoming_claim.entity_key,
            query_attribute=incoming_claim.attribute,
        )

        # Must share entity+attribute OR high semantic proximity with matching attribute
        if not ((same_entity and same_attr) or (same_attr and sim >= 0.42) or (same_entity and sim >= 0.50)):
            continue

        # 1. Numeric threshold / limit conflict
        if (
            mem.numeric_value is not None
            and incoming_claim.numeric_value is not None
            and (not mem.numeric_unit or not incoming_claim.numeric_unit or mem.numeric_unit == incoming_claim.numeric_unit)
        ):
            mem_is_bound = bool(UPPER_BOUND_RE.search(mem.content)) or mem.memory_type == MemoryType.POLICY
            if is_action_check and mem_is_bound:
                # Action violates upper bound (e.g., refund $1,200 when policy caps at $500)
                if incoming_claim.numeric_value > mem.numeric_value:
                    events.append(
                        ContradictionEvent(
                            contradiction_id=str(uuid.uuid4()),
                            datapack_id=datapack_id,
                            conflict_type=ConflictType.NUMERIC_CONFLICT,
                            severity=_severity_for(mem, ConflictType.NUMERIC_CONFLICT),
                            existing_memory_id=mem.memory_id,
                            existing_content=mem.content,
                            existing_authority=mem.authority_level,
                            incoming_memory_id=incoming_memory_id,
                            incoming_content=incoming_text,
                            incoming_authority=incoming_authority,
                            trace_id=trace_id,
                            entity_key=mem.entity_key or incoming_claim.entity_key,
                            attribute=mem.attribute or incoming_claim.attribute,
                            explanation=(
                                f"Proposed value {incoming_claim.numeric_value:g} {incoming_claim.numeric_unit} "
                                f"exceeds active {mem.authority_level.value} limit of "
                                f"{mem.numeric_value:g} {mem.numeric_unit}."
                            ),
                        )
                    )
                    continue
            elif not is_action_check and abs(incoming_claim.numeric_value - mem.numeric_value) > 1e-6:
                events.append(
                    ContradictionEvent(
                        contradiction_id=str(uuid.uuid4()),
                        datapack_id=datapack_id,
                        conflict_type=ConflictType.NUMERIC_CONFLICT,
                        severity=_severity_for(mem, ConflictType.NUMERIC_CONFLICT),
                        existing_memory_id=mem.memory_id,
                        existing_content=mem.content,
                        existing_authority=mem.authority_level,
                        incoming_memory_id=incoming_memory_id,
                        incoming_content=incoming_text,
                        incoming_authority=incoming_authority,
                        trace_id=trace_id,
                        entity_key=mem.entity_key or incoming_claim.entity_key,
                        attribute=mem.attribute or incoming_claim.attribute,
                        explanation=(
                            f"Numeric policy/fact conflict on {mem.entity_key}.{mem.attribute}: "
                            f"existing={mem.numeric_value:g} {mem.numeric_unit} vs "
                            f"incoming={incoming_claim.numeric_value:g} {incoming_claim.numeric_unit}."
                        ),
                    )
                )
                continue

        # 2. Polarity conflict (allow vs deny, OR attempting a blanket-prohibited action)
        blanket_prohibition_violated = (
            is_action_check
            and mem.polarity == Polarity.DENY
            and mem.numeric_value is None
            and incoming_claim.polarity != Polarity.DENY
        )
        explicit_polarity_clash = (
            mem.polarity != Polarity.NEUTRAL
            and incoming_claim.polarity != Polarity.NEUTRAL
            and mem.polarity != incoming_claim.polarity
        )
        if explicit_polarity_clash or blanket_prohibition_violated:
            events.append(
                ContradictionEvent(
                    contradiction_id=str(uuid.uuid4()),
                    datapack_id=datapack_id,
                    conflict_type=ConflictType.POLARITY_CONFLICT,
                    severity=_severity_for(mem, ConflictType.POLARITY_CONFLICT),
                    existing_memory_id=mem.memory_id,
                    existing_content=mem.content,
                    existing_authority=mem.authority_level,
                    incoming_memory_id=incoming_memory_id,
                    incoming_content=incoming_text,
                    incoming_authority=incoming_authority,
                    trace_id=trace_id,
                    entity_key=mem.entity_key or incoming_claim.entity_key,
                    attribute=mem.attribute or incoming_claim.attribute,
                    explanation=(
                        f"Polarity conflict on {mem.entity_key}.{mem.attribute}: "
                        f"active memory is '{mem.polarity.value}' ({mem.authority_level.value}) "
                        f"while incoming claim/action attempts '{incoming_claim.polarity.value}'."
                    ),
                )
            )
            continue

        # 3. Mutually exclusive state/value conflict (e.g. failover region eu-central-1 vs us-west-2, status frozen vs active)
        if (
            mem.value_repr
            and incoming_claim.value_repr
            and mem.value_repr != incoming_claim.value_repr
            and mem.numeric_value is None
            and incoming_claim.numeric_value is None
        ):
            events.append(
                ContradictionEvent(
                    contradiction_id=str(uuid.uuid4()),
                    datapack_id=datapack_id,
                    conflict_type=ConflictType.STATE_VALUE_CONFLICT,
                    severity=_severity_for(mem, ConflictType.STATE_VALUE_CONFLICT),
                    existing_memory_id=mem.memory_id,
                    existing_content=mem.content,
                    existing_authority=mem.authority_level,
                    incoming_memory_id=incoming_memory_id,
                    incoming_content=incoming_text,
                    incoming_authority=incoming_authority,
                    trace_id=trace_id,
                    entity_key=mem.entity_key or incoming_claim.entity_key,
                    attribute=mem.attribute or incoming_claim.attribute,
                    explanation=(
                        f"State/target conflict on {mem.entity_key}.{mem.attribute}: "
                        f"active value '{mem.value_repr}' conflicts with incoming '{incoming_claim.value_repr}'."
                    ),
                )
            )
            continue

    return events


def detect_stale_reference_contradictions(
    datapack_id: str,
    incoming_text: str,
    incoming_claim: ExtractedClaim,
    incoming_authority: AuthorityLevel,
    superseded_memories: List[MemoryRecord],
    active_by_id: dict[str, MemoryRecord],
    trace_id: Optional[str] = None,
) -> List[ContradictionEvent]:
    """Flag when an agent action explicitly relies on a superseded value while a newer active version exists."""
    events: List[ContradictionEvent] = []
    for old_mem in superseded_memories:
        if not old_mem.superseded_by:
            continue
        newer = active_by_id.get(old_mem.superseded_by)
        if not newer or not newer.is_active:
            continue
        same_entity = normalize_token(old_mem.entity_key) == normalize_token(incoming_claim.entity_key)
        same_attr = normalize_token(old_mem.attribute) == normalize_token(incoming_claim.attribute)
        if not (same_entity and same_attr):
            continue
        # Check if incoming action matches the superseded value instead of the active value
        matches_old_val = bool(old_mem.value_repr) and (
            incoming_claim.value_repr == old_mem.value_repr
            or (old_mem.numeric_value is not None and incoming_claim.numeric_value == old_mem.numeric_value)
        )
        differs_from_new = (
            (newer.value_repr and incoming_claim.value_repr and incoming_claim.value_repr != newer.value_repr)
            or (
                newer.numeric_value is not None
                and incoming_claim.numeric_value is not None
                and abs(incoming_claim.numeric_value - newer.numeric_value) > 1e-6
            )
        )
        if matches_old_val and differs_from_new:
            events.append(
                ContradictionEvent(
                    contradiction_id=str(uuid.uuid4()),
                    datapack_id=datapack_id,
                    conflict_type=ConflictType.TEMPORAL_STALE_ACTION,
                    severity=ConflictSeverity.HIGH,
                    existing_memory_id=newer.memory_id,
                    existing_content=newer.content,
                    existing_authority=newer.authority_level,
                    incoming_content=incoming_text,
                    incoming_authority=incoming_authority,
                    trace_id=trace_id,
                    entity_key=newer.entity_key,
                    attribute=newer.attribute,
                    explanation=(
                        f"Temporal drift detected: action uses superseded value '{old_mem.value_repr}' "
                        f"(superseded by memory {newer.memory_id[:8]} with active value '{newer.value_repr}')."
                    ),
                )
            )
    return events


def resolve_memory_conflict(
    event: ContradictionEvent,
    existing: MemoryRecord,
    incoming_authority: AuthorityLevel,
    policy: ResolutionPolicy = ResolutionPolicy.AUTHORITY_WINS,
) -> Tuple[ContradictionEvent, str]:
    """Resolve a conflict between an existing active memory and an incoming memory commit.

    Returns (updated_event, winner) where winner is 'existing' | 'incoming' | 'block_human'.
    """
    now = iso_now()
    if policy == ResolutionPolicy.BLOCK_FOR_HUMAN:
        event.status = ContradictionStatus.OPEN
        event.resolution_strategy = "block_for_human"
        return event, "block_human"

    if policy == ResolutionPolicy.RECENCY_WINS:
        event.status = ContradictionStatus.AUTO_RESOLVED_INCOMING
        event.resolution_strategy = "recency_wins"
        event.resolved_by = "firewall_policy"
        event.resolution_note = "Newer memory supersedes older memory under recency_wins policy."
        event.resolved_at = now
        return event, "incoming"

    # Default: AUTHORITY_WINS (strictly higher or equal authority supersedes; lower authority is rejected/flagged)
    existing_rank = AUTHORITY_RANK[existing.authority_level]
    incoming_rank = AUTHORITY_RANK[incoming_authority]

    if incoming_rank > existing_rank:
        event.status = ContradictionStatus.AUTO_RESOLVED_INCOMING
        event.resolution_strategy = "authority_wins"
        event.resolved_by = "firewall_policy"
        event.resolution_note = (
            f"Incoming {incoming_authority.value} outranks existing {existing.authority_level.value}; "
            f"existing memory superseded with temporal valid_to."
        )
        event.resolved_at = now
        return event, "incoming"

    if incoming_rank == existing_rank:
        # Equal authority: human_override / compliance_policy updates supersede previous version with audit log
        if incoming_authority in (AuthorityLevel.HUMAN_OVERRIDE, AuthorityLevel.COMPLIANCE_POLICY, AuthorityLevel.VERIFIED_PROMOTED):
            event.status = ContradictionStatus.AUTO_RESOLVED_INCOMING
            event.resolution_strategy = "authority_recency_supersede"
            event.resolved_by = "firewall_policy"
            event.resolution_note = (
                f"Equal-authority {incoming_authority.value} update supersedes prior version with full lineage."
            )
            event.resolved_at = now
            return event, "incoming"
        # Two agent learnings conflicting -> keep open / existing wins unless promoted
        event.status = ContradictionStatus.OPEN
        event.resolution_strategy = "flagged_peer_conflict"
        event.resolution_note = "Peer agent_learning conflict flagged for human review or promotion."
        return event, "block_human"

    # Incoming has strictly lower authority than active memory -> existing wins & incoming is blocked!
    event.status = ContradictionStatus.AUTO_RESOLVED_EXISTING
    event.resolution_strategy = "authority_wins_blocked_incoming"
    event.resolved_by = "firewall_policy"
    event.resolution_note = (
        f"Protected active {existing.authority_level.value} memory against lower-authority "
        f"{incoming_authority.value} overwrite."
    )
    event.resolved_at = now
    return event, "existing"
