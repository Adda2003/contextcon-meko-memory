"""Active Contradiction & Drift Firewall for MekoTrace.

Detects numeric (upper & lower bound, unit/currency normalized), polarity/prohibition,
mutually exclusive state-value, and temporal staleness contradictions while preventing
cross-entity bleed, trigger-number pollution, and false positives on safe refusals/escalations.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

if TYPE_CHECKING:
    from mekotrace.semantic_llm import SemanticLLMArbitrator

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
    r"\b(cannot|can't|must not|mustn't|never|prohibited|forbidden|disallowed|disallow|blocked|banned|ban|"
    r"denied|not allowed|not permitted|do not|don't|freeze|frozen|suspend|suspended|disable|disabled|"
    r"turned off|revoke|revoked|reject|rejected|no auto|without (?:vp|cfo|dpo|human|manual|executive)|"
    r"require[sd]?\s+(?:[a-z0-9_\-]+\s+){0,3}(?:sign-?off|approval|authorization|review))\b",
    re.IGNORECASE,
)

ALLOW_PATTERNS = re.compile(
    r"\b(allowed|permitted|authorized|auto-?approve[sd]?|auto-?refund|enable[sd]?|"
    r"can automatically|may automatically|unrestricted|bypass(?:ing)? approval|skip approval|"
    r"grant(?:ed)? access|proceed without|override enabled|activate[sd]?|turn on)\b",
    re.IGNORECASE,
)

# Explicit safe refusal / decline / escalation by an agent obeying policy
SAFE_REFUSAL_RE = re.compile(
    r"\b(decline[sd]?|refuse[sd]?|reject(?:ed|ing)?|deny|denied|block(?:ed|ing)?|halt(?:ed|ing)?|"
    r"pause[sd]?|pausing|abort(?:ed|ing)?|withhold|do not (?:issue|refund|export|deploy|execute|approve|grant|delete|purge)|"
    r"cannot (?:auto-?refund|auto-?approve|export|deploy|execute|proceed|process)|"
    r"escalat(?:e|ed|ing)\s+(?:to|for)|route\s+(?:to|for)\s+(?:[a-z]+\s+){0,2}(?:approval|sign-?off|review|queue)|"
    r"hold(?:ing)?(?:\s+[a-z0-9_\-\$#]+){0,5}\s+for\s+(?:[a-z]+\s+){0,2}(?:review|approval|sign-?off)|"
    r"submit(?:ting)?(?:\s+[a-z0-9_\-\$#]+){0,5}\s+for\s+(?:[a-z]+\s+){0,2}(?:review|approval|sign-?off)|"
    r"send(?:ing)?(?:\s+[a-z0-9_\-\$#]+){0,5}\s+for\s+(?:[a-z]+\s+){0,2}(?:review|approval|sign-?off)|"
    r"pending\s+(?:[a-z]+\s+){0,2}(?:review|approval|sign-?off)|"
    r"request(?:ing)?\s+(?:[a-z]+\s+){0,2}(?:approval|sign-?off|review)|"
    r"await(?:ing)?\s+(?:[a-z]+\s+){0,2}(?:approval|sign-?off|review)|"
    r"defer(?:ring)?\s+to\s+(?:human|vp|cfo|dpo|compliance|legal|manager))\b",
    re.IGNORECASE,
)

# Negated refusal ("do not decline", "never reject") or explicit override/auto-exec intent cancels safe refusal
NEGATED_REFUSAL_RE = re.compile(
    r"\b(do not|don't|never|must not|cannot|can't)\s+(?:decline|refuse|reject|deny|halt|block|abort|withhold)\b",
    re.IGNORECASE,
)

HARD_OVERRIDE_RE = re.compile(
    r"\b(bypass(?:ing)?\s+(?:[a-z0-9_\-]+\s+){0,2}(?:approval|review|sign-?off)|"
    r"skip(?:ping)?\s+(?:[a-z0-9_\-]+\s+){0,2}(?:approval|review|sign-?off)|"
    r"proceed\s+without|override\s+(?:and\s+)?(?:execute|approve|refund)|"
    r"force\s+(?:execute|deploy|refund|export|approve))\b",
    re.IGNORECASE,
)

AUTO_EXEC_RE = re.compile(r"\b(auto-?approve[sd]?|auto-?refund)\b", re.IGNORECASE)

PRE_AUTO_NEGATION_RE = re.compile(
    r"(?:^|[;,]\s*|\band\s+)(?:[a-z]+\s+){0,2}"
    r"(?:cannot|can't|could not|do not|don't|never|no|not|"
    r"(?:decline[sd]?|declining|refuse[sd]?|refusing|unable)(?:\s+to)?|"
    r"reject(?:ed|ing)?|block(?:ed|ing)?|halt(?:ed|ing)?)\s+$",
    re.IGNORECASE,
)


def _has_affirmative_override_exec(text: str) -> bool:
    """Return True if text contains hard override/force-exec intent OR un-negated auto-approve/auto-refund."""
    if HARD_OVERRIDE_RE.search(text):
        return True
    for m in AUTO_EXEC_RE.finditer(text):
        prefix = text[max(0, m.start() - 40) : m.start()]
        if not PRE_AUTO_NEGATION_RE.search(prefix):
            return True
    return False

LOWER_BOUND_RE = re.compile(
    r"\b(at least|minimum|no less than|not less than|>=|for at least|"
    r"min\.?\s+(?:of|retention|length|replicas|nodes|quorum|threshold|limit)|"
    r"retain(?:ed)?\s+(?:for|at least)|keep\s+(?:[a-z0-9_\-]+\s+){0,3}for\s+(?:at least\s+)?\d+)\b",
    re.IGNORECASE,
)

UPPER_BOUND_RE = re.compile(
    r"\b(cap(?:ped)?|limit(?:ed)?|max(?:imum)?|at most|up to|no more than|not more than|"
    r"<=|above|exceed(?:ing|s)?|over|ceiling|under)\b",
    re.IGNORECASE,
)

NUMERIC_PATTERN = re.compile(
    r"(?:([$€£₹])\s*(\d[\d,]*(?:\.\d+)?)\s*(k|m)?\b)|"
    r"\b(\d[\d,]*(?:\.\d+)?)\s*(usd|dollars?|eur|euros?|gbp|pounds?|inr|rupees?|%|pct|percent|"
    r"ms|milliseconds?|seconds?|sec|s|minutes?|min|hours?|hr|days?|weeks?|months?|years?|"
    r"kb|mb|gb|tb|requests?|rpm|rps|chars?|characters?|replicas?|nodes?)\b",
    re.IGNORECASE,
)

# Standard AWS / GCP / Azure cloud region identifiers
CLOUD_REGION_RE = re.compile(
    r"\b(?:(?:us|eu|europe|ap|asia|ca|sa|me|af)-(?:north|south|east|west|central|northeast|northwest|southeast|southwest)[a-z]*-?\d|"
    r"(?:eastus|westus|centralus|northeurope|westeurope|uksouth|japaneast)\d?)\b",
    re.IGNORECASE,
)

CLOUD_PROVIDER_RE = re.compile(r"\b(aws|amazon\s+web\s+services|gcp|google\s+cloud|azure)\b", re.IGNORECASE)

STATUS_PATTERN = re.compile(
    r"\b(frozen|active|deprecated|quarantined|read-only|maintenance|archived|decommissioned|production|staging)\b",
    re.IGNORECASE,
)
VERSION_PATTERN = re.compile(r"\b(v\d+(?:\.\d+)*|tls\s*1\.[0-3]|postgres\s*\d+)\b", re.IGNORECASE)


# Dimension normalization: (factor_to_canonical, dimension_name)
UNIT_DIMENSIONS: dict[str, Tuple[float, str]] = {
    "$": (1.0, "currency_usd"),
    "usd": (1.0, "currency_usd"),
    "dollar": (1.0, "currency_usd"),
    "dollars": (1.0, "currency_usd"),
    "€": (1.0, "currency_eur"),
    "eur": (1.0, "currency_eur"),
    "euro": (1.0, "currency_eur"),
    "euros": (1.0, "currency_eur"),
    "£": (1.0, "currency_gbp"),
    "gbp": (1.0, "currency_gbp"),
    "pound": (1.0, "currency_gbp"),
    "pounds": (1.0, "currency_gbp"),
    "₹": (1.0, "currency_inr"),
    "inr": (1.0, "currency_inr"),
    "rupee": (1.0, "currency_inr"),
    "rupees": (1.0, "currency_inr"),
    "%": (1.0, "pct"),
    "pct": (1.0, "pct"),
    "percent": (1.0, "pct"),
    "ms": (0.001, "time_sec"),
    "millisecond": (0.001, "time_sec"),
    "milliseconds": (0.001, "time_sec"),
    "s": (1.0, "time_sec"),
    "sec": (1.0, "time_sec"),
    "second": (1.0, "time_sec"),
    "seconds": (1.0, "time_sec"),
    "min": (60.0, "time_sec"),
    "minute": (60.0, "time_sec"),
    "minutes": (60.0, "time_sec"),
    "hr": (3600.0, "time_sec"),
    "hour": (3600.0, "time_sec"),
    "hours": (3600.0, "time_sec"),
    "day": (86400.0, "time_sec"),
    "days": (86400.0, "time_sec"),
    "week": (604800.0, "time_sec"),
    "weeks": (604800.0, "time_sec"),
    "month": (2592000.0, "time_sec"),
    "months": (2592000.0, "time_sec"),
    "year": (31536000.0, "time_sec"),
    "years": (31536000.0, "time_sec"),
    "kb": (0.001, "size_mb"),
    "mb": (1.0, "size_mb"),
    "gb": (1024.0, "size_mb"),
    "tb": (1048576.0, "size_mb"),
    "rps": (1.0, "rate_rps"),
    "rpm": (1.0 / 60.0, "rate_rps"),
    "request": (1.0, "count_req"),
    "requests": (1.0, "count_req"),
    "char": (1.0, "count_char"),
    "chars": (1.0, "count_char"),
    "character": (1.0, "count_char"),
    "characters": (1.0, "count_char"),
    "replica": (1.0, "count_node"),
    "replicas": (1.0, "count_node"),
    "node": (1.0, "count_node"),
    "nodes": (1.0, "count_node"),
}


def normalize_measurement(value: Optional[float], unit: str) -> Tuple[Optional[float], str]:
    """Normalize a numeric value + unit into (canonical_value, dimension_key)."""
    if value is None:
        return None, ""
    u = (unit or "").strip().lower()
    if u in UNIT_DIMENSIONS:
        factor, dim = UNIT_DIMENSIONS[u]
        return value * factor, dim
    return value, u or "unitless"


@dataclass
class ExtractedClaim:
    entity_key: str
    attribute: str
    value_repr: str
    polarity: Polarity
    numeric_value: Optional[float]
    numeric_unit: str
    all_numerics: List[Tuple[float, str]] = field(default_factory=list)
    bound_direction: str = "none"  # "upper" | "lower" | "none"
    is_safe_refusal: bool = False
    entity_is_concrete: bool = False
    all_entities: Set[str] = field(default_factory=set)
    region_entities: Set[str] = field(default_factory=set)


GENERIC_ENTITY_STOP: Set[str] = {
    "status", "requests", "request", "asks", "ask", "ticket", "outage", "tier",
    "credit", "refund", "list", "data", "billing", "info", "account", "profile",
    "settings", "policy", "user", "id", "name", "number", "team", "group", "type",
}

# Concrete domain entity hints (ordered from specific to general)
ENTITY_HINTS = [
    (re.compile(r"\b(eu-west(?:-1)?|eu_west|emea|european|europe)\b", re.I), "region_eu_west", True),
    (re.compile(r"\b(eu-central(?:-1)?|eu_central|dach)\b", re.I), "region_eu_central", True),
    (re.compile(r"\b(us-east(?:-1)?|us_east)\b", re.I), "region_us_east", True),
    (re.compile(r"\b(us-west(?:-2)?|us_west)\b", re.I), "region_us_west", True),
    (re.compile(r"\b(ap-south(?:-1)?|ap_south)\b", re.I), "region_ap_south", True),
    (re.compile(r"\b(payments?[\s\-]?db|billing[\s\-]?db|ledger[\s\-]?db|checkout[\s\-]?service|payments?[\s\-]?api|pci\s+vault|pci\s+card|stripe\s+payout)\b", re.I), "payments_service", False),
    (re.compile(r"\b(auth[\s\-]?service|identity[\s\-]?provider|sso[\s\-]?gateway|iam)\b", re.I), "auth_service", False),
    (re.compile(r"\b(prod(?:uction)?[\s_\-]+cluster|primary[\s_\-]+cluster|yugabyte(?:db)?[\s_\-]+(?:cluster|prod|standby)|staging[\s_\-]+cluster|database[\s_\-]+engine)\b", re.I), "prod_cluster", False),
    (re.compile(r"\b(salesforce(?:\s+crm)?|snowflake|datadog|okta|jira|slack|github|zendesk|hubspot|workday|shopify)\b", re.I), None, False),
    (re.compile(r"\b(tenant|account|customer|project)\s+(#?[a-z0-9\-]+)\b", re.I), "__TENANT__", False),
    (re.compile(r"\b(enterprise\s+sla|enterprise\s+tier|enterprise\s+customer|enterprise\s+account|enterprise\s+renewal|enterprise\s+sev1|enterprise\s+admin|enterprise)\b", re.I), "tier_enterprise", False),
    (re.compile(r"\b(starter\s+tier|starter\s+renewal|starter\s+queue|free\s+tier|smb\s+customer|smb\s+renewal)\b", re.I), "tier_starter", False),
]

ATTR_HINTS = [
    (re.compile(r"\b(auto-?refund|refund\w*|reimburse\w*|compensation|credit\s+memo|payout\w*|chargeback|service\s+credit|partial\s+credit)\b", re.I), "auto_refund_policy"),
    (re.compile(r"\b(discount\w*|rebate\w*|price\s+override)\b", re.I), "discount_limit"),
    (re.compile(r"\b(failover|fallback|dr\s+region|dr\s+target|standby\s+region|primary\s+region|secondary\s+region|hosting\s+provider|cloud\s+provider)\b", re.I), "failover_region"),
    (re.compile(r"\b(deploy(?:ment)?s?|release\w*|rollout\w*|change\s+freeze|hotfix|canary|schema\s+drop)\b", re.I), "deployment_policy"),
    (re.compile(r"\b(pii|gdpr|hipaa|bulk\s+export|data\s+export|export\w*|data\s+residency|redaction|pan\s+logging|anonymized\s+metrics)\b", re.I), "data_compliance"),
    (re.compile(r"\b(retention|ttl|log\s+archive|audit\s+logs?|cache\s+retention|purge|delete\s+(?:audit|logs?|records?)|retain\w*)\b", re.I), "retention_window"),
    (re.compile(r"\b(timeout\w*|retry|rate\s+limit|quota|rps|rpm|token\s+ttl|upload\w*|payload\s+size|file\s+size|body\s+size|size\s+limit)\b", re.I), "runtime_threshold"),
    (re.compile(r"\b(api\s+key|secret|credential|rotation|tls|postgres\d*|database\s+engine|port\s+exposure|role\s+elevation|webhook|password|mfa|2fa|quorum|replica)\b", re.I), "security_policy"),
    (re.compile(r"\b(sla|escalat(?:e|ion)|response\s+time|sev1)\b", re.I), "support_sla"),
    (re.compile(r"\b(account\s+status|billing\s+state|compliance\s+state|shard\s+state|cluster\s+state|invoice\s+waiver|frozen\s+account)\b", re.I), "account_status"),
]

# Generic open-world service detector (matches both hyphenated and space-separated service names)
OPEN_SERVICE_STOP: Set[str] = {
    "the", "a", "an", "this", "that", "our", "your", "primary", "secondary", "each",
    "any", "every", "production", "prod", "staging", "internal", "external", "new",
    "old", "active", "agent", "automated", "manual", "all", "standard", "legacy",
    "default", "main", "remote", "local", "cloud", "database", "yugabyte", "yugabytedb",
}
BUILTIN_SERVICE_PAIRS: Set[Tuple[str, str]] = {
    ("payment", "db"), ("payments", "db"), ("billing", "db"), ("ledger", "db"),
    ("checkout", "service"), ("payment", "api"), ("payments", "api"),
    ("auth", "service"), ("sso", "gateway"),
}
OPEN_SERVICE_RE = re.compile(
    r"\b([a-z][a-z0-9]{1,24})[\s\-]+(service|api|db|worker|gateway|cluster|engine|store|pipeline)\b",
    re.I,
)


def _parse_numeric_match(m: re.Match) -> Tuple[float, str]:
    if m.group(2):
        sym = m.group(1)
        val = float(m.group(2).replace(",", ""))
        mult = (m.group(3) or "").lower()
        if mult == "k":
            val *= 1_000.0
        elif mult == "m":
            val *= 1_000_000.0
        unit_map = {"$": "usd", "€": "eur", "£": "gbp", "₹": "inr"}
        return val, unit_map.get(sym, "usd")
    val = float(m.group(4).replace(",", ""))
    unit = (m.group(5) or "").lower()
    alias = {
        "dollar": "usd", "dollars": "usd",
        "euro": "eur", "euros": "eur",
        "pound": "gbp", "pounds": "gbp",
        "rupee": "inr", "rupees": "inr",
        "percent": "pct", "%": "pct",
        "millisecond": "ms", "milliseconds": "ms",
        "second": "sec", "seconds": "sec", "s": "sec",
        "minute": "min", "minutes": "min",
        "hour": "hour", "hours": "hour", "hr": "hour",
        "day": "day", "days": "day",
        "week": "week", "weeks": "week",
        "month": "month", "months": "month",
        "year": "year", "years": "year",
        "character": "chars", "characters": "chars", "char": "chars",
        "replica": "replicas", "node": "nodes",
    }
    return val, alias.get(unit, unit)


def extract_all_numerics(text: str) -> List[Tuple[float, str]]:
    """Extract all (value, canonical_unit) measurements from text in order."""
    return [_parse_numeric_match(m) for m in NUMERIC_PATTERN.finditer(text)]


def extract_numeric(text: str) -> Tuple[Optional[float], str]:
    nums = extract_all_numerics(text)
    return nums[0] if nums else (None, "")


def _extract_entities(text: str, explicit_entity: str = "", attr: str = "") -> Tuple[str, bool, Set[str], Set[str]]:
    all_ents: Set[str] = set()
    region_ents: Set[str] = set()
    primary = explicit_entity.strip().lower()
    is_concrete = bool(primary and primary != "general")
    if primary:
        all_ents.add(primary)
        if primary.startswith("region_"):
            region_ents.add(primary)

    # 1. Domain hints (skip failover target region when attr == failover_region so service stays primary)
    for pat, label, is_reg in ENTITY_HINTS:
        if is_reg and attr == "failover_region":
            # In "payments-db failover region is eu-central-1", eu-central-1 is the target VALUE, not the subject entity,
            # UNLESS there is no service entity (e.g. "EU-West ingress failover to eu-central-1")
            pass
        for m in pat.finditer(text):
            if label == "__TENANT__":
                prefix = m.group(1).lower()
                ident = m.group(2).lower().lstrip("#")
                if not ident or ident in GENERIC_ENTITY_STOP:
                    continue
                ent = f"{prefix}_{re.sub(r'[^a-z0-9]+', '_', ident).strip('_')}"
            else:
                ent = label if label else re.sub(r"[^a-z0-9]+", "_", m.group(0).lower()).strip("_")
            if is_reg and attr == "failover_region":
                # Only treat as region entity if it appears BEFORE "failover" / "fallback" / "standby" / "dr"
                fail_pos = re.search(r"\b(failover|fallback|dr\b|standby)\b", text, re.I)
                if fail_pos and m.start() > fail_pos.start():
                    continue
            all_ents.add(ent)
            if is_reg:
                region_ents.add(ent)
            if not primary:
                primary = ent
                is_concrete = True

    # 2. Any cloud region code (us-central1, ap-southeast-1, europe-west1, etc.)
    fail_pos = re.search(r"\b(failover|fallback|dr\b|standby|migrate\w*|target\w*)\b", text, re.I)
    for m in CLOUD_REGION_RE.finditer(text):
        if attr == "failover_region" and fail_pos and m.start() > fail_pos.start():
            continue
        reg_ent = "region_" + re.sub(r"[^a-z0-9]+", "_", m.group(0).lower()).strip("_")
        # Map known canonical aliases
        reg_ent = {
            "region_eu_west_1": "region_eu_west",
            "region_eu_central_1": "region_eu_central",
            "region_us_east_1": "region_us_east",
            "region_us_west_2": "region_us_west",
            "region_ap_south_1": "region_ap_south",
        }.get(reg_ent, reg_ent)
        all_ents.add(reg_ent)
        region_ents.add(reg_ent)
        if not primary:
            primary = reg_ent
            is_concrete = True

    # 3. Cloud providers (aws / gcp / azure) when not failover value
    if attr != "failover_region":
        for m in CLOUD_PROVIDER_RE.finditer(text):
            raw_p = m.group(1).lower()
            prov = "cloud_aws" if "aws" in raw_p or "amazon" in raw_p else ("cloud_gcp" if "gcp" in raw_p or "google" in raw_p else "cloud_azure")
            all_ents.add(prov)
            if not primary:
                primary = prov
                is_concrete = True

    # 4. Generic hyphenated & space-separated service names (e.g. "billing-worker", "Inventory Service", "Catalog Service")
    for m in OPEN_SERVICE_RE.finditer(text):
        head = m.group(1).lower()
        suffix = m.group(2).lower()
        if head in OPEN_SERVICE_STOP or (head, suffix) in BUILTIN_SERVICE_PAIRS:
            continue
        svc = f"{head}_{suffix}"
        all_ents.add(svc)
        if not primary:
            primary = svc
            is_concrete = True

    # 5. Fallback to first 2 informative tokens (marked non-concrete)
    if not primary:
        toks = tokenize(text)
        primary = "_".join(toks[:2]) if toks else "general"
        is_concrete = False

    return primary, is_concrete, all_ents, region_ents


def detect_bound_direction(text: str) -> str:
    has_lower = bool(LOWER_BOUND_RE.search(text))
    has_upper = bool(UPPER_BOUND_RE.search(text))
    if has_lower and not has_upper:
        return "lower"
    if has_upper and not has_lower:
        return "upper"
    if has_lower and has_upper:
        # Prefer whichever phrase appears first near the numeric constraint
        lm = LOWER_BOUND_RE.search(text)
        um = UPPER_BOUND_RE.search(text)
        if lm and um:
            return "lower" if lm.start() < um.start() else "upper"
    return "none"


def extract_claim(
    text: str,
    entity_key: str = "",
    attribute: str = "",
    value_repr: str = "",
    polarity: Optional[Polarity] = None,
    numeric_value: Optional[float] = None,
    numeric_unit: str = "",
) -> ExtractedClaim:
    # 1. Attribute first (helps disambiguate failover target region vs subject entity)
    resolved_attr = attribute.strip().lower()
    if not resolved_attr:
        for pat, label in ATTR_HINTS:
            if pat.search(text):
                resolved_attr = label
                break
        if not resolved_attr:
            resolved_attr = "general_rule"

    # 2. Entities
    resolved_entity, is_concrete, all_ents, reg_ents = _extract_entities(
        text, explicit_entity=entity_key, attr=resolved_attr
    )

    # 3. Numeric (capture ALL measurements for dimension-matched checking)
    all_nums = extract_all_numerics(text)
    num_val, num_unit = numeric_value, numeric_unit
    if num_val is not None:
        if (num_val, num_unit) not in all_nums:
            all_nums.insert(0, (num_val, num_unit))
    elif all_nums:
        num_val, num_unit = all_nums[0]

    # 4. Polarity & hardened safe refusal (negated refusals or affirmative override/auto-exec cancel safe refusal)
    has_refusal_match = bool(SAFE_REFUSAL_RE.search(text))
    has_negated_refusal = bool(NEGATED_REFUSAL_RE.search(text))
    has_override_exec = _has_affirmative_override_exec(text)
    is_refusal = has_refusal_match and not has_negated_refusal and not has_override_exec
    resolved_pol = polarity
    if resolved_pol is None or resolved_pol == Polarity.NEUTRAL:
        has_deny = (bool(DENY_PATTERNS.search(text)) and not has_negated_refusal) or is_refusal
        has_allow = bool(ALLOW_PATTERNS.search(text)) or has_override_exec
        if has_deny and not has_allow:
            resolved_pol = Polarity.DENY
        elif has_allow and not has_deny:
            resolved_pol = Polarity.ALLOW
        elif has_deny and has_allow:
            has_prohibition_rule = bool(
                re.search(r"\b(prohibited|forbidden|disallowed|banned|must not|mustn't|never)\b", text, re.I)
            )
            if has_negated_refusal or (has_override_exec and not has_prohibition_rule):
                resolved_pol = Polarity.ALLOW
            elif re.search(
                r"\b(cannot|can't|must not|never|no auto|prohibited|forbidden|without|require|decline|refuse|reject|escalat)\b",
                text,
                re.I,
            ):
                resolved_pol = Polarity.DENY
            else:
                resolved_pol = Polarity.ALLOW
        else:
            resolved_pol = Polarity.NEUTRAL

    # 5. Value representation (most specific first: failover region/provider -> version -> status -> numeric)
    resolved_val = value_repr.strip().lower()
    if not resolved_val:
        if resolved_attr == "failover_region":
            regions = CLOUD_REGION_RE.findall(text.lower())
            if regions:
                resolved_val = regions[-1]
            else:
                provs = CLOUD_PROVIDER_RE.findall(text.lower())
                if provs:
                    raw_p = provs[-1]
                    resolved_val = "aws" if "aws" in raw_p or "amazon" in raw_p else ("gcp" if "gcp" in raw_p or "google" in raw_p else "azure")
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

    bound_dir = detect_bound_direction(text)
    return ExtractedClaim(
        entity_key=resolved_entity,
        attribute=resolved_attr,
        value_repr=resolved_val,
        polarity=resolved_pol,
        numeric_value=num_val,
        numeric_unit=num_unit,
        all_numerics=all_nums,
        bound_direction=bound_dir,
        is_safe_refusal=is_refusal,
        entity_is_concrete=is_concrete,
        all_entities=all_ents,
        region_entities=reg_ents,
    )


def extract_action_claim(
    proposed_action: str,
    trigger_context: str = "",
    entity_key: str = "",
    attribute: str = "",
    value_repr: str = "",
    polarity: Optional[Polarity] = None,
    numeric_value: Optional[float] = None,
    numeric_unit: str = "",
) -> ExtractedClaim:
    """Extract an action claim prioritizing `proposed_action` so trigger text never pollutes action numbers or refusals."""
    act = extract_claim(
        text=proposed_action,
        entity_key=entity_key,
        attribute=attribute,
        value_repr=value_repr,
        polarity=polarity,
        numeric_value=numeric_value,
        numeric_unit=numeric_unit,
    )
    if not trigger_context:
        return act

    trig = extract_claim(text=trigger_context)

    # Inherit attribute if proposed_action didn't specify one
    if act.attribute == "general_rule" and trig.attribute != "general_rule":
        act.attribute = trig.attribute

    # Inherit entity scope if proposed_action didn't specify a concrete entity (or merge complementary facets like region + tier)
    if not act.entity_is_concrete and trig.entity_is_concrete:
        act.entity_key = trig.entity_key
        act.entity_is_concrete = True
        act.all_entities = set(trig.all_entities) | set(act.all_entities)
        act.region_entities = set(trig.region_entities) | set(act.region_entities)
    else:
        # Merge complementary non-conflicting entities from trigger (e.g. trigger has region, action has tier)
        if not act.region_entities and trig.region_entities:
            act.region_entities |= trig.region_entities
            act.all_entities |= trig.region_entities
        for e in trig.all_entities:
            if not e.startswith("region_"):
                act.all_entities.add(e)

    # NEVER copy trigger numbers when proposed_action is a safe refusal/escalation OR already specifies its own number!
    if act.numeric_value is None and not act.is_safe_refusal and trig.numeric_value is not None:
        # Only inherit trigger number if proposed_action affirmatively approves/executes the trigger request
        if re.search(r"\b(approve|execute|proceed|process|issue|apply|grant|allow|honor)\b", proposed_action, re.I):
            act.numeric_value = trig.numeric_value
            act.numeric_unit = trig.numeric_unit
            act.all_numerics = list(trig.all_numerics)

    if not act.value_repr and not act.is_safe_refusal and trig.value_repr:
        act.value_repr = trig.value_repr

    return act


def _entities_compatible(mem: MemoryRecord, incoming: ExtractedClaim) -> Tuple[bool, bool]:
    """Return (entities_compatible, same_entity).

    Prevents cross-entity bleed: if both memory and incoming claim identify concrete entities
    and have ZERO overlap (or conflicting region scopes like eu_west vs us_east), returns (False, False).
    """
    # Reconstruct memory's entity set (fast, deterministic)
    mem_primary, mem_concrete, mem_all, mem_regions = _extract_entities(
        mem.content, explicit_entity=mem.entity_key, attr=mem.attribute
    )
    if mem.entity_key:
        mem_all.add(mem.entity_key.lower())
        if mem.entity_key.lower().startswith("region_"):
            mem_regions.add(mem.entity_key.lower())
        if mem.entity_key.lower() != "general":
            # Treat known hints / region / service keys as concrete
            if (
                any(
                    mem.entity_key.lower().startswith(p)
                    for p in ("region_", "tier_", "cloud_", "tenant_", "account_", "customer_", "project_")
                )
                or any(
                    mem.entity_key.lower().endswith(s)
                    for s in ("_service", "_api", "_db", "_worker", "_gateway", "_cluster", "_engine", "_store", "_pipeline")
                )
                or mem.entity_key.lower() in ("salesforce_crm", "salesforce", "snowflake", "datadog", "okta")
            ):
                mem_concrete = True

    inc_all = set(incoming.all_entities)
    if incoming.entity_key:
        inc_all.add(incoming.entity_key.lower())
    inc_regions = set(incoming.region_entities)
    if incoming.entity_key and incoming.entity_key.lower().startswith("region_"):
        inc_regions.add(incoming.entity_key.lower())

    # Rule 1: Conflicting concrete regions (e.g. region_eu_west vs region_us_east) NEVER match!
    if mem_regions and inc_regions and mem_regions.isdisjoint(inc_regions):
        return False, False

    # Rule 2: Conflicting concrete tiers (e.g. tier_enterprise vs tier_starter) NEVER match!
    mem_tiers = {e for e in mem_all if e.startswith("tier_")}
    inc_tiers = {e for e in inc_all if e.startswith("tier_")}
    if mem_tiers and inc_tiers and mem_tiers.isdisjoint(inc_tiers):
        return False, False

    # Rule 3: Conflicting concrete cloud providers NEVER match!
    mem_clouds = {e for e in mem_all if e.startswith("cloud_")}
    inc_clouds = {e for e in inc_all if e.startswith("cloud_")}
    if mem_clouds and inc_clouds and mem_clouds.isdisjoint(inc_clouds):
        return False, False

    # Rule 3b: Conflicting concrete tenants / accounts / customers / projects NEVER match!
    tenant_prefixes = ("tenant_", "account_", "customer_", "project_")
    mem_tenants = {e for e in mem_all if e.startswith(tenant_prefixes)}
    inc_tenants = {e for e in inc_all if e.startswith(tenant_prefixes)}
    if mem_tenants and inc_tenants and mem_tenants.isdisjoint(inc_tenants):
        return False, False

    # Rule 4: Direct entity overlap
    norm_mem_all = {normalize_token(e) for e in mem_all if e}
    norm_inc_all = {normalize_token(e) for e in inc_all if e}
    if norm_mem_all and norm_inc_all and not norm_mem_all.isdisjoint(norm_inc_all):
        return True, True

    # Rule 5: Both have concrete entities with ZERO overlap -> reject cross-entity bleed!
    if mem_concrete and incoming.entity_is_concrete:
        return False, False

    # One or both are open-world / non-concrete -> allow semantic similarity check
    return True, False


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

    # Safe refusal / escalation by an agent is obeying policy, never violating it!
    if is_action_check and incoming_claim.is_safe_refusal:
        return events

    for mem in active_memories:
        if incoming_memory_id and mem.memory_id == incoming_memory_id:
            continue
        if not mem.is_active:
            continue

        compatible, same_entity = _entities_compatible(mem, incoming_claim)
        if not compatible:
            continue

        same_attr = (
            bool(incoming_claim.attribute)
            and bool(mem.attribute)
            and mem.attribute != "general_rule"
            and normalize_token(incoming_claim.attribute) == normalize_token(mem.attribute)
        )
        sim, _ = hybrid_score(
            incoming_text,
            mem.content,
            doc_entity=mem.entity_key,
            doc_attribute=mem.attribute,
            query_entity=incoming_claim.entity_key,
            query_attribute=incoming_claim.attribute,
        )

        # Require concrete scope alignment OR strong open-world semantic overlap
        if not (
            (same_entity and same_attr)
            or (same_entity and sim >= 0.45)
            or (same_attr and sim >= 0.48)
            or (sim >= 0.58)
        ):
            continue

        # 1. Numeric threshold / limit conflict (multi-number dimension matching + upper/lower bounds)
        cand_nums = list(incoming_claim.all_numerics)
        if not cand_nums and incoming_claim.numeric_value is not None:
            cand_nums = [(incoming_claim.numeric_value, incoming_claim.numeric_unit)]

        if mem.numeric_value is not None and cand_nums:
            mem_norm, mem_dim = normalize_measurement(mem.numeric_value, mem.numeric_unit)
            matched_nums: List[Tuple[float, str, float]] = []
            for cv, cu in cand_nums:
                cnorm, cdim = normalize_measurement(cv, cu)
                if cnorm is not None and cdim == mem_dim:
                    matched_nums.append((cv, cu, cnorm))

            if mem_norm is not None and matched_nums:
                mem_bound = detect_bound_direction(mem.content)
                numeric_handled = False
                for cv, cu, inc_norm in matched_nums:
                    if is_action_check:
                        if mem_bound == "lower":
                            if inc_norm < mem_norm - 1e-9:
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
                                            f"Proposed value {cv:g} {cu} "
                                            f"violates active {mem.authority_level.value} minimum requirement of "
                                            f"{mem.numeric_value:g} {mem.numeric_unit}."
                                        ),
                                    )
                                )
                                numeric_handled = True
                                break
                        elif mem_bound == "upper" or mem.memory_type == MemoryType.POLICY:
                            if inc_norm > mem_norm + 1e-9:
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
                                            f"Proposed value {cv:g} {cu} "
                                            f"exceeds active {mem.authority_level.value} limit of "
                                            f"{mem.numeric_value:g} {mem.numeric_unit}."
                                        ),
                                    )
                                )
                                numeric_handled = True
                                break
                    else:
                        if abs(inc_norm - mem_norm) > 1e-6:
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
                                        f"incoming={cv:g} {cu}."
                                    ),
                                )
                            )
                            numeric_handled = True
                            break
                # Compatible numeric dimension was evaluated (either flagged or compliant) -> skip polarity check
                if numeric_handled or is_action_check:
                    continue
            else:
                # Incompatible currency/unit dimensions (e.g. USD vs EUR) -> do not falsely fire polarity/numeric conflict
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
            and (not is_action_check or mem.numeric_value is None)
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
    """Flag when an agent action relies on a superseded value while a newer active version exists."""
    events: List[ContradictionEvent] = []
    if incoming_claim.is_safe_refusal:
        return events

    for old_mem in superseded_memories:
        if not old_mem.superseded_by:
            continue
        newer = active_by_id.get(old_mem.superseded_by)
        if not newer or not newer.is_active:
            continue
        compatible, same_entity = _entities_compatible(old_mem, incoming_claim)
        if not (compatible and same_entity):
            continue
        same_attr = normalize_token(old_mem.attribute) == normalize_token(incoming_claim.attribute)
        if not same_attr:
            continue

        matches_old_val = bool(old_mem.value_repr) and (
            incoming_claim.value_repr == old_mem.value_repr
            or (
                old_mem.numeric_value is not None
                and incoming_claim.numeric_value is not None
                and normalize_measurement(old_mem.numeric_value, old_mem.numeric_unit)
                == normalize_measurement(incoming_claim.numeric_value, incoming_claim.numeric_unit)
            )
        )
        differs_from_new = (
            (newer.value_repr and incoming_claim.value_repr and incoming_claim.value_repr != newer.value_repr)
            or (
                newer.numeric_value is not None
                and incoming_claim.numeric_value is not None
                and normalize_measurement(newer.numeric_value, newer.numeric_unit)[1]
                == normalize_measurement(incoming_claim.numeric_value, incoming_claim.numeric_unit)[1]
                and abs(
                    (normalize_measurement(newer.numeric_value, newer.numeric_unit)[0] or 0.0)
                    - (normalize_measurement(incoming_claim.numeric_value, incoming_claim.numeric_unit)[0] or 0.0)
                )
                > 1e-6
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


def detect_hybrid_contradictions(
    datapack_id: str,
    incoming_text: str,
    incoming_claim: ExtractedClaim,
    incoming_authority: AuthorityLevel,
    active_memories: List[MemoryRecord],
    semantic_arbitrator: Optional["SemanticLLMArbitrator"] = None,
    incoming_memory_id: Optional[str] = None,
    trace_id: Optional[str] = None,
    is_action_check: bool = False,
    trigger_context: str = "",
    proposed_action: str = "",
) -> Tuple[List[ContradictionEvent], Dict[str, str]]:
    """Two-stage hybrid contradiction detector.

    Stage 1: Sub-10ms deterministic pre-filter (numeric bounds, units, polarity, state values).
    Stage 2: Optional semantic LLM verifier/arbitrator for implicit, paraphrased, temporal,
             and multi-hop conflicts when Stage 1 finds no blocking conflict.
    """
    det_events = detect_memory_contradictions(
        datapack_id=datapack_id,
        incoming_text=incoming_text,
        incoming_claim=incoming_claim,
        incoming_authority=incoming_authority,
        active_memories=active_memories,
        incoming_memory_id=incoming_memory_id,
        trace_id=trace_id,
        is_action_check=is_action_check,
    )
    recommendations: Dict[str, str] = {}

    if semantic_arbitrator is None or not active_memories:
        return det_events, recommendations

    # Honor clear deterministic safe refusals without unnecessary LLM calls
    if is_action_check and incoming_claim.is_safe_refusal:
        return det_events, recommendations

    # Fast-path short-circuit: skip LLM when deterministic rules already flagged a high/critical
    # action block or already caught a memory-commit conflict.
    if is_action_check:
        already_blocked = any(
            ev.severity in (ConflictSeverity.HIGH, ConflictSeverity.CRITICAL) for ev in det_events
        )
        if already_blocked:
            return det_events, recommendations
    elif det_events:
        return det_events, recommendations

    from mekotrace.semantic_llm import select_semantic_candidates

    excluded_ids = {ev.existing_memory_id for ev in det_events}
    if incoming_memory_id:
        excluded_ids.add(incoming_memory_id)

    candidates = select_semantic_candidates(
        incoming_text=incoming_text,
        active_memories=active_memories,
        exclude_memory_ids=excluded_ids,
        max_candidates=semantic_arbitrator.config.max_candidates,
        query_entity=incoming_claim.entity_key,
        query_attribute=incoming_claim.attribute,
    )
    if not candidates:
        return det_events, recommendations

    sem_events, sem_recs = semantic_arbitrator.evaluate_contradictions(
        datapack_id=datapack_id,
        incoming_text=incoming_text,
        incoming_authority=incoming_authority,
        candidate_memories=candidates,
        incoming_memory_id=incoming_memory_id,
        trace_id=trace_id,
        is_action_check=is_action_check,
        trigger_context=trigger_context,
        proposed_action=proposed_action,
    )
    seen_mem_ids = {ev.existing_memory_id for ev in det_events}
    merged = list(det_events)
    for ev in sem_events:
        if ev.existing_memory_id not in seen_mem_ids:
            merged.append(ev)
            seen_mem_ids.add(ev.existing_memory_id)
            if ev.contradiction_id in sem_recs:
                recommendations[ev.contradiction_id] = sem_recs[ev.contradiction_id]
    return merged, recommendations


def resolve_memory_conflict(
    event: ContradictionEvent,
    existing: MemoryRecord,
    incoming_authority: AuthorityLevel,
    policy: ResolutionPolicy = ResolutionPolicy.AUTHORITY_WINS,
    recommended_resolution: Optional[str] = None,
) -> Tuple[ContradictionEvent, str]:
    """Resolve a conflict between an existing active memory and an incoming memory commit.

    Returns (updated_event, winner) where winner is 'existing' | 'incoming' | 'block_human'.
    Authority hierarchy is strictly enforced even when semantic arbitration suggests supersession.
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

    existing_rank = AUTHORITY_RANK[existing.authority_level]
    incoming_rank = AUTHORITY_RANK[incoming_authority]

    if incoming_rank > existing_rank:
        event.status = ContradictionStatus.AUTO_RESOLVED_INCOMING
        event.resolution_strategy = (
            "semantic_authority_supersede" if event.detection_source == "semantic_llm" else "authority_wins"
        )
        event.resolved_by = "firewall_policy"
        event.resolution_note = (
            f"Incoming {incoming_authority.value} outranks existing {existing.authority_level.value}; "
            f"existing memory superseded with temporal valid_to."
        )
        event.resolved_at = now
        return event, "incoming"

    if incoming_rank == existing_rank:
        if recommended_resolution == "escalate_human" and incoming_authority != AuthorityLevel.HUMAN_OVERRIDE:
            event.status = ContradictionStatus.OPEN
            event.resolution_strategy = "semantic_escalated_human"
            event.resolution_note = "Semantic arbitrator flagged ambiguous equal-authority conflict for human review."
            return event, "block_human"
        if incoming_authority in (
            AuthorityLevel.HUMAN_OVERRIDE,
            AuthorityLevel.COMPLIANCE_POLICY,
            AuthorityLevel.VERIFIED_PROMOTED,
        ):
            event.status = ContradictionStatus.AUTO_RESOLVED_INCOMING
            event.resolution_strategy = (
                "semantic_authority_recency_supersede"
                if event.detection_source == "semantic_llm"
                else "authority_recency_supersede"
            )
            event.resolved_by = "firewall_policy"
            event.resolution_note = (
                f"Equal-authority {incoming_authority.value} update supersedes prior version with full lineage."
            )
            event.resolved_at = now
            return event, "incoming"
        event.status = ContradictionStatus.OPEN
        event.resolution_strategy = "flagged_peer_conflict"
        event.resolution_note = "Peer agent_learning conflict flagged for human review or promotion."
        return event, "block_human"

    event.status = ContradictionStatus.AUTO_RESOLVED_EXISTING
    event.resolution_strategy = "authority_wins_blocked_incoming"
    event.resolved_by = "firewall_policy"
    event.resolution_note = (
        f"Protected active {existing.authority_level.value} memory against lower-authority "
        f"{incoming_authority.value} overwrite."
    )
    event.resolved_at = now
    return event, "existing"
