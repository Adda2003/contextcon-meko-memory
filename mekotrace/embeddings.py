"""Deterministic hybrid semantic + lexical retrieval engine for MekoTrace.

Zero external model download, zero GPU, deterministic across platforms, and sub-2ms per query.
Combines:
1. Canonicalized domain-aware token vectors (cosine similarity)
2. Character 3-gram TF weighting (tolerant to identifiers, regions, SKUs, and morphology)
3. Exact entity/attribute metadata boosting (mirroring Meko's entity-boosted hybrid search)
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Set, Tuple

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for", "from",
    "has", "have", "in", "into", "is", "it", "its", "of", "on", "or", "that",
    "the", "their", "them", "they", "this", "to", "was", "were", "will", "with",
    "our", "we", "you", "your", "should", "must", "can", "may", "any", "all",
    "per", "via", "when", "where", "which", "who", "what", "why", "how",
}

SYNONYM_MAP: Dict[str, str] = {
    "refunds": "refund",
    "reimburse": "refund",
    "reimbursement": "refund",
    "payout": "refund",
    "credit": "refund",
    "cap": "limit",
    "maximum": "limit",
    "max": "limit",
    "ceiling": "limit",
    "threshold": "limit",
    "prohibited": "forbidden",
    "disallowed": "forbidden",
    "blocked": "forbidden",
    "banned": "forbidden",
    "denied": "forbidden",
    "unauthorized": "forbidden",
    "forbid": "forbidden",
    "permitted": "allowed",
    "approved": "allowed",
    "authorized": "allowed",
    "enabled": "allowed",
    "allow": "allowed",
    "failover": "failover",
    "fallback": "failover",
    "dr": "failover",
    "outage": "incident",
    "downtime": "incident",
    "sev1": "critical",
    "p0": "critical",
    "freeze": "frozen",
    "locked": "frozen",
    "suspend": "frozen",
    "suspended": "frozen",
    "escalation": "escalate",
    "escalated": "escalate",
    "approval": "signoff",
    "sign-off": "signoff",
    "vp": "executive",
    "cfo": "executive",
    "latency": "timeout",
    "sla": "sla",
    "hipaa": "compliance",
    "gdpr": "compliance",
    "pci": "compliance",
    "soc2": "compliance",
    "pii": "pii",
    "token": "credential",
    "apikey": "credential",
    "secret": "credential",
    "rotate": "rotation",
    "rotated": "rotation",
    "deploy": "deployment",
    "deployments": "deployment",
    "release": "deployment",
    "releases": "deployment",
    "rollout": "deployment",
    "rollback": "rollback",
    "revert": "rollback",
    "canary": "canary",
    "discount": "discount",
    "discounts": "discount",
    "rebate": "discount",
    "quota": "limit",
    "rate": "limit",
    "retention": "retention",
    "ttl": "retention",
    "archive": "retention",
    "eu-west": "eu_west",
    "eu-west-1": "eu_west",
    "eu-central": "eu_central",
    "eu-central-1": "eu_central",
    "us-east": "us_east",
    "us-east-1": "us_east",
    "us-west": "us_west",
    "us-west-2": "us_west",
    "ap-south": "ap_south",
    "ap-south-1": "ap_south",
}

TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_\-\.]*[a-zA-Z0-9]|[a-zA-Z0-9]")


def normalize_token(tok: str) -> str:
    t = tok.lower().strip("._-")
    if not t:
        return ""
    if t in SYNONYM_MAP:
        return SYNONYM_MAP[t]
    # Simple deterministic suffix normalization
    if len(t) > 5 and t.endswith("ing"):
        t = t[:-3]
    elif len(t) > 4 and t.endswith("ed") and not t.endswith("eed"):
        t = t[:-2]
    elif len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
        t = t[:-1]
    return SYNONYM_MAP.get(t, t)


def tokenize(text: str) -> List[str]:
    raw = TOKEN_RE.findall(text.lower())
    out: List[str] = []
    for tok in raw:
        norm = normalize_token(tok)
        if not norm or norm in STOPWORDS:
            continue
        out.append(norm)
        # Also split hyphenated identifiers (e.g. eu-west-1 -> eu, west)
        if "-" in tok:
            for part in tok.split("-"):
                p = normalize_token(part)
                if p and p not in STOPWORDS and p != norm:
                    out.append(p)
    return out


def char_trigrams(text: str) -> List[str]:
    cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    if len(cleaned) < 3:
        return [cleaned] if cleaned else []
    grams = [cleaned[i : i + 3] for i in range(len(cleaned) - 2)]
    return [g for g in grams if not g.isspace()]


def build_feature_vector(text: str, entity_key: str = "", attribute: str = "") -> Dict[str, float]:
    """Build an L2-normalized sparse feature vector for deterministic cosine similarity."""
    vec: Dict[str, float] = {}
    tokens = tokenize(text)
    tok_counts = Counter(tokens)

    # Word unigrams (weight 1.0, sublinear TF)
    for tok, cnt in tok_counts.items():
        vec[f"w:{tok}"] = 1.0 + math.log(cnt)

    # Word bigrams (weight 0.85 for phrase precision)
    for i in range(len(tokens) - 1):
        bg = f"b:{tokens[i]}_{tokens[i+1]}"
        vec[bg] = vec.get(bg, 0.0) + 0.85

    # Character trigrams (weight 0.35 for fuzzy / identifier matching)
    tri_counts = Counter(char_trigrams(text))
    for tri, cnt in tri_counts.items():
        vec[f"c:{tri}"] = 0.35 * (1.0 + 0.5 * math.log(cnt))

    # Structured entity / attribute features (mirrors Meko entity boost)
    if entity_key:
        ek = normalize_token(entity_key)
        if ek:
            vec[f"e:{ek}"] = 2.2
            for part in tokenize(entity_key.replace("_", " ")):
                vec[f"w:{part}"] = max(vec.get(f"w:{part}", 0.0), 1.4)
    if attribute:
        ak = normalize_token(attribute)
        if ak:
            vec[f"a:{ak}"] = 1.8
            for part in tokenize(attribute.replace("_", " ")):
                vec[f"w:{part}"] = max(vec.get(f"w:{part}", 0.0), 1.2)

    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm > 0.0:
        for k in list(vec.keys()):
            vec[k] /= norm
    return vec


def cosine_similarity(v1: Dict[str, float], v2: Dict[str, float]) -> float:
    if not v1 or not v2:
        return 0.0
    if len(v1) > len(v2):
        v1, v2 = v2, v1
    dot = sum(val * v2[k] for k, val in v1.items() if k in v2)
    return max(0.0, min(1.0, dot))


def lexical_overlap_score(query_tokens: Iterable[str], doc_tokens: Iterable[str]) -> float:
    q_set = set(query_tokens)
    d_set = set(doc_tokens)
    if not q_set or not d_set:
        return 0.0
    inter = q_set & d_set
    recall = len(inter) / len(q_set)
    precision = len(inter) / len(d_set)
    if recall + precision == 0:
        return 0.0
    # Recall-weighted F-beta (beta=1.5) favors matching all query concepts
    beta2 = 2.25
    return ((1 + beta2) * precision * recall) / (beta2 * precision + recall)


def hybrid_score(
    query: str,
    doc_text: str,
    doc_entity: str = "",
    doc_attribute: str = "",
    query_entity: str = "",
    query_attribute: str = "",
    authority_bonus: float = 0.0,
) -> Tuple[float, float]:
    """Return (hybrid_score, raw_cosine_similarity) in [0.0, 1.0]."""
    q_vec = build_feature_vector(query, query_entity, query_attribute)
    d_vec = build_feature_vector(doc_text, doc_entity, doc_attribute)
    raw_cos = cosine_similarity(q_vec, d_vec)

    q_toks = tokenize(query + " " + query_entity.replace("_", " ") + " " + query_attribute.replace("_", " "))
    d_toks = tokenize(doc_text + " " + doc_entity.replace("_", " ") + " " + doc_attribute.replace("_", " "))
    lex = lexical_overlap_score(q_toks, d_toks)

    entity_boost = 0.0
    if doc_entity:
        norm_ent = doc_entity.lower().replace("_", " ").replace("-", " ")
        q_low = (query + " " + query_entity).lower().replace("_", " ").replace("-", " ")
        if norm_ent and norm_ent in q_low:
            entity_boost += 0.16
        elif query_entity and normalize_token(query_entity) == normalize_token(doc_entity):
            entity_boost += 0.16
    if doc_attribute:
        norm_attr = doc_attribute.lower().replace("_", " ").replace("-", " ")
        q_low = (query + " " + query_attribute).lower().replace("_", " ").replace("-", " ")
        if norm_attr and norm_attr in q_low:
            entity_boost += 0.10
        elif query_attribute and normalize_token(query_attribute) == normalize_token(doc_attribute):
            entity_boost += 0.10

    combined = min(1.0, 0.55 * raw_cos + 0.35 * lex + entity_boost + authority_bonus)
    return round(combined, 4), round(raw_cos, 4)


def content_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
