"""Optional Semantic LLM Contradiction Verifier and Conflict Arbitrator.

Pairs with MekoTrace's fast deterministic pre-filter to catch implicit, paraphrased,
temporal, and multi-hop policy conflicts that regex and canonical slot rules miss.

Supports OpenAI, OpenRouter, and Anthropic-compatible HTTP endpoints via stdlib + httpx
with structured JSON output, bounded retries, timeouts, and graceful zero-key fallback.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx

from mekotrace.embeddings import hybrid_score
from mekotrace.meko_client import load_dotenv_if_present
from mekotrace.models import (
    AUTHORITY_RANK,
    AuthorityLevel,
    ConflictSeverity,
    ConflictType,
    ContradictionEvent,
    MemoryRecord,
    MemoryType,
)

RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504}

SYSTEM_PROMPT = """You are the semantic contradiction verifier for MekoTrace, a multi-agent policy and memory firewall.
Compare an incoming statement (either a proposed agent action or a new memory commit) against candidate active memories.

Return ONLY valid JSON with this exact top-level shape:
{
  "verdicts": [
    {
      "existing_memory_id": "<exact memory_id from candidates>",
      "contradiction": true,
      "conflict_type": "semantic_conflict | temporal_supersession | numeric_conflict | polarity_conflict | state_value_conflict | none",
      "severity": "low | medium | high | critical",
      "confidence": 0.0,
      "explanation": "One concise factual sentence explaining the conflict or supersession.",
      "recommended_resolution": "block_action | keep_existing | supersede_existing | escalate_human | allow"
    }
  ]
}

Rules:
1. Flag genuine implicit, paraphrased, multi-hop, arithmetic, geographic, or temporal contradictions against candidate memories.
2. Do NOT flag compatible actions within policy limits, orthogonal policies, distinct regions/tenants/tiers/services, or safe refusals/escalations that obey policy.
3. For mode="memory_commit", if the new memory clearly updates or retires an older rule using different phrasing, set contradiction=true, conflict_type="temporal_supersession", and recommended_resolution="supersede_existing" (or "keep_existing" if lower authority contradicts compliance policy, or "escalate_human" if ambiguous).
4. Only reference memory_id values that appear verbatim in the candidate list.
5. If no candidate memory contradicts the incoming statement, return {"verdicts": []}.
"""


@dataclass
class SemanticLLMConfig:
    api_key: str
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-4o-mini"
    provider: str = "auto"  # "auto" | "openai_compatible" | "anthropic"
    timeout_seconds: float = 15.0
    max_retries: int = 2
    retry_backoff_seconds: float = 0.25
    min_confidence: float = 0.65
    temperature: float = 0.0
    max_candidates: int = 5

    @property
    def resolved_provider(self) -> str:
        prov = (self.provider or "auto").strip().lower()
        if prov in ("anthropic", "claude"):
            return "anthropic"
        if prov in ("openai", "openai_compatible", "openrouter"):
            return "openai_compatible"
        url_low = (self.base_url or "").lower().rstrip("/")
        if "anthropic.com" in url_low or url_low.endswith("/messages"):
            return "anthropic"
        return "openai_compatible"

    @classmethod
    def from_env(cls, dotenv_path: Optional[Path] = None) -> Optional["SemanticLLMConfig"]:
        load_dotenv_if_present(dotenv_path=dotenv_path)
        api_key = os.getenv("LLM_API_KEY", "").strip()
        if not api_key:
            return None

        provider = os.getenv("LLM_PROVIDER", "auto").strip().lower() or "auto"
        default_base_url = (
            "https://api.anthropic.com/v1" if provider in ("anthropic", "claude") else "https://api.openai.com/v1"
        )
        base_url = os.getenv("LLM_BASE_URL", "").strip() or default_base_url
        default_model = (
            "claude-3-5-haiku-latest"
            if (
                provider in ("anthropic", "claude")
                or "anthropic.com" in base_url.lower()
                or base_url.lower().rstrip("/").endswith("/messages")
            )
            else "gpt-4o-mini"
        )
        model = os.getenv("LLM_MODEL", default_model).strip() or default_model

        def _float_env(name: str, default: float) -> float:
            raw = os.getenv(name, "").strip()
            if not raw:
                return default
            try:
                parsed = float(raw)
                return parsed if math.isfinite(parsed) else default
            except ValueError:
                return default

        def _int_env(name: str, default: int) -> int:
            raw = os.getenv(name, "").strip()
            if not raw:
                return default
            try:
                return int(raw)
            except ValueError:
                return default

        return cls(
            api_key=api_key,
            base_url=base_url.rstrip("/"),
            model=model,
            provider=provider,
            timeout_seconds=max(1.0, _float_env("LLM_TIMEOUT_SECONDS", 15.0)),
            max_retries=max(0, _int_env("LLM_MAX_RETRIES", 2)),
            retry_backoff_seconds=max(0.0, _float_env("LLM_RETRY_BACKOFF_SECONDS", 0.25)),
            min_confidence=min(1.0, max(0.0, _float_env("LLM_MIN_CONFIDENCE", 0.65))),
            temperature=max(0.0, _float_env("LLM_TEMPERATURE", 0.0)),
            max_candidates=max(1, _int_env("LLM_MAX_CANDIDATES", 5)),
        )


def select_semantic_candidates(
    incoming_text: str,
    active_memories: List[MemoryRecord],
    exclude_memory_ids: Optional[set[str]] = None,
    max_candidates: int = 5,
    query_entity: str = "",
    query_attribute: str = "",
) -> List[MemoryRecord]:
    """Rank active memories for semantic LLM verification.

    Gives a moderate priority boost to policy and override memories so paraphrased
    compliance rules are not crowded out by background distractors.
    """
    excluded = exclude_memory_ids or set()
    scored: List[Tuple[float, MemoryRecord]] = []
    for mem in active_memories:
        if not mem.is_active or mem.memory_id in excluded:
            continue
        sim, _ = hybrid_score(
            incoming_text,
            mem.content,
            doc_entity=mem.entity_key,
            doc_attribute=mem.attribute,
            query_entity=query_entity,
            query_attribute=query_attribute,
        )
        policy_bonus = 0.0
        if mem.memory_type == MemoryType.POLICY:
            policy_bonus += 0.14
        if mem.authority_level in (AuthorityLevel.COMPLIANCE_POLICY, AuthorityLevel.HUMAN_OVERRIDE):
            policy_bonus += 0.10
        elif mem.authority_level == AuthorityLevel.VERIFIED_PROMOTED:
            policy_bonus += 0.05
        scored.append((sim + policy_bonus, mem))

    scored.sort(key=lambda item: (item[0], AUTHORITY_RANK[item[1].authority_level], item[1].valid_from), reverse=True)
    return [mem for _, mem in scored[:max_candidates]]


def _supports_temperature(model: str) -> bool:
    """Return False for reasoning models that reject the temperature parameter."""
    name = (model or "").strip().lower()
    if "/" in name:
        name = name.rsplit("/", 1)[-1]
    return not name.startswith(("gpt-5", "o1", "o3", "o4-", "claude-sonnet-5", "claude-opus-5", "deepseek-r1"))


def _normalize_endpoint_url(base_url: str, provider: str) -> str:
    """Normalize provider base URL to the exact completion/messages endpoint without duplicating /v1."""
    raw = (base_url or "").strip().rstrip("/")
    path = (urlparse(raw).path or "").rstrip("/")

    if provider == "anthropic":
        if path.endswith("/v1/messages") or path.endswith("/messages"):
            return raw
        if path.endswith("/v1"):
            return f"{raw}/messages"
        if not path:
            return f"{raw}/v1/messages"
        return f"{raw}/messages"

    if path.endswith("/chat/completions"):
        return raw
    if not path:
        return f"{raw}/v1/chat/completions"
    return f"{raw}/chat/completions"


def _extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON object from raw LLM output, handling fences, prose, and stray braces."""
    if not raw_text or not isinstance(raw_text, str):
        return None
    cleaned = raw_text.strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    first_dict: Optional[Dict[str, Any]] = None
    for fence_match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE):
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                if "verdicts" in parsed:
                    return parsed
                if first_dict is None:
                    first_dict = parsed
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    idx = cleaned.find("{")
    while idx != -1:
        try:
            obj, end_idx = decoder.raw_decode(cleaned, idx)
            if isinstance(obj, dict):
                if "verdicts" in obj:
                    return obj
                if first_dict is None:
                    first_dict = obj
            idx = cleaned.find("{", max(idx + 1, end_idx))
        except json.JSONDecodeError:
            idx = cleaned.find("{", idx + 1)

    return first_dict


def _map_conflict_type(raw_type: str, is_action_check: bool) -> ConflictType:
    key = (raw_type or "").strip().lower()
    if key == "numeric_conflict":
        return ConflictType.NUMERIC_CONFLICT
    if key == "polarity_conflict":
        return ConflictType.POLARITY_CONFLICT
    if key == "state_value_conflict":
        return ConflictType.STATE_VALUE_CONFLICT
    if key in ("temporal_stale_action", "temporal_supersession"):
        return ConflictType.TEMPORAL_STALE_ACTION if is_action_check else ConflictType.SEMANTIC_CONFLICT
    return ConflictType.SEMANTIC_CONFLICT


def _map_severity(
    raw_severity: str,
    existing: MemoryRecord,
    confidence: float,
    recommended_resolution: str,
) -> ConflictSeverity:
    if recommended_resolution == "escalate_human":
        return ConflictSeverity.MEDIUM

    sev_map = {
        "low": ConflictSeverity.LOW,
        "medium": ConflictSeverity.MEDIUM,
        "high": ConflictSeverity.HIGH,
        "critical": ConflictSeverity.CRITICAL,
    }
    parsed = sev_map.get((raw_severity or "").strip().lower(), ConflictSeverity.MEDIUM)

    # Gate blocking severity by confidence so borderline verdicts escalate instead of blindly blocking.
    if confidence < 0.78 and parsed in (ConflictSeverity.HIGH, ConflictSeverity.CRITICAL):
        return ConflictSeverity.MEDIUM

    if existing.authority_level in (AuthorityLevel.HUMAN_OVERRIDE, AuthorityLevel.COMPLIANCE_POLICY):
        if confidence >= 0.80 and parsed in (ConflictSeverity.LOW, ConflictSeverity.MEDIUM):
            return ConflictSeverity.HIGH
    return parsed


class SemanticLLMArbitrator:
    """HTTP client for structured semantic contradiction verification and arbitration."""

    def __init__(self, config: SemanticLLMConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self.calls_total: int = 0
        self.calls_succeeded: int = 0
        self.verdicts_flagged: int = 0
        self.retry_count: int = 0
        self.error_count: int = 0
        self.fallback_count: int = 0
        self.last_error: Optional[str] = None

    @classmethod
    def from_env(cls, dotenv_path: Optional[Path] = None) -> Optional["SemanticLLMArbitrator"]:
        cfg = SemanticLLMConfig.from_env(dotenv_path=dotenv_path)
        return cls(cfg) if cfg else None

    def get_telemetry(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "enabled": True,
                "provider": self.config.resolved_provider,
                "model": self.config.model,
                "base_url": self.config.base_url,
                "calls_total": self.calls_total,
                "calls_succeeded": self.calls_succeeded,
                "verdicts_flagged": self.verdicts_flagged,
                "retry_count": self.retry_count,
                "error_count": self.error_count,
                "fallback_count": self.fallback_count,
                "last_error": self.last_error,
            }

    def _endpoint_and_request(self, user_prompt: str) -> Tuple[str, Dict[str, str], Dict[str, Any]]:
        provider = self.config.resolved_provider
        url = _normalize_endpoint_url(self.config.base_url, provider)
        include_temp = _supports_temperature(self.config.model)

        if provider == "anthropic":
            headers = {
                "x-api-key": self.config.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            payload: Dict[str, Any] = {
                "model": self.config.model,
                "max_tokens": 700,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            if include_temp:
                payload["temperature"] = self.config.temperature
            return url, headers, payload

        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        if "openrouter.ai" in url.lower():
            headers["X-Title"] = "MekoTrace Contradiction Firewall"
        payload = {
            "model": self.config.model,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if include_temp:
            payload["temperature"] = self.config.temperature
        return url, headers, payload

    @staticmethod
    def _extract_response_text(provider: str, body: Dict[str, Any]) -> str:
        if provider == "anthropic":
            blocks = body.get("content")
            if isinstance(blocks, list):
                parts = [str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
                return "\n".join(p for p in parts if p).strip()
            return ""
        choices = body.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") or {}
            content = msg.get("content", "")
            if isinstance(content, list):
                return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict)).strip()
            return str(content or "").strip()
        return ""

    def _call_llm_json(self, user_prompt: str) -> Optional[Dict[str, Any]]:
        url, headers, payload = self._endpoint_and_request(user_prompt)
        provider = self.config.resolved_provider

        with self._lock:
            self.calls_total += 1

        last_exc: Optional[str] = None
        for attempt in range(self.config.max_retries + 1):
            try:
                with httpx.Client(timeout=self.config.timeout_seconds) as client:
                    resp = client.post(url, headers=headers, json=payload)

                if resp.status_code in RETRYABLE_HTTP_STATUS:
                    last_exc = f"HTTP {resp.status_code}: {resp.text[:200]}"
                    if attempt < self.config.max_retries:
                        with self._lock:
                            self.retry_count += 1
                        if self.config.retry_backoff_seconds > 0:
                            time.sleep(self.config.retry_backoff_seconds * (2**attempt))
                        continue
                    raise RuntimeError(last_exc)

                resp.raise_for_status()
                body = resp.json()
                raw_text = self._extract_response_text(provider, body)
                parsed = _extract_json_object(raw_text)
                if parsed is None or not isinstance(parsed.get("verdicts"), list):
                    with self._lock:
                        self.fallback_count += 1
                        self.last_error = "Malformed JSON verdict payload from semantic LLM."
                    return None

                with self._lock:
                    self.calls_succeeded += 1
                return parsed

            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = f"{type(exc).__name__}: {exc}"
                if attempt < self.config.max_retries:
                    with self._lock:
                        self.retry_count += 1
                    if self.config.retry_backoff_seconds > 0:
                        time.sleep(self.config.retry_backoff_seconds * (2**attempt))
                    continue
                with self._lock:
                    self.error_count += 1
                    self.fallback_count += 1
                    self.last_error = last_exc
                return None
            except Exception as exc:
                last_exc = str(exc)
                with self._lock:
                    self.error_count += 1
                    self.fallback_count += 1
                    self.last_error = last_exc
                return None

        with self._lock:
            self.error_count += 1
            self.fallback_count += 1
            self.last_error = last_exc or "Semantic LLM request failed after retries."
        return None

    def evaluate_contradictions(
        self,
        datapack_id: str,
        incoming_text: str,
        incoming_authority: AuthorityLevel,
        candidate_memories: List[MemoryRecord],
        incoming_memory_id: Optional[str] = None,
        trace_id: Optional[str] = None,
        is_action_check: bool = False,
        trigger_context: str = "",
        proposed_action: str = "",
    ) -> Tuple[List[ContradictionEvent], Dict[str, str]]:
        """Run semantic LLM verification on shortlisted active memories.

        Returns `(events, recommended_resolutions_by_contradiction_id)`.
        Always returns `([], {})` safely on API or parsing errors.
        """
        if not candidate_memories:
            return [], {}

        cand_by_id = {m.memory_id: m for m in candidate_memories}
        prompt_obj: Dict[str, Any] = {
            "mode": "decision_check" if is_action_check else "memory_commit",
            "incoming_authority": incoming_authority.value,
            "candidates": [
                {
                    "memory_id": m.memory_id,
                    "memory_type": m.memory_type.value,
                    "authority_level": m.authority_level.value,
                    "valid_from": m.valid_from,
                    "content": m.content,
                }
                for m in candidate_memories
            ],
        }
        if is_action_check:
            prompt_obj["trigger_context"] = trigger_context
            prompt_obj["proposed_action"] = proposed_action or incoming_text
        else:
            prompt_obj["incoming_memory"] = incoming_text

        parsed = self._call_llm_json(json.dumps(prompt_obj, ensure_ascii=True))
        if not parsed:
            return [], {}

        events: List[ContradictionEvent] = []
        recommendations: Dict[str, str] = {}
        seen_ids: set[str] = set()

        for item in parsed.get("verdicts", []):
            if not isinstance(item, dict):
                continue
            if not bool(item.get("contradiction", False)):
                continue
            mem_id = str(item.get("existing_memory_id", "")).strip()
            if not mem_id or mem_id not in cand_by_id or mem_id in seen_ids:
                continue

            try:
                conf = float(item.get("confidence", 0.0))
            except (TypeError, ValueError):
                conf = 0.0
            if not math.isfinite(conf):
                continue
            conf = min(1.0, max(0.0, conf))
            if conf < self.config.min_confidence:
                continue

            existing = cand_by_id[mem_id]
            rec_res = str(item.get("recommended_resolution", "block_action" if is_action_check else "keep_existing")).strip().lower()
            if rec_res == "allow":
                continue

            conflict_type = _map_conflict_type(str(item.get("conflict_type", "semantic_conflict")), is_action_check)
            severity = _map_severity(str(item.get("severity", "high")), existing, conf, rec_res)
            explanation = str(item.get("explanation", "")).strip() or (
                f"Semantic LLM verifier detected {conflict_type.value} against active {existing.authority_level.value} memory."
            )

            ev = ContradictionEvent(
                contradiction_id=str(uuid.uuid4()),
                datapack_id=datapack_id,
                conflict_type=conflict_type,
                severity=severity,
                existing_memory_id=existing.memory_id,
                existing_content=existing.content,
                existing_authority=existing.authority_level,
                incoming_memory_id=incoming_memory_id,
                incoming_content=incoming_text,
                incoming_authority=incoming_authority,
                trace_id=trace_id,
                entity_key=existing.entity_key,
                attribute=existing.attribute,
                explanation=explanation,
                detection_source="semantic_llm",
                confidence=round(conf, 3),
            )
            events.append(ev)
            recommendations[ev.contradiction_id] = rec_res
            seen_ids.add(mem_id)

        if events:
            with self._lock:
                self.verdicts_flagged += len(events)

        return events, recommendations
