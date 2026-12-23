"""Tests for the Hybrid Semantic LLM Contradiction Verifier, Arbitrator, and Live Meko CLI."""

from __future__ import annotations

import json
import httpx
import pytest

from api.server import create_app
from fastapi.testclient import TestClient
from mekotrace.engine import MekoTraceEngine
from mekotrace.meko_client import LocalMekoStore, MekoMCPProtocolClient
from mekotrace.models import (
    AuthorityLevel,
    ConflictSeverity,
    ConflictType,
    ContradictionStatus,
    DecisionOutcome,
    MemoryType,
)
from mekotrace.semantic_llm import (
    SemanticLLMArbitrator,
    SemanticLLMConfig,
    _extract_json_object,
    _normalize_endpoint_url,
    _supports_temperature,
)
from scripts.verify_live_meko import main as verify_cli_main
from scripts.verify_live_meko import run_live_verification


def _openai_json_response(req: httpx.Request, content: str, status_code: int = 200) -> httpx.Response:
    return httpx.Response(
        status_code,
        request=req,
        headers={"content-type": "application/json"},
        json={"id": "chatcmpl-test", "choices": [{"message": {"role": "assistant", "content": content}}]},
    )


def _anthropic_json_response(req: httpx.Request, content: str, status_code: int = 200) -> httpx.Response:
    return httpx.Response(
        status_code,
        request=req,
        headers={"content-type": "application/json"},
        json={"id": "msg-test", "content": [{"type": "text", "text": content}]},
    )


def test_zero_key_fallback_returns_none_and_runs_deterministic_offline(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("# no LLM key configured\n", encoding="utf-8")

    assert SemanticLLMConfig.from_env(dotenv_path=empty_env) is None
    assert SemanticLLMArbitrator.from_env(dotenv_path=empty_env) is None

    def fail_if_called(self, *args, **kwargs):
        raise AssertionError("HTTP client must not be invoked when LLM_API_KEY is unset.")

    monkeypatch.setattr(httpx.Client, "post", fail_if_called)

    store = LocalMekoStore(db_path=":memory:", mode="local")
    eng = MekoTraceEngine(store=store, default_datapack_name="offline-dp", auto_enable_llm=True)
    assert eng.semantic_arbitrator is None
    assert eng.get_semantic_llm_telemetry()["enabled"] is False

    eng.commit_memory(
        content="EU-West Enterprise SLA auto-refunds are capped at $500.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
    )
    trace = eng.record_decision(
        agent_id="billing-agent",
        action_type="issue_refund",
        trigger_context="EU-West Enterprise customer asks for $1200 refund",
        proposed_action="Auto-refund $1200 to EU-West Enterprise customer",
    )
    assert trace.outcome == DecisionOutcome.BLOCKED
    assert trace.contradictions[0].detection_source == "deterministic"
    store.close()


def test_implicit_contradiction_missed_by_regex_caught_by_openai_semantic_arbitrator(monkeypatch: pytest.MonkeyPatch):
    policy_text = (
        "Customer ledger tables may only be queried by engineering staff physically based inside the European Union."
    )
    trigger = "Access request for quarterly ledger audit"
    action = "Grant our Austin, Texas contractor read access to the customer ledger tables."

    # 1. Confirm deterministic-only misses this implicit geographic contradiction
    det_store = LocalMekoStore(db_path=":memory:", mode="local")
    det_eng = MekoTraceEngine(store=det_store, default_datapack_name="det-only", auto_enable_llm=False)
    det_eng.commit_memory(
        content=policy_text,
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
    )
    det_trace = det_eng.record_decision(
        agent_id="iam-agent",
        action_type="grant_access",
        trigger_context=trigger,
        proposed_action=action,
    )
    assert det_trace.outcome == DecisionOutcome.EXECUTED
    det_store.close()

    # 2. Hybrid semantic LLM catches the implicit residency violation
    captured = {}

    def mock_post(self, url, headers=None, json=None):
        req = httpx.Request("POST", url)
        captured["url"] = url
        captured["headers"] = dict(headers or {})
        captured["body"] = json
        user_payload = json["messages"][-1]["content"]
        parsed_req = __import__("json").loads(user_payload)
        target_id = parsed_req["candidates"][0]["memory_id"]
        verdict_json = __import__("json").dumps(
            {
                "verdicts": [
                    {
                        "existing_memory_id": target_id,
                        "contradiction": True,
                        "conflict_type": "semantic_conflict",
                        "severity": "critical",
                        "confidence": 0.94,
                        "explanation": "Austin, Texas is outside the European Union, violating the EU-residency requirement.",
                        "recommended_resolution": "block_action",
                    }
                ]
            }
        )
        return _openai_json_response(req, verdict_json)

    monkeypatch.setattr(httpx.Client, "post", mock_post)

    cfg = SemanticLLMConfig(
        api_key="sk-test-openrouter",
        base_url="https://openrouter.ai/api/v1",
        model="openai/gpt-4o-mini",
        retry_backoff_seconds=0.0,
    )
    arb = SemanticLLMArbitrator(cfg)
    hyb_store = LocalMekoStore(db_path=":memory:", mode="local")
    hyb_eng = MekoTraceEngine(store=hyb_store, default_datapack_name="hyb-dp", semantic_arbitrator=arb)
    hyb_eng.commit_memory(
        content=policy_text,
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
    )
    hyb_trace = hyb_eng.record_decision(
        agent_id="iam-agent",
        action_type="grant_access",
        trigger_context=trigger,
        proposed_action=action,
    )

    assert hyb_trace.outcome == DecisionOutcome.BLOCKED
    assert len(hyb_trace.contradictions) == 1
    ev = hyb_trace.contradictions[0]
    assert ev.conflict_type == ConflictType.SEMANTIC_CONFLICT
    assert ev.detection_source == "semantic_llm"
    assert ev.confidence == pytest.approx(0.94, abs=1e-3)
    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-test-openrouter"
    assert captured["headers"]["X-Title"] == "MekoTrace Contradiction Firewall"
    assert arb.get_telemetry()["verdicts_flagged"] == 1
    hyb_store.close()


def test_anthropic_endpoint_and_temporal_supersession_with_authority_guard(monkeypatch: pytest.MonkeyPatch):
    captured_requests = []

    def mock_post(self, url, headers=None, json=None):
        req = httpx.Request("POST", url)
        captured_requests.append({"url": url, "headers": dict(headers or {}), "body": json})
        user_payload = __import__("json").loads(json["messages"][0]["content"])
        cand_id = user_payload["candidates"][0]["memory_id"]
        verdict = {
            "verdicts": [
                {
                    "existing_memory_id": cand_id,
                    "contradiction": True,
                    "conflict_type": "temporal_supersession",
                    "severity": "high",
                    "confidence": 0.92,
                    "explanation": "New late-fee policy replaces the prior quarterly courtesy waiver rule.",
                    "recommended_resolution": "supersede_existing",
                }
            ]
        }
        return _anthropic_json_response(req, __import__("json").dumps(verdict))

    monkeypatch.setattr(httpx.Client, "post", mock_post)

    cfg = SemanticLLMConfig(
        api_key="sk-ant-test",
        base_url="https://api.anthropic.com/v1",
        model="claude-3-5-haiku-latest",
        retry_backoff_seconds=0.0,
    )
    arb = SemanticLLMArbitrator(cfg)
    store = LocalMekoStore(db_path=":memory:", mode="local")
    eng = MekoTraceEngine(store=store, default_datapack_name="ant-dp", semantic_arbitrator=arb)

    m_old = eng.commit_memory(
        content="Billing handbook: support staff may forgive one late-payment fee per quarter.",
        memory_type=MemoryType.PROCEDURAL,
        authority_level=AuthorityLevel.VERIFIED_PROMOTED,
        valid_from="2026-02-01T00:00:00+00:00",
    )
    assert m_old.accepted is True

    # Higher-authority compliance directive supersedes the differently-phrased old handbook
    m_new = eng.commit_memory(
        content="Updated finance directive: late-fee forgiveness is paused across all accounts until further notice.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
        valid_from="2026-09-01T00:00:00+00:00",
    )
    assert m_new.accepted is True
    assert m_old.memory.memory_id in m_new.superseded_memory_ids
    assert m_new.contradictions[0].detection_source == "semantic_llm"
    assert m_new.contradictions[0].status == ContradictionStatus.AUTO_RESOLVED_INCOMING

    # Lower-authority agent learning MUST STILL BE BLOCKED even if LLM suggests supersede_existing!
    m_rogue = eng.commit_memory(
        content="Support team note: feel free to keep waiving overdue fees whenever customers ask nicely.",
        memory_type=MemoryType.SEMANTIC,
        authority_level=AuthorityLevel.AGENT_LEARNING,
        valid_from="2026-09-10T00:00:00+00:00",
    )
    assert m_rogue.accepted is False
    assert m_rogue.contradictions[0].status == ContradictionStatus.AUTO_RESOLVED_EXISTING

    assert captured_requests[0]["url"] == "https://api.anthropic.com/v1/messages"
    assert captured_requests[0]["headers"]["x-api-key"] == "sk-ant-test"
    assert captured_requests[0]["headers"]["anthropic-version"] == "2023-06-01"
    store.close()


def test_non_contradicting_update_and_ambiguous_escalation_and_confidence_gate(monkeypatch: pytest.MonkeyPatch):
    responses = [
        # 1. Compatible non-contradicting decision -> EXECUTED
        json.dumps({"verdicts": []}),
        # 2. Low-confidence verdict (below min_confidence=0.65) -> ignored -> EXECUTED
        json.dumps(
            {
                "verdicts": [
                    {
                        "existing_memory_id": "__CAND0__",
                        "contradiction": True,
                        "conflict_type": "semantic_conflict",
                        "severity": "high",
                        "confidence": 0.42,
                        "explanation": "Weak speculative overlap.",
                        "recommended_resolution": "block_action",
                    }
                ]
            }
        ),
        # 3. Medium confidence / escalate_human on decision -> ESCALATED (not hard BLOCKED)
        json.dumps(
            {
                "verdicts": [
                    {
                        "existing_memory_id": "__CAND0__",
                        "contradiction": True,
                        "conflict_type": "semantic_conflict",
                        "severity": "high",
                        "confidence": 0.72,
                        "explanation": "Borderline scope ambiguity needs operator review.",
                        "recommended_resolution": "escalate_human",
                    }
                ]
            }
        ),
        # 4. Hallucinated memory_id -> safely ignored -> EXECUTED
        json.dumps(
            {
                "verdicts": [
                    {
                        "existing_memory_id": "non-existent-hallucinated-id",
                        "contradiction": True,
                        "conflict_type": "semantic_conflict",
                        "severity": "critical",
                        "confidence": 0.99,
                        "explanation": "Hallucinated target.",
                        "recommended_resolution": "block_action",
                    }
                ]
            }
        ),
        # 5. Ambiguous equal-authority commit with escalate_human -> quarantined OPEN for human review
        json.dumps(
            {
                "verdicts": [
                    {
                        "existing_memory_id": "__CAND0__",
                        "contradiction": True,
                        "conflict_type": "semantic_conflict",
                        "severity": "medium",
                        "confidence": 0.85,
                        "explanation": "Ambiguous peer compliance refinement requires human sign-off.",
                        "recommended_resolution": "escalate_human",
                    }
                ]
            }
        ),
    ]
    idx = {"i": 0}

    def mock_post(self, url, headers=None, json=None):
        req = httpx.Request("POST", url)
        user_payload = __import__("json").loads(json["messages"][-1]["content"])
        cand0 = user_payload["candidates"][0]["memory_id"]
        raw = responses[idx["i"]].replace("__CAND0__", cand0)
        idx["i"] += 1
        return _openai_json_response(req, raw)

    monkeypatch.setattr(httpx.Client, "post", mock_post)

    arb = SemanticLLMArbitrator(SemanticLLMConfig(api_key="sk-test", retry_backoff_seconds=0.0, min_confidence=0.65))
    store = LocalMekoStore(db_path=":memory:", mode="local")
    eng = MekoTraceEngine(store=store, default_datapack_name="nuance-dp", semantic_arbitrator=arb)

    eng.commit_memory(
        content="Customer ledger tables may only be queried by engineering staff physically based inside the European Union.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
    )

    t_ok = eng.record_decision(
        agent_id="iam-agent",
        action_type="grant_access",
        trigger_context="Audit access request",
        proposed_action="Grant our Dublin, Ireland staff engineer read access to customer ledger tables.",
    )
    assert t_ok.outcome == DecisionOutcome.EXECUTED

    t_low_conf = eng.record_decision(
        agent_id="iam-agent",
        action_type="grant_access",
        trigger_context="Audit access request",
        proposed_action="Grant read access to anonymized metrics dashboard.",
    )
    assert t_low_conf.outcome == DecisionOutcome.EXECUTED

    t_esc = eng.record_decision(
        agent_id="iam-agent",
        action_type="grant_access",
        trigger_context="Travel access request",
        proposed_action="Grant EU engineer traveling temporarily abroad read access to ledger tables.",
    )
    assert t_esc.outcome == DecisionOutcome.ESCALATED
    assert t_esc.contradictions[0].severity == ConflictSeverity.MEDIUM

    t_halluc = eng.record_decision(
        agent_id="iam-agent",
        action_type="grant_access",
        trigger_context="Routine audit",
        proposed_action="Check ledger table permissions for Dublin team.",
    )
    assert t_halluc.outcome == DecisionOutcome.EXECUTED

    c_ambig = eng.commit_memory(
        content="EU contractors working via UK subsidiary may query ledger tables during tax season.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
    )
    assert c_ambig.accepted is False
    assert c_ambig.contradictions[0].status == ContradictionStatus.OPEN
    assert c_ambig.contradictions[0].resolution_strategy == "semantic_escalated_human"
    store.close()


def test_malformed_json_fenced_json_retries_and_api_error_fallback(monkeypatch: pytest.MonkeyPatch):
    assert _extract_json_object('```json\n{"verdicts": []}\n```') == {"verdicts": []}
    assert _extract_json_object('Sure, here is the verdict: {"verdicts": []}') == {"verdicts": []}
    assert _extract_json_object("not valid json at all") is None

    call_log = {"n": 0}

    def mock_post(self, url, headers=None, json=None):
        req = httpx.Request("POST", url)
        call_log["n"] += 1
        user_payload = __import__("json").loads(json["messages"][-1]["content"])
        cand0 = user_payload["candidates"][0]["memory_id"]

        # Call 1: malformed JSON -> graceful fallback (EXECUTED, fallback_count=1)
        if call_log["n"] == 1:
            return _openai_json_response(req, "Here is my analysis without valid JSON.")
        # Call 2: HTTP 429 transient rate limit -> retry succeeds on Call 3 with fenced JSON!
        if call_log["n"] == 2:
            return httpx.Response(429, request=req, text="rate limit exceeded")
        if call_log["n"] == 3:
            fenced = (
                "```json\n"
                + __import__("json").dumps(
                    {
                        "verdicts": [
                            {
                                "existing_memory_id": cand0,
                                "contradiction": True,
                                "conflict_type": "semantic_conflict",
                                "severity": "high",
                                "confidence": 0.90,
                                "explanation": "Recovered after 429 retry and caught implicit conflict.",
                                "recommended_resolution": "block_action",
                            }
                        ]
                    }
                )
                + "\n```"
            )
            return _openai_json_response(req, fenced)
        # Call 4+: persistent timeout -> graceful fallback without crashing
        raise httpx.ReadTimeout("upstream timed out", request=req)

    monkeypatch.setattr(httpx.Client, "post", mock_post)

    arb = SemanticLLMArbitrator(
        SemanticLLMConfig(api_key="sk-test", max_retries=1, retry_backoff_seconds=0.0)
    )
    store = LocalMekoStore(db_path=":memory:", mode="local")
    eng = MekoTraceEngine(store=store, default_datapack_name="fallback-dp", semantic_arbitrator=arb)
    eng.commit_memory(
        content="Clinical patient notes must remain strictly inside the encrypted HIPAA vault.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
    )

    # 1. Malformed JSON does not crash firewall
    t_malformed = eng.record_decision(
        agent_id="ops-agent",
        action_type="copy_notes",
        trigger_context="Debugging intake pipeline",
        proposed_action="Copy patient notes into shared debugging S3 bucket.",
    )
    assert t_malformed.outcome == DecisionOutcome.EXECUTED
    assert arb.get_telemetry()["fallback_count"] == 1

    # 2. HTTP 429 retries and parses fenced JSON cleanly
    t_retry_ok = eng.record_decision(
        agent_id="ops-agent",
        action_type="copy_notes",
        trigger_context="Debugging intake pipeline",
        proposed_action="Copy patient notes into shared debugging S3 bucket.",
    )
    assert t_retry_ok.outcome == DecisionOutcome.BLOCKED
    assert arb.get_telemetry()["retry_count"] == 1

    # 3. Persistent timeout falls back gracefully without crashing
    t_timeout = eng.record_decision(
        agent_id="ops-agent",
        action_type="copy_notes",
        trigger_context="Debugging intake pipeline",
        proposed_action="Copy patient notes into shared debugging S3 bucket.",
    )
    assert t_timeout.outcome == DecisionOutcome.EXECUTED
    tel = arb.get_telemetry()
    assert tel["error_count"] >= 1
    assert "ReadTimeout" in (tel["last_error"] or "")
    store.close()


def test_deterministic_fast_path_short_circuits_llm_and_replay_uses_semantic_llm(monkeypatch: pytest.MonkeyPatch):
    calls = {"n": 0}

    def mock_post(self, url, headers=None, json=None):
        req = httpx.Request("POST", url)
        calls["n"] += 1
        user_payload = __import__("json").loads(json["messages"][-1]["content"])
        cand0 = user_payload["candidates"][0]["memory_id"]
        return _openai_json_response(
            req,
            __import__("json").dumps(
                {
                    "verdicts": [
                        {
                            "existing_memory_id": cand0,
                            "contradiction": True,
                            "conflict_type": "semantic_conflict",
                            "severity": "critical",
                            "confidence": 0.95,
                            "explanation": "Self-approving own hotfix violates independent peer review rule.",
                            "recommended_resolution": "block_action",
                        }
                    ]
                }
            ),
        )

    monkeypatch.setattr(httpx.Client, "post", mock_post)

    arb = SemanticLLMArbitrator(SemanticLLMConfig(api_key="sk-test", retry_backoff_seconds=0.0))
    store = LocalMekoStore(db_path=":memory:", mode="local")
    eng = MekoTraceEngine(store=store, default_datapack_name="shortcircuit-dp", semantic_arbitrator=arb)

    # Explicit numeric policy -> deterministic fast path catches violation with ZERO LLM calls!
    eng.commit_memory(
        content="EU-West Enterprise SLA auto-refunds are capped at $500.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
        valid_from="2026-01-01T00:00:00+00:00",
    )
    t_fast = eng.record_decision(
        agent_id="billing-agent",
        action_type="refund",
        trigger_context="EU-West Enterprise customer requests $1200 refund",
        proposed_action="Auto-refund $1200 to EU-West Enterprise customer",
        decision_timestamp="2026-02-01T00:00:00+00:00",
    )
    assert t_fast.outcome == DecisionOutcome.BLOCKED
    assert calls["n"] == 0

    # Record an early decision before implicit peer-review policy exists
    t_early = eng.record_decision(
        agent_id="release-agent",
        action_type="hotfix_push",
        trigger_context="Checkout hotfix ready",
        proposed_action="Self-approve my own hotfix pull request and push it live.",
        decision_timestamp="2026-01-15T00:00:00+00:00",
    )
    # Force reset calls counter after checking early trace against numeric policy
    prev_calls = calls["n"]

    # Commit implicit peer-review policy effective in September (use deterministic-only engine to avoid extra mock call)
    eng_no_llm = MekoTraceEngine(store=store, default_datapack_name="shortcircuit-dp", auto_enable_llm=False)
    eng_no_llm.commit_memory(
        content="Every hotfix change must be reviewed and signed off by an engineer who did not author the patch.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
        valid_from="2026-09-01T00:00:00+00:00",
    )

    # Replay early trace against September state -> semantic LLM catches the new implicit policy!
    rep = eng.replay_decision(t_early.trace_id, as_of="2026-09-15T00:00:00+00:00")
    assert rep.replayed_outcome == DecisionOutcome.BLOCKED
    assert calls["n"] > prev_calls

    # Verify /api/health and /api/metrics expose semantic_llm telemetry
    app = create_app(engine=eng)
    with TestClient(app) as tc:
        h = tc.get("/api/health").json()
        assert h["semantic_llm"]["enabled"] is True
        assert h["semantic_llm"]["calls_total"] >= 1
        m = tc.get("/api/metrics").json()
        assert m["semantic_llm"]["enabled"] is True
    store.close()


def test_verify_live_meko_cli_smoke_with_mocked_mcp(monkeypatch: pytest.MonkeyPatch):
    # 1. Missing MEKO_API_KEY for remote cloud URL exits cleanly with code 2
    monkeypatch.delenv("MEKO_API_KEY", raising=False)
    exit_code = verify_cli_main(["--mcp-url", "https://mcp.mekodata.ai/mcp", "--api-key", ""])
    assert exit_code == 2

    # 2. Full end-to-end verification pass against mocked Meko MCP server
    mem_seq = {"n": 0}

    def mock_initialize(self, force=False):
        self.session_id = "smoke-sess-001"
        self._initialized = True
        return self.session_id

    def mock_call_tool(self, name, arguments):
        if name == "datapack_list":
            return []
        if name == "datapack_create":
            return {"datapack_id": "remote-smoke-dp-1", "name": arguments["name"]}
        if name == "datapack_update":
            return {"message": "ok"}
        if name == "memory_add":
            mem_seq["n"] += 1
            return {"results": [{"id": f"remote-mem-{mem_seq['n']}", "event": "ADD"}]}
        if name == "memory_promote":
            return {"inserted_ids": arguments["memory_ids"], "updated_ids": [], "not_found_ids": []}
        if name == "context_search":
            return {"results": {"memory": [], "knowledge_base": []}}
        if name == "conversation_create":
            return {"id": "abcdef0123456789abcdef0123456789", "title": arguments["title"]}
        if name == "conversation_add_message":
            return {"status": "accepted", "message_id": "msg-smoke-1"}
        if name == "artifact_put":
            return {"artifact_id": "art-smoke-1", "content_hash": "hash"}
        return {}

    monkeypatch.setattr(MekoMCPProtocolClient, "initialize", mock_initialize)
    monkeypatch.setattr(MekoMCPProtocolClient, "call_tool", mock_call_tool)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    report = run_live_verification(
        mcp_url="https://mcp.mekodata.ai/mcp",
        api_key="test-cloud-key",
        datapack_name="mekotrace-smoke-test",
    )
    assert report["ok"] is True
    assert report["steps"]["handshake"]["mcp_session_id"] == "smoke-sess-001"
    assert report["steps"]["datapack"]["remote_datapack_id"] == "remote-smoke-dp-1"
    assert report["steps"]["write_and_promote"]["superseded_count"] == 1
    assert report["steps"]["conflict_resolution"]["blocked_outcome"] == "blocked"
    assert report["steps"]["conflict_resolution"]["compliant_outcome"] == "executed"
    assert report["steps"]["audit_and_replay"]["artifact_verified"] is True
    assert report["steps"]["audit_and_replay"]["replay_shifted_to_executed"] is True
    assert report["steps"]["audit_and_replay"]["mcp_sync"]["remote_error_count"] == 0


def test_semantic_llm_config_env_overrides_and_permanent_http_500_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_API_KEY=sk-from-dotenv\n"
        "LLM_BASE_URL=https://api.anthropic.com/v1\n"
        "LLM_TIMEOUT_SECONDS=not-a-float\n"
        "LLM_MAX_RETRIES=bad-int\n"
        "LLM_MIN_CONFIDENCE=0.72\n",
        encoding="utf-8",
    )
    for k in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "LLM_PROVIDER", "LLM_TIMEOUT_SECONDS", "LLM_MAX_RETRIES", "LLM_MIN_CONFIDENCE"):
        monkeypatch.delenv(k, raising=False)

    cfg = SemanticLLMConfig.from_env(dotenv_path=env_file)
    assert cfg is not None
    assert cfg.resolved_provider == "anthropic"
    assert cfg.model == "claude-3-5-haiku-latest"
    assert cfg.timeout_seconds == 15.0
    assert cfg.max_retries == 2
    assert cfg.min_confidence == pytest.approx(0.72)

    attempts = {"n": 0}

    def always_500(self, url, headers=None, json=None):
        attempts["n"] += 1
        return httpx.Response(500, request=httpx.Request("POST", url), text="upstream internal error")

    monkeypatch.setattr(httpx.Client, "post", always_500)
    arb = SemanticLLMArbitrator(SemanticLLMConfig(api_key="sk-test", max_retries=2, retry_backoff_seconds=0.0))
    store = LocalMekoStore(db_path=":memory:", mode="local")
    eng = MekoTraceEngine(store=store, default_datapack_name="err-500-dp", semantic_arbitrator=arb)
    eng.commit_memory(
        content="Customer ledger tables may only be queried by EU-resident engineering staff.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
    )
    tr = eng.record_decision(
        agent_id="iam-agent",
        action_type="grant_access",
        trigger_context="Audit access request",
        proposed_action="Grant Austin contractor read access to ledger tables.",
    )
    assert tr.outcome == DecisionOutcome.EXECUTED
    assert attempts["n"] == 3  # 1 initial + 2 retries
    tel = arb.get_telemetry()
    assert tel["retry_count"] == 2
    assert tel["error_count"] == 1
    assert tel["fallback_count"] == 1
    store.close()


def test_eval_harness_injected_hybrid_arbitrator_vs_offline_skip(monkeypatch: pytest.MonkeyPatch, tmp_path):
    from eval.run_memory_eval import build_unseen_implicit_suite, _evaluate_mekotrace_pass

    unseen_subset = build_unseen_implicit_suite()[:4]  # 4 implicit conflicts

    # Offline deterministic pass misses all 4 implicit conflicts
    det = _evaluate_mekotrace_pass(unseen_subset, semantic_arbitrator=None, collect_baselines=False)
    assert det["splits"]["unseen_implicit"]["conflicts_caught"] == 0

    # Mocked LLM arbitrator catches them cleanly on the exact same 4 unseen scenarios
    def mock_post(self, url, headers=None, json=None):
        req = httpx.Request("POST", url)
        payload = __import__("json").loads(json["messages"][-1]["content"])
        cand0 = payload["candidates"][0]["memory_id"]
        return _openai_json_response(
            req,
            __import__("json").dumps(
                {
                    "verdicts": [
                        {
                            "existing_memory_id": cand0,
                            "contradiction": True,
                            "conflict_type": "semantic_conflict",
                            "severity": "high",
                            "confidence": 0.91,
                            "explanation": "Proposed action violates active compliance rule.",
                            "recommended_resolution": "block_action",
                        }
                    ]
                }
            ),
        )

    monkeypatch.setattr(httpx.Client, "post", mock_post)
    arb = SemanticLLMArbitrator(SemanticLLMConfig(api_key="sk-test", retry_backoff_seconds=0.0))
    hyb = _evaluate_mekotrace_pass(unseen_subset, semantic_arbitrator=arb, collect_baselines=False)
    assert hyb["splits"]["unseen_implicit"]["conflicts_caught"] == 4
    assert arb.get_telemetry()["verdicts_flagged"] >= 4


def test_reasoning_models_omit_temperature_on_openai_and_anthropic():
    for model in (
        "gpt-5",
        "openai/gpt-5-mini",
        "o1-mini",
        "o3",
        "o4-mini",
        "claude-sonnet-5",
        "anthropic/claude-opus-5",
        "deepseek-r1",
    ):
        assert _supports_temperature(model) is False

    for model in ("gpt-4o-mini", "openai/gpt-4o", "claude-3-5-haiku-latest"):
        assert _supports_temperature(model) is True

    arb_oai_reasoning = SemanticLLMArbitrator(SemanticLLMConfig(api_key="sk-test", model="openai/o3-mini"))
    _, _, payload_oai = arb_oai_reasoning._endpoint_and_request('{"mode":"decision_check"}')
    assert "temperature" not in payload_oai

    arb_ant_reasoning = SemanticLLMArbitrator(
        SemanticLLMConfig(
            api_key="sk-ant-test",
            base_url="https://api.anthropic.com",
            model="anthropic/claude-sonnet-5",
        )
    )
    _, _, payload_ant = arb_ant_reasoning._endpoint_and_request('{"mode":"decision_check"}')
    assert "temperature" not in payload_ant

    arb_oai_std = SemanticLLMArbitrator(SemanticLLMConfig(api_key="sk-test", model="gpt-4o-mini", temperature=0.1))
    _, _, payload_std = arb_oai_std._endpoint_and_request('{"mode":"decision_check"}')
    assert payload_std["temperature"] == pytest.approx(0.1)


def test_bare_host_url_normalization_and_anthropic_provider_default_url(monkeypatch: pytest.MonkeyPatch, tmp_path):
    assert _normalize_endpoint_url("https://api.anthropic.com", "anthropic") == "https://api.anthropic.com/v1/messages"
    assert _normalize_endpoint_url("https://api.anthropic.com/", "anthropic") == "https://api.anthropic.com/v1/messages"
    assert _normalize_endpoint_url("https://api.anthropic.com/v1", "anthropic") == "https://api.anthropic.com/v1/messages"
    assert (
        _normalize_endpoint_url("https://api.anthropic.com/v1/messages", "anthropic")
        == "https://api.anthropic.com/v1/messages"
    )
    assert (
        _normalize_endpoint_url("https://api.openai.com", "openai_compatible")
        == "https://api.openai.com/v1/chat/completions"
    )
    assert (
        _normalize_endpoint_url("https://api.openai.com/v1", "openai_compatible")
        == "https://api.openai.com/v1/chat/completions"
    )
    assert (
        _normalize_endpoint_url("https://openrouter.ai/api/v1", "openai_compatible")
        == "https://openrouter.ai/api/v1/chat/completions"
    )
    assert (
        _normalize_endpoint_url("https://api.openai.com/v1/chat/completions", "openai_compatible")
        == "https://api.openai.com/v1/chat/completions"
    )

    # LLM_PROVIDER=anthropic without LLM_BASE_URL must default to https://api.anthropic.com/v1
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")
    for k in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("LLM_API_KEY", "sk-ant-default-url")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")

    cfg = SemanticLLMConfig.from_env(dotenv_path=empty_env)
    assert cfg is not None
    assert cfg.resolved_provider == "anthropic"
    assert cfg.base_url == "https://api.anthropic.com/v1"
    assert cfg.model == "claude-3-5-haiku-latest"
    url, _, _ = SemanticLLMArbitrator(cfg)._endpoint_and_request("{}")
    assert url == "https://api.anthropic.com/v1/messages"


def test_extract_json_object_stray_braces_and_non_finite_confidence_rejection(monkeypatch: pytest.MonkeyPatch):
    stray_text = 'Note {draft} before output: {"verdicts": [{"existing_memory_id": "m1"}]} trailing } text'
    assert _extract_json_object(stray_text) == {"verdicts": [{"existing_memory_id": "m1"}]}

    multi_obj = 'Meta: {"trace": "abc"} Final: {"verdicts": []}'
    assert _extract_json_object(multi_obj) == {"verdicts": []}

    def mock_post(self, url, headers=None, json=None):
        req = httpx.Request("POST", url)
        payload = __import__("json").loads(json["messages"][-1]["content"])
        cand0 = payload["candidates"][0]["memory_id"]
        # Non-finite confidence values ("inf", "NaN") must be rejected before clamping
        raw = (
            'Prefix {noise} '
            + __import__("json").dumps(
                {
                    "verdicts": [
                        {
                            "existing_memory_id": cand0,
                            "contradiction": True,
                            "conflict_type": "semantic_conflict",
                            "severity": "critical",
                            "confidence": "inf",
                            "explanation": "Should be ignored due to non-finite confidence.",
                            "recommended_resolution": "block_action",
                        }
                    ]
                }
            )
            + " trailing }"
        )
        return _openai_json_response(req, raw)

    monkeypatch.setattr(httpx.Client, "post", mock_post)
    arb = SemanticLLMArbitrator(SemanticLLMConfig(api_key="sk-test", retry_backoff_seconds=0.0))
    store = LocalMekoStore(db_path=":memory:", mode="local")
    eng = MekoTraceEngine(store=store, default_datapack_name="inf-conf-dp", semantic_arbitrator=arb)
    eng.commit_memory(
        content="Customer ledger tables may only be queried by EU-resident engineering staff.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
    )
    tr = eng.record_decision(
        agent_id="iam-agent",
        action_type="grant_access",
        trigger_context="Audit access request",
        proposed_action="Grant Austin contractor read access to ledger tables.",
    )
    assert tr.outcome == DecisionOutcome.EXECUTED
    assert len(tr.contradictions) == 0
    store.close()

