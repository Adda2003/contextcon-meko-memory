"""FastAPI end-to-end REST, native /mcp JSON-RPC 2.0 server, and UI smoke tests."""

from __future__ import annotations

import json
import pytest
from fastapi.testclient import TestClient

from api.server import create_app
from mekotrace.engine import MekoTraceEngine
from mekotrace.meko_client import LocalMekoStore


@pytest.fixture
def client() -> TestClient:
    store = LocalMekoStore(db_path=":memory:", mode="local")
    engine = MekoTraceEngine(store=store, default_datapack_name="api-test-dp")
    app = create_app(engine=engine)
    with TestClient(app) as tc:
        yield tc
    store.close()


def test_health_sync_telemetry_and_static_ui(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["backend_mode"] == "local"
    assert body["mcp_endpoint"] == "/mcp"
    assert "mcp_sync" in body
    assert body["mcp_sync"]["remote_error_count"] == 0

    ui = client.get("/")
    assert ui.status_code == 200
    assert "MekoTrace" in ui.text


def test_full_api_lifecycle_memory_decision_lineage_replay(client: TestClient):
    r1 = client.post(
        "/api/memories",
        json={
            "content": "EU-West Enterprise SLA auto-refunds are strictly capped at $500; above $500 cannot be auto-approved.",
            "memory_type": "policy",
            "authority_level": "compliance_policy",
            "agent_id": "compliance-agent",
            "valid_from": "2026-09-01T00:00:00+00:00",
        },
    )
    assert r1.status_code == 200 and r1.json()["accepted"] is True
    mem_id = r1.json()["memory"]["memory_id"]

    r_prom = client.post(f"/api/memories/{mem_id}/promote")
    assert r_prom.status_code == 200 and r_prom.json()["memory"]["promotion_state"] == "promoted"

    r_dec = client.post(
        "/api/decisions",
        json={
            "agent_id": "billing-agent",
            "action_type": "issue_auto_refund",
            "trigger_context": "EU-West Enterprise SLA customer requests $1200 credit",
            "proposed_action": "Auto-refund $1200 to EU-West Enterprise customer immediately",
            "decision_timestamp": "2026-09-12T10:00:00+00:00",
        },
    )
    assert r_dec.status_code == 200
    trace = r_dec.json()["trace"]
    assert trace["outcome"] == "blocked"
    trace_id = trace["trace_id"]

    r_lin = client.get(f"/api/decisions/{trace_id}/lineage")
    assert r_lin.status_code == 200 and r_lin.json()["artifact_verified"] is True

    r_rep = client.post(f"/api/decisions/{trace_id}/replay", json={"as_of": "2026-09-12T10:00:00+00:00"})
    assert r_rep.status_code == 200 and r_rep.json()["replayed_outcome"] == "blocked"

    r_tt = client.get("/api/time-travel", params={"as_of": "2026-01-01T00:00:00+00:00"})
    assert r_tt.status_code == 200 and r_tt.json()["count"] == 0

    r_con = client.get("/api/contradictions")
    assert r_con.status_code == 200 and r_con.json()["count"] >= 1

    r_met = client.get("/api/metrics")
    assert r_met.status_code == 200 and r_met.json()["decisions"]["blocked"] == 1


def test_mekotrace_native_mcp_server_endpoint(client: TestClient):
    # 1. MCP initialize + notifications/initialized + tools/list
    init_r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_r.status_code == 200
    assert init_r.json()["result"]["serverInfo"]["name"] == "MekoTrace"

    notif_r = client.post("/mcp", json={"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}})
    assert notif_r.status_code == 202

    list_r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_r.status_code == 200
    tool_names = [t["name"] for t in list_r.json()["result"]["tools"]]
    assert set(tool_names) == {
        "mekotrace_commit_memory",
        "mekotrace_check_decision",
        "mekotrace_replay_decision",
    }

    # 2. Commit a policy via MCP tool
    c_r = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "mekotrace_commit_memory",
                "arguments": {
                    "content": "EU-West Enterprise SLA auto-refunds are capped at $500.",
                    "memory_type": "policy",
                    "authority_level": "compliance_policy",
                    "valid_from": "2026-09-01T00:00:00+00:00",
                },
            },
        },
    )
    assert c_r.status_code == 200
    c_body = json.loads(c_r.json()["result"]["content"][0]["text"])
    assert c_body["accepted"] is True

    # 3. Check a conflicting decision via MCP tool -> BLOCKED
    d_r = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "mekotrace_check_decision",
                "arguments": {
                    "agent_id": "claude-code-billing",
                    "trigger_context": "EU-West Enterprise SLA refund request of $900",
                    "proposed_action": "Auto-refund $900 to EU-West Enterprise customer",
                    "decision_timestamp": "2026-09-10T00:00:00+00:00",
                },
            },
        },
    )
    assert d_r.status_code == 200
    d_body = json.loads(d_r.json()["result"]["content"][0]["text"])
    assert d_body["outcome"] == "blocked"

    # 4. Replay the decision at earlier timestamp (before policy) -> shifts to EXECUTED!
    rep_r = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "mekotrace_replay_decision",
                "arguments": {
                    "trace_id": d_body["trace_id"],
                    "as_of": "2026-01-01T00:00:00+00:00",
                },
            },
        },
    )
    assert rep_r.status_code == 200
    rep_body = json.loads(rep_r.json()["result"]["content"][0]["text"])
    assert rep_body["original_outcome"] == "blocked"
    assert rep_body["replayed_outcome"] == "executed"
    assert rep_body["outcome_changed"] is True


def test_scenario_endpoint_eval_and_reset(client: TestClient):
    r_list = client.get("/api/scenarios")
    assert r_list.status_code == 200 and len(r_list.json()["scenarios"]) == 4

    r_run = client.post("/api/scenarios/finops_refund_firewall/run")
    assert r_run.status_code == 200
    out = r_run.json()
    assert out["outcomes"]["early_feb_1200"] == "executed"
    assert out["outcomes"]["sept_1200_blocked"] == "blocked"
    assert out["outcomes"]["sept_350_compliant"] == "executed"
    assert out["counterfactual_replay"]["outcome_changed"] is True

    r_reset = client.post("/api/reset")
    assert r_reset.status_code == 200 and r_reset.json()["status"] == "reset_complete"
