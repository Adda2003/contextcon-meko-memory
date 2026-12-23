"""FastAPI end-to-end REST & UI smoke tests using Starlette/FastAPI TestClient."""

from __future__ import annotations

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


def test_health_and_static_ui(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["backend_mode"] == "local"

    ui = client.get("/")
    assert ui.status_code == 200
    assert "MekoTrace" in ui.text


def test_full_api_lifecycle_memory_decision_lineage_replay(client: TestClient):
    # 1. Commit policy memory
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
    assert r1.status_code == 200
    assert r1.json()["accepted"] is True
    mem_id = r1.json()["memory"]["memory_id"]

    # 2. Promote memory
    r_prom = client.post(f"/api/memories/{mem_id}/promote")
    assert r_prom.status_code == 200
    assert r_prom.json()["memory"]["promotion_state"] == "promoted"

    # 3. Record conflicting decision -> BLOCKED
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

    # 4. Inspect lineage & replay
    r_lin = client.get(f"/api/decisions/{trace_id}/lineage")
    assert r_lin.status_code == 200
    assert r_lin.json()["artifact_verified"] is True

    r_rep = client.post(f"/api/decisions/{trace_id}/replay", json={"as_of": "2026-09-12T10:00:00+00:00"})
    assert r_rep.status_code == 200
    assert r_rep.json()["replayed_outcome"] == "blocked"

    # 5. Time-travel query before policy existed -> 0 memories
    r_tt = client.get("/api/time-travel", params={"as_of": "2026-01-01T00:00:00+00:00"})
    assert r_tt.status_code == 200
    assert r_tt.json()["count"] == 0

    # 6. Contradictions list & metrics
    r_con = client.get("/api/contradictions")
    assert r_con.status_code == 200
    assert r_con.json()["count"] >= 1

    r_met = client.get("/api/metrics")
    assert r_met.status_code == 200
    assert r_met.json()["decisions"]["blocked"] == 1


def test_scenario_endpoint_eval_and_reset(client: TestClient):
    r_list = client.get("/api/scenarios")
    assert r_list.status_code == 200
    assert len(r_list.json()["scenarios"]) == 4

    r_run = client.post("/api/scenarios/finops_refund_firewall/run")
    assert r_run.status_code == 200
    out = r_run.json()
    assert out["outcomes"]["early_feb_1200"] == "executed"
    assert out["outcomes"]["sept_1200_blocked"] == "blocked"
    assert out["outcomes"]["sept_350_compliant"] == "executed"
    assert out["counterfactual_replay"]["outcome_changed"] is True

    r_eval = client.get("/api/eval/results")
    assert r_eval.status_code == 200
    assert r_eval.json()["total_scenarios"] == 64

    r_reset = client.post("/api/reset")
    assert r_reset.status_code == 200
    assert r_reset.json()["status"] == "reset_complete"
