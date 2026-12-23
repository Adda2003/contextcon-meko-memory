"""Strict protocol contract tests matching live upstream `github.com/yugabyte/meko` Go MCP handlers."""

from __future__ import annotations

import json as json_mod
import re
import httpx
import pytest

from mekotrace.meko_client import (
    MCP_PROTOCOL_VERSION,
    LocalMekoStore,
    MekoMCPError,
    MekoMCPProtocolClient,
    create_store_from_env,
)
from mekotrace.models import MemoryRecord

HEX32_RE = re.compile(r"^[0-9a-f]{32}$")


def test_unsupported_meko_mode_raises_value_error(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEKO_MODE", "yugabyte")
    with pytest.raises(ValueError, match="Unsupported MEKO_MODE='yugabyte'"):
        create_store_from_env(":memory:")

    with pytest.raises(ValueError, match="Unsupported MEKO_MODE='yugabyte'"):
        LocalMekoStore(db_path=":memory:", mode="yugabyte")


def test_mcp_session_lifecycle_headers_and_auto_reinit(monkeypatch: pytest.MonkeyPatch):
    events = []
    session_counter = {"n": 0}
    expired_once = {"done": False}

    def mock_post(self, url, headers=None, json=None):
        req = httpx.Request("POST", url)
        method = json.get("method")
        events.append({"method": method, "headers": dict(headers or {}), "body": json})

        if method == "initialize":
            session_counter["n"] += 1
            sid = f"sess-cloud-{session_counter['n']}"
            return httpx.Response(
                200,
                request=req,
                headers={"content-type": "application/json", "Mcp-Session-Id": sid},
                json={
                    "jsonrpc": "2.0",
                    "id": json["id"],
                    "result": {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "serverInfo": {"name": "Meko", "version": "1.0.0"},
                    },
                },
            )

        if method == "notifications/initialized":
            assert headers.get("Mcp-Session-Id") == f"sess-cloud-{session_counter['n']}"
            return httpx.Response(202, request=req, text="")

        if method == "tools/call":
            assert headers.get("MCP-Protocol-Version") == MCP_PROTOCOL_VERSION
            assert headers.get("Mcp-Session-Id") == f"sess-cloud-{session_counter['n']}"
            # Simulate session expiry (HTTP 404) once on first memory_add call -> client must auto-reinit!
            if json["params"]["name"] == "memory_add" and not expired_once["done"]:
                expired_once["done"] = True
                return httpx.Response(404, request=req, text="session expired")

            tool = json["params"]["name"]
            args = json["params"]["arguments"]
            # Strict upstream contract: 32-hex conversation_id on every tool
            assert HEX32_RE.match(args.get("conversation_id", "")), f"Bad conversation_id on {tool}: {args}"

            if tool == "datapack_create":
                # Strict upstream contract: NO unknown `description` argument on datapack_create!
                assert "description" not in args, "datapack_create must NOT send unknown `description` arg"
                assert set(args.keys()) <= {"name", "conversation_id", "folder_id"}
                return httpx.Response(
                    200,
                    request=req,
                    headers={"content-type": "application/json"},
                    json={
                        "jsonrpc": "2.0",
                        "id": json["id"],
                        "result": {
                            "content": [{"type": "text", "text": '{"datapack_id":"dp-cloud-123","name":"ops"}'}],
                            "structuredContent": {"result": '{"datapack_id":"dp-cloud-123","name":"ops"}'},
                            "isError": False,
                        },
                    },
                )

            if tool == "memory_add":
                # Strict upstream contract: `text` required string + `metadata` JSON string
                assert isinstance(args.get("text"), str) and len(args["text"]) > 0
                assert "messages" not in args
                assert isinstance(args.get("metadata"), str)
                parsed_meta = json_mod.loads(args["metadata"]) if isinstance(args["metadata"], str) else None
                assert isinstance(parsed_meta, dict)
                # Return Streamable HTTP SSE response
                sse = (
                    "event: message\n"
                    'data: {"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"{\\"results\\":[{\\"id\\":\\"11111111-2222-3333-4444-555555555555\\",\\"event\\":\\"ADD\\"}]}"}]}}\n\n'
                )
                return httpx.Response(200, request=req, headers={"content-type": "text/event-stream"}, text=sse)

        return httpx.Response(200, request=req, headers={"content-type": "application/json"}, json={"jsonrpc": "2.0", "id": 1, "result": {}})

    monkeypatch.setattr(httpx.Client, "post", mock_post)

    client = MekoMCPProtocolClient(mcp_url="https://mcp.mekodata.ai/mcp", api_key="meko-secret-key")
    created = client.datapack_create(name="ops")
    assert created["datapack_id"] == "dp-cloud-123"
    assert client.session_id == "sess-cloud-1"

    added = client.memory_add(
        datapack_id="dp-cloud-123",
        text="Cap EU-West refunds at $500.",
        agent_id="billing-agent",
        metadata={"memory_type": "policy"},
    )
    assert added["results"][0]["id"] == "11111111-2222-3333-4444-555555555555"
    # Session re-initialized after 404 expiry!
    assert client.session_id == "sess-cloud-2"
    methods = [e["method"] for e in events]
    assert methods.count("initialize") == 2
    assert methods.count("notifications/initialized") == 2


def test_mcp_error_detection_is_error_and_inband(monkeypatch: pytest.MonkeyPatch):
    def mock_post(self, url, headers=None, json=None):
        req = httpx.Request("POST", url)
        m = json.get("method")
        if m == "initialize":
            return httpx.Response(200, request=req, json={"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": MCP_PROTOCOL_VERSION}})
        if m == "notifications/initialized":
            return httpx.Response(202, request=req, text="")
        tool = json["params"]["name"]
        if tool == "memory_add":
            return httpx.Response(
                200,
                request=req,
                json={"jsonrpc": "2.0", "id": json["id"], "result": {"isError": True, "content": [{"type": "text", "text": "invalid_argument"}]}},
            )
        return httpx.Response(
            200,
            request=req,
            json={"jsonrpc": "2.0", "id": json["id"], "result": {"isError": False, "content": [{"type": "text", "text": '{"error":"datapack_access_denied","detail":"missing"}'}]}},
        )

    monkeypatch.setattr(httpx.Client, "post", mock_post)
    client = MekoMCPProtocolClient(mcp_url="http://127.0.0.1:7777/mcp")

    with pytest.raises(MekoMCPError, match="invalid_argument"):
        client.memory_add(datapack_id="dp-1", text="test")

    with pytest.raises(MekoMCPError, match="datapack_access_denied"):
        client.memory_promote(datapack_id="dp-1", memory_ids=["uuid-1"])


def test_store_mcp_sync_forwards_remote_uuids_plan_list_context_merge_and_telemetry(monkeypatch: pytest.MonkeyPatch):
    calls = []

    def mock_call_tool(self, name, arguments):
        calls.append((name, arguments))
        if name == "datapack_list":
            assert HEX32_RE.match(arguments["conversation_id"])
            return []
        if name == "datapack_create":
            assert "description" not in arguments
            assert HEX32_RE.match(arguments["conversation_id"])
            return {"datapack_id": "remote-dp-777", "name": arguments["name"]}
        if name == "datapack_update":
            return {"message": "datapack updated"}
        if name == "memory_add":
            assert isinstance(arguments["text"], str)
            assert isinstance(arguments["metadata"], str)
            assert HEX32_RE.match(arguments["conversation_id"])
            return {"results": [{"id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "event": "ADD"}]}
        if name == "memory_promote":
            assert arguments["memory_ids"] == ["aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"]
            assert HEX32_RE.match(arguments["conversation_id"])
            assert arguments["agent_id"] == "sre-agent"
            return {"inserted_ids": arguments["memory_ids"], "updated_ids": [], "not_found_ids": []}
        if name == "conversation_create":
            return {"id": "99999999888877776666555544443333", "title": arguments["title"]}
        if name == "conversation_add_message":
            assert arguments["conversation_id"] == "99999999888877776666555544443333"
            assert isinstance(arguments["plan"], list), "plan MUST be List[str]"
            return {"status": "accepted", "message_id": "msg-1"}
        if name == "context_search":
            return {
                "results": {
                    "memory": [
                        {
                            "id": "remote-only-mem-1",
                            "memory": "Remote Meko Cloud fact: payments-db SLA requires <50ms p99.",
                            "score": 0.88,
                            "raw_similarity_score": 0.85,
                        }
                    ],
                    "knowledge_base": [],
                }
            }
        if name == "artifact_put":
            assert HEX32_RE.match(arguments["conversation_id"])
            return {"artifact_id": "art-1", "content_hash": "abc"}
        return {}

    monkeypatch.setattr(MekoMCPProtocolClient, "call_tool", mock_call_tool)
    mcp_client = MekoMCPProtocolClient(mcp_url="https://mcp.mekodata.ai/mcp", api_key="live-key")
    store = LocalMekoStore(db_path=":memory:", mode="mcp", mcp_client=mcp_client)

    dp = store.ensure_datapack("cloud-ops-pack", "production governance")
    assert dp.remote_datapack_id == "remote-dp-777"

    mem = MemoryRecord(
        memory_id="local-uuid-1",
        datapack_id=dp.datapack_id,
        content="Payments-DB failover region is eu-central-1.",
        agent_id="sre-agent",
    )
    inserted = store.insert_memory(mem)
    assert inserted.remote_memory_id == "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"

    # Promote must forward the REAL remote Meko UUID (not local-uuid-1!)
    store.promote_memory(dp.datapack_id, mem.memory_id)

    # Conversation must call conversation_create BEFORE conversation_add_message, and pass plan as list[str]
    cid = store.ensure_conversation(dp.datapack_id, "sre-agent", "Sev1 failover")
    store.add_conversation_turn(
        dp.datapack_id,
        cid,
        "sre-agent",
        input_text="Failover check",
        output_text="Routed to eu-central-1",
        reasoning="Active policy verified",
        plan=["Step 1: check policy", "Step 2: failover"],
    )

    # context_search must query & merge remote Meko Cloud hits
    hits, _ = store.context_search(dp.datapack_id, "payments-db SLA p99", agent_id="sre-agent", limit=5)
    assert any("Remote Meko Cloud fact" in h.content for h in hits)

    store.put_artifact(dp.datapack_id, "trace.json", {"trace_id": "t1"})

    telemetry = store.get_sync_telemetry()
    assert telemetry["remote_connected"] is True
    assert telemetry["remote_synced_count"] >= 8
    assert telemetry["remote_error_count"] == 0
    assert telemetry["last_sync_error"] is None

    tool_seq = [c[0] for c in calls]
    assert tool_seq.index("conversation_create") < tool_seq.index("conversation_add_message")
    store.close()


def test_local_to_mcp_switch_backfills_remote_datapack_id(tmp_path, monkeypatch: pytest.MonkeyPatch):
    db_file = str(tmp_path / "switch_mode.db")

    # 1. Start in `local` mode -> datapack has remote_datapack_id=None
    local_store = LocalMekoStore(db_path=db_file, mode="local")
    dp_local = local_store.ensure_datapack("existing-ops-dp", "ops memory")
    assert dp_local.remote_datapack_id is None
    assert dp_local.backend_mode == "local"
    local_store.close()

    # 2. Re-open SAME SQLite DB in `mcp` mode -> must backfill remote_datapack_id & backend_mode='mcp'
    calls = []

    def mock_call_tool(self, name, arguments):
        calls.append((name, arguments))
        if name == "datapack_list":
            return []
        if name == "datapack_create":
            return {"datapack_id": "backfilled-cloud-dp-888", "name": arguments["name"]}
        if name == "datapack_update":
            return {"message": "updated"}
        if name == "memory_add":
            return {"results": [{"id": "remote-mem-uuid-123", "event": "ADD"}]}
        return {}

    monkeypatch.setattr(MekoMCPProtocolClient, "call_tool", mock_call_tool)
    mcp_client = MekoMCPProtocolClient(mcp_url="https://mcp.mekodata.ai/mcp", api_key="live-token")
    mcp_store = LocalMekoStore(db_path=db_file, mode="mcp", mcp_client=mcp_client)

    dp_upgraded = mcp_store.ensure_datapack("existing-ops-dp", "ops memory")
    assert dp_upgraded.datapack_id == dp_local.datapack_id
    assert dp_upgraded.remote_datapack_id == "backfilled-cloud-dp-888"
    assert dp_upgraded.backend_mode == "mcp"

    # Subsequent memory insert MUST now sync to the backfilled remote datapack!
    mem = MemoryRecord(memory_id="m-after-switch", datapack_id=dp_upgraded.datapack_id, content="Cap refunds at $500.")
    inserted = mcp_store.insert_memory(mem)
    assert inserted.remote_memory_id == "remote-mem-uuid-123"
    assert any(c[0] == "memory_add" and c[1]["datapack_id"] == "backfilled-cloud-dp-888" for c in calls)
    mcp_store.close()


def test_commit_memory_auto_promote_triggers_remote_memory_promote(monkeypatch: pytest.MonkeyPatch):
    from mekotrace.engine import MekoTraceEngine
    from mekotrace.models import AuthorityLevel, MemoryType

    calls = []

    def mock_call_tool(self, name, arguments):
        calls.append((name, arguments))
        if name == "datapack_list":
            return [{"datapack_id": "remote-dp-promo", "datapack_name": "promo-pack"}]
        if name == "memory_add":
            return {"results": [{"id": "rem-policy-uuid-0001", "event": "ADD"}]}
        if name == "memory_promote":
            return {"inserted_ids": arguments["memory_ids"], "updated_ids": [], "not_found_ids": []}
        return {}

    monkeypatch.setattr(MekoMCPProtocolClient, "call_tool", mock_call_tool)
    mcp_client = MekoMCPProtocolClient(mcp_url="https://mcp.mekodata.ai/mcp", api_key="live-token")
    store = LocalMekoStore(db_path=":memory:", mode="mcp", mcp_client=mcp_client)
    eng = MekoTraceEngine(store=store, default_datapack_name="promo-pack")

    res = eng.commit_memory(
        content="EU-West Enterprise SLA auto-refunds are strictly capped at $500.",
        memory_type=MemoryType.POLICY,
        authority_level=AuthorityLevel.COMPLIANCE_POLICY,
        agent_id="compliance-agent",
        auto_promote=True,
    )
    assert res.accepted is True
    assert res.memory.remote_memory_id == "rem-policy-uuid-0001"
    promo_calls = [c for c in calls if c[0] == "memory_promote"]
    assert len(promo_calls) == 1
    assert promo_calls[0][1]["datapack_id"] == "remote-dp-promo"
    assert promo_calls[0][1]["memory_ids"] == ["rem-policy-uuid-0001"]
    store.close()


def test_quarantined_memory_does_not_leak_to_mcp_until_human_override(monkeypatch: pytest.MonkeyPatch):
    from mekotrace.engine import MekoTraceEngine
    from mekotrace.models import AuthorityLevel, MemoryType, ResolutionPolicy

    calls = []
    mem_counter = {"n": 0}

    def mock_call_tool(self, name, arguments):
        calls.append((name, arguments))
        if name == "datapack_list":
            return [{"datapack_id": "remote-dp-q", "datapack_name": "quarantine-pack"}]
        if name == "memory_add":
            mem_counter["n"] += 1
            return {"results": [{"id": f"rem-uuid-{mem_counter['n']}", "event": "ADD"}]}
        if name == "memory_promote":
            return {"inserted_ids": arguments["memory_ids"], "updated_ids": [], "not_found_ids": []}
        return {}

    monkeypatch.setattr(MekoMCPProtocolClient, "call_tool", mock_call_tool)
    mcp_client = MekoMCPProtocolClient(mcp_url="https://mcp.mekodata.ai/mcp", api_key="live-token")
    store = LocalMekoStore(db_path=":memory:", mode="mcp", mcp_client=mcp_client)
    eng = MekoTraceEngine(store=store, default_datapack_name="quarantine-pack")

    # 1. Commit valid active memory -> synced once to remote Meko
    r1 = eng.commit_memory(
        content="Payments-DB failover region is us-west-2.",
        memory_type=MemoryType.PROCEDURAL,
        authority_level=AuthorityLevel.VERIFIED_PROMOTED,
        agent_id="sre-a",
        valid_from="2026-03-01T00:00:00+00:00",
    )
    assert r1.accepted is True
    assert len([c for c in calls if c[0] == "memory_add"]) == 1

    # 2. Commit conflicting memory blocked/quarantined -> MUST NOT call remote memory_add!
    r2 = eng.commit_memory(
        content="Payments-DB failover region is eu-central-1.",
        memory_type=MemoryType.PROCEDURAL,
        authority_level=AuthorityLevel.VERIFIED_PROMOTED,
        agent_id="sre-b",
        valid_from="2026-04-01T00:00:00+00:00",
        resolution_policy=ResolutionPolicy.BLOCK_FOR_HUMAN,
    )
    assert r2.accepted is False
    assert r2.memory.remote_memory_id is None
    assert len([c for c in calls if c[0] == "memory_add"]) == 1  # No leak to Meko Cloud!

    # 3. Human override accepts quarantined memory -> NOW syncs via memory_add AND promotes via memory_promote!
    eng.resolve_contradiction(
        contradiction_id=r2.contradictions[0].contradiction_id,
        resolved_by="sre-director",
        resolution_note="Approved eu-central-1 cutover.",
        action="human_override",
    )
    add_calls = [c for c in calls if c[0] == "memory_add"]
    promo_calls = [c for c in calls if c[0] == "memory_promote"]
    assert len(add_calls) == 2
    assert "eu-central-1" in add_calls[1][1]["text"]
    assert len(promo_calls) == 1
    assert promo_calls[0][1]["memory_ids"] == ["rem-uuid-2"]
    store.close()


def test_structured_content_plain_text_error_raises_meko_mcp_error(monkeypatch: pytest.MonkeyPatch):
    def mock_post(self, url, headers=None, json=None):
        req = httpx.Request("POST", url)
        m = json.get("method")
        if m == "initialize":
            return httpx.Response(200, request=req, json={"jsonrpc": "2.0", "id": 1, "result": {"protocolVersion": MCP_PROTOCOL_VERSION}})
        if m == "notifications/initialized":
            return httpx.Response(202, request=req, text="")
        return httpx.Response(
            200,
            request=req,
            json={
                "jsonrpc": "2.0",
                "id": json["id"],
                "result": {
                    "isError": False,
                    "content": [{"type": "text", "text": "Error: metadata must be a valid JSON string."}],
                    "structuredContent": {"result": "Error: metadata must be a valid JSON string."},
                },
            },
        )

    monkeypatch.setattr(httpx.Client, "post", mock_post)
    client = MekoMCPProtocolClient(mcp_url="http://127.0.0.1:7777/mcp")
    with pytest.raises(MekoMCPError, match="metadata must be a valid JSON string"):
        client.memory_add(datapack_id="dp-1", text="test")


def test_dotenv_autoload_precedence_and_default_datapack(tmp_path, monkeypatch: pytest.MonkeyPatch):
    from mekotrace.engine import MekoTraceEngine
    from mekotrace.meko_client import load_dotenv_if_present

    env_file = tmp_path / ".env"
    env_file.write_text(
        '# MekoTrace test config\n'
        'MEKO_MODE="local"\n'
        "MEKO_DEFAULT_DATAPACK='custom-env-datapack'\n"
        'MEKO_API_KEY="from-dotenv-file" # inline comment\n',
        encoding="utf-8",
    )

    monkeypatch.delenv("MEKO_MODE", raising=False)
    monkeypatch.delenv("MEKO_DEFAULT_DATAPACK", raising=False)
    # Real process env var MUST beat `.env`
    monkeypatch.setenv("MEKO_API_KEY", "real-env-wins")

    loaded = load_dotenv_if_present(dotenv_path=env_file)
    assert loaded["MEKO_MODE"] == "local"
    assert loaded["MEKO_DEFAULT_DATAPACK"] == "custom-env-datapack"
    assert loaded["MEKO_API_KEY"] == "real-env-wins"

    store = create_store_from_env(db_path_override=":memory:", dotenv_path=env_file)
    eng = MekoTraceEngine(store=store)
    assert eng.default_datapack.datapack_name == "custom-env-datapack"
    store.close()
