"""Tests verifying MekoMCPProtocolClient speaks YugabyteDB Meko's official Streamable HTTP MCP protocol."""

from __future__ import annotations

import json
import httpx
import pytest

from mekotrace.meko_client import LocalMekoStore, MekoMCPProtocolClient
from mekotrace.models import MemoryRecord


def test_mcp_client_json_and_sse_parsing(monkeypatch: pytest.MonkeyPatch):
    captured_requests = []

    def mock_post(self, url, headers=None, json=None):
        captured_requests.append({"url": url, "headers": headers, "body": json})
        req = httpx.Request("POST", url)
        tool_name = json["params"]["name"]
        if tool_name == "datapack_create":
            # Standard application/json MCP reply with structuredContent.result (Meko official shape)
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
                    },
                },
            )
        if tool_name == "memory_add":
            # Streamable HTTP text/event-stream SSE MCP reply
            sse_payload = (
                "event: message\n"
                'data: {"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text","text":"{\\"results\\":[{\\"id\\":\\"m-1\\",\\"event\\":\\"ADD\\"}]}"}]}}\n\n'
            )
            return httpx.Response(
                200,
                request=req,
                headers={"content-type": "text/event-stream"},
                text=sse_payload,
            )
        return httpx.Response(
            200,
            request=req,
            headers={"content-type": "application/json"},
            json={"jsonrpc": "2.0", "id": json["id"], "result": {"content": [{"type": "text", "text": "{}"}]}},
        )

    monkeypatch.setattr(httpx.Client, "post", mock_post)

    client = MekoMCPProtocolClient(mcp_url="https://mcp.mekodata.ai/mcp", api_key="test-token-xyz")
    created = client.datapack_create(name="ops", description="enterprise ops")
    assert created["datapack_id"] == "dp-cloud-123"

    added = client.memory_add(datapack_id="dp-cloud-123", text="Cap refunds at $500", agent_id="billing")
    assert added["results"][0]["event"] == "ADD"

    # Verify official Meko headers and JSON-RPC 2.0 envelope
    assert captured_requests[0]["url"] == "https://mcp.mekodata.ai/mcp"
    assert captured_requests[0]["headers"]["Authorization"] == "Bearer test-token-xyz"
    assert "text/event-stream" in captured_requests[0]["headers"]["Accept"]
    assert captured_requests[0]["body"]["method"] == "tools/call"
    assert captured_requests[0]["body"]["params"]["name"] == "datapack_create"
    assert captured_requests[1]["body"]["params"]["name"] == "memory_add"


def test_local_store_mirrors_to_mcp_when_in_mcp_mode(monkeypatch: pytest.MonkeyPatch):
    called_tools = []

    def mock_call_tool(self, name, arguments):
        called_tools.append((name, arguments))
        if name == "datapack_list":
            return []
        if name == "datapack_create":
            return {"datapack_id": "remote-dp-999", "name": arguments["name"]}
        return {"ok": True}

    monkeypatch.setattr(MekoMCPProtocolClient, "call_tool", mock_call_tool)
    mcp_client = MekoMCPProtocolClient(mcp_url="http://127.0.0.1:7777/mcp", api_key="local-key")
    store = LocalMekoStore(db_path=":memory:", mode="mcp", mcp_client=mcp_client)

    dp = store.ensure_datapack("cloud-sync-pack", "test remote sync")
    assert dp.remote_datapack_id == "remote-dp-999"

    mem = MemoryRecord(memory_id="mem-sync-1", datapack_id=dp.datapack_id, content="Failover to eu-central-1.")
    store.insert_memory(mem)
    store.promote_memory(dp.datapack_id, mem.memory_id)
    store.put_artifact(dp.datapack_id, "trace.json", {"trace_id": "t1"})

    tool_names = [t[0] for t in called_tools]
    assert "datapack_create" in tool_names
    assert "memory_add" in tool_names
    assert "memory_promote" in tool_names
    assert "artifact_put" in tool_names
    store.close()
