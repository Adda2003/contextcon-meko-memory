"""YugabyteDB Meko Client & Storage Backends.

Supports two honest, fully functional runtime modes with identical APIs:
  1. `local` -> Zero-config embedded Meko-compatible Context Engine (SQLite + hybrid search)
  2. `mcp`   -> Live YugabyteDB Meko MCP Server (Streamable HTTP JSON-RPC 2.0 at /mcp)
                Works with Meko Cloud (https://mcp.mekodata.ai/mcp) or local `meko` binary (http://127.0.0.1:7777/mcp)

For distributed YugabyteDB YSQL deployment, apply `schema/yugabytedb_schema.sql`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from mekotrace.embeddings import content_sha256, hybrid_score
from mekotrace.models import (
    AuthorityLevel,
    ConflictSeverity,
    ConflictType,
    ContextGap,
    ContradictionEvent,
    ContradictionStatus,
    Datapack,
    DecisionOutcome,
    DecisionTrace,
    MemoryRecord,
    MemoryType,
    Polarity,
    PolicyCheckRecord,
    PromotionState,
    RetrievedMemoryHit,
    TokenSavingsSummary,
    ToolCallRecord,
    iso_now,
)

MCP_PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_MODES = ("local", "mcp")


def to_meko_conv_id(raw: Optional[str] = None) -> str:
    """Return a valid 32-hex Meko conversation_id (hyphens stripped, deterministic if raw provided)."""
    if raw:
        cleaned = raw.replace("-", "").strip().lower()
        if len(cleaned) == 32 and all(c in "0123456789abcdef" for c in cleaned):
            return cleaned
        return hashlib.md5(raw.encode("utf-8")).hexdigest()
    return uuid.uuid4().hex


class MekoMCPError(RuntimeError):
    """Raised when a remote Meko MCP server returns an RPC, HTTP, or in-band tool error."""


class MekoMCPProtocolClient:
    """Real YugabyteDB Meko Streamable HTTP MCP client (JSON-RPC 2.0 over /mcp).

    Matches the exact upstream `github.com/yugabyte/meko` Go MCP handlers
    (`datapacks.go`, `memories.go`, `conversations.go`, `artifacts.go`, `search.go`):
    - Stateful/stateless Streamable HTTP session lifecycle:
      1. `initialize` (captures optional `Mcp-Session-Id` response header)
      2. `notifications/initialized`
      3. `tools/call` carrying `Mcp-Session-Id` (when present) and `MCP-Protocol-Version`
      4. Automatic single re-initialization on HTTP 400/404 session expiry
    - Strict upstream tool schemas (32-hex `conversation_id`, `text` + JSON-stringified `metadata`
      on `memory_add`, `plan: list[str]` on `conversation_add_message`, no unknown `description`
      on `datapack_create`, real remote UUIDs forwarded on `memory_promote`).
    - Explicit inspection of `result.isError == True` and in-band `{"error": ...}` payloads.
    """

    def __init__(
        self,
        mcp_url: str = "https://mcp.mekodata.ai/mcp",
        api_key: str = "",
        timeout_seconds: float = 15.0,
        default_conversation_id: Optional[str] = None,
    ) -> None:
        self.mcp_url = mcp_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.default_conversation_id = to_meko_conv_id(default_conversation_id or "mekotrace-service-session")
        self._req_id = 0
        self._lock = threading.Lock()
        self._initialized = False
        self.session_id: Optional[str] = None

    def _next_id(self) -> int:
        with self._lock:
            self._req_id += 1
            return self._req_id

    def _headers(self, include_session: bool = True) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": MCP_PROTOCOL_VERSION,
            "X-Meko-Client": "mekotrace",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if include_session and self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers

    def initialize(self, force: bool = False) -> Optional[str]:
        """Perform MCP `initialize` + `notifications/initialized` handshake."""
        with self._lock:
            if self._initialized and not force:
                return self.session_id
            self.session_id = None
            init_payload = {
                "jsonrpc": "2.0",
                "id": self._req_id + 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "MekoTrace", "version": "1.0.0"},
                },
            }
            self._req_id += 1

        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(self.mcp_url, headers=self._headers(include_session=False), json=init_payload)
            resp.raise_for_status()
            sid = resp.headers.get("mcp-session-id") or resp.headers.get("Mcp-Session-Id")
            data = self._parse_mcp_response(resp)
            if "error" in data and isinstance(data["error"], dict):
                raise MekoMCPError(f"Meko MCP initialize error: {data['error']}")

            with self._lock:
                self.session_id = sid
                self._initialized = True

            # Send notifications/initialized (202 Accepted or 200 OK)
            notif_payload = {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}
            n_resp = client.post(self.mcp_url, headers=self._headers(include_session=True), json=notif_payload)
            if n_resp.status_code not in (200, 202, 204):
                n_resp.raise_for_status()

        return self.session_id

    def _post_tool_call(self, name: str, arguments: Dict[str, Any]) -> httpx.Response:
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            return client.post(self.mcp_url, headers=self._headers(include_session=True), json=payload)

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        """Invoke a Meko MCP tool via JSON-RPC 2.0 `tools/call` with session lifecycle & error validation."""
        if not self._initialized:
            self.initialize()

        resp = self._post_tool_call(name, arguments)
        # Auto-reinitialize once on stateful session expiry (HTTP 400 or 404)
        if resp.status_code in (400, 404):
            self.initialize(force=True)
            resp = self._post_tool_call(name, arguments)

        resp.raise_for_status()
        data = self._parse_mcp_response(resp)

        if "error" in data and isinstance(data["error"], dict):
            raise MekoMCPError(f"Meko MCP JSON-RPC error ({name}): {data['error']}")

        result = data.get("result", {})
        if isinstance(result, dict):
            if result.get("isError") is True:
                err_text = ""
                content = result.get("content", [])
                if content and isinstance(content, list):
                    err_text = str(content[0].get("text", ""))
                raise MekoMCPError(f"Meko MCP tool error ({name}): {err_text or result}")

            parsed: Any = None
            structured = result.get("structuredContent", {})
            if isinstance(structured, dict) and "result" in structured:
                raw = structured["result"]
                if isinstance(raw, str):
                    try:
                        parsed = json.loads(raw)
                    except json.JSONDecodeError:
                        if raw.strip().startswith("Error:"):
                            raise MekoMCPError(f"Meko MCP tool error ({name}): {raw}")
                        parsed = {"raw_text": raw}
                else:
                    parsed = raw
            else:
                content = result.get("content", [])
                if content and isinstance(content, list):
                    txt = content[0].get("text", "")
                    if txt:
                        try:
                            parsed = json.loads(txt)
                        except json.JSONDecodeError:
                            if txt.strip().startswith("Error:"):
                                raise MekoMCPError(f"Meko MCP tool error ({name}): {txt}")
                            parsed = {"raw_text": txt}
            if parsed is None:
                parsed = result

            # Check in-band Meko error object: {"error": "<code>", "detail": "<text>"}
            if isinstance(parsed, dict) and parsed.get("error"):
                raise MekoMCPError(
                    f"Meko MCP in-band error ({name}): {parsed.get('error')} - {parsed.get('detail', '')}"
                )
            return parsed

        return result

    @staticmethod
    def _parse_mcp_response(resp: httpx.Response) -> Dict[str, Any]:
        ctype = resp.headers.get("content-type", "")
        if "text/event-stream" in ctype:
            last_obj: Dict[str, Any] = {}
            for line in resp.text.splitlines():
                if line.startswith("data:"):
                    body = line[5:].strip()
                    if body:
                        try:
                            last_obj = json.loads(body)
                        except json.JSONDecodeError:
                            pass
            return last_obj
        if not resp.text.strip():
            return {}
        return resp.json()

    # ---------- Official yugabyte/meko MCP Tool Wrappers ----------
    def datapack_list(
        self,
        query: str = "",
        limit: int = 50,
        conversation_id: Optional[str] = None,
    ) -> Any:
        args: Dict[str, Any] = {
            "limit": limit,
            "conversation_id": to_meko_conv_id(conversation_id or self.default_conversation_id),
        }
        if query:
            args["query"] = query
        return self.call_tool("datapack_list", args)

    def datapack_create(
        self,
        name: str,
        conversation_id: Optional[str] = None,
        folder_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Exact `datapacks.go` contract: `name`, `conversation_id`, optional `folder_id` (NO `description`)."""
        args: Dict[str, Any] = {
            "name": name,
            "conversation_id": to_meko_conv_id(conversation_id or self.default_conversation_id),
        }
        if folder_id:
            args["folder_id"] = folder_id
        return self.call_tool("datapack_create", args)

    def datapack_update(
        self,
        datapack_id: str,
        description: Optional[str] = None,
        name: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        args: Dict[str, Any] = {
            "datapack_id": datapack_id,
            "conversation_id": to_meko_conv_id(conversation_id or self.default_conversation_id),
        }
        if description is not None:
            args["description"] = description
        if name is not None:
            args["name"] = name
        return self.call_tool("datapack_update", args)

    def memory_add(
        self,
        datapack_id: str,
        text: str,
        agent_id: str = "meko_agent",
        conversation_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Exact `memories.go` contract: required `text`, 32-hex `conversation_id`, JSON-stringified `metadata`."""
        args: Dict[str, Any] = {
            "datapack_id": datapack_id,
            "text": text,
            "agent_id": agent_id or "meko_agent",
            "conversation_id": to_meko_conv_id(conversation_id or self.default_conversation_id),
        }
        if metadata:
            args["metadata"] = json.dumps(metadata, sort_keys=True)
        return self.call_tool("memory_add", args)

    def memory_search(
        self,
        datapack_id: str,
        query: str,
        agent_id: str = "meko_agent",
        conversation_id: Optional[str] = None,
        limit: int = 10,
    ) -> Dict[str, Any]:
        return self.call_tool(
            "memory_search",
            {
                "datapack_id": datapack_id,
                "query": query,
                "agent_id": agent_id or "meko_agent",
                "conversation_id": to_meko_conv_id(conversation_id or self.default_conversation_id),
                "limit": limit,
            },
        )

    def memory_promote(
        self,
        datapack_id: str,
        memory_ids: List[str],
        agent_id: str = "meko_agent",
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Exact `memories.go` contract: `datapack_id`, `memory_ids` (remote Meko UUIDs), `agent_id`, `conversation_id`."""
        return self.call_tool(
            "memory_promote",
            {
                "datapack_id": datapack_id,
                "memory_ids": memory_ids,
                "agent_id": agent_id or "meko_agent",
                "conversation_id": to_meko_conv_id(conversation_id or self.default_conversation_id),
            },
        )

    def context_search(
        self,
        datapack_id: str,
        query: str,
        agent_id: str = "meko_agent",
        conversation_id: Optional[str] = None,
        limit: int = 10,
        force_source: str = "auto",
    ) -> Dict[str, Any]:
        return self.call_tool(
            "context_search",
            {
                "datapack_id": datapack_id,
                "query": query,
                "agent_id": agent_id or "meko_agent",
                "conversation_id": to_meko_conv_id(conversation_id or self.default_conversation_id),
                "limit": limit,
                "force_source": force_source,
            },
        )

    def conversation_create(
        self,
        datapack_id: str,
        agent_id: str,
        title: str,
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        args: Dict[str, Any] = {
            "datapack_id": datapack_id,
            "agent_id": agent_id or "meko_agent",
            "title": title,
        }
        if session_id:
            args["session_id"] = session_id
        if metadata:
            args["metadata"] = json.dumps(metadata, sort_keys=True)
        return self.call_tool("conversation_create", args)

    def conversation_add_message(
        self,
        datapack_id: str,
        conversation_id: str,
        agent_id: str,
        input_text: str,
        output_text: str,
        reasoning: str = "",
        plan: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Exact `conversations.go` contract: `plan` MUST be `List[str]`, `metadata` JSON string."""
        args: Dict[str, Any] = {
            "datapack_id": datapack_id,
            "conversation_id": to_meko_conv_id(conversation_id),
            "agent_id": agent_id or "meko_agent",
            "input": input_text,
            "output": output_text,
            "reasoning": reasoning,
            "plan": list(plan) if plan is not None else [],
        }
        if metadata:
            args["metadata"] = json.dumps(metadata, sort_keys=True)
        return self.call_tool("conversation_add_message", args)

    def artifact_put(
        self,
        datapack_id: str,
        filename: str,
        content_bytes: bytes,
        content_type: str = "application/json",
        agent_id: str = "meko_agent",
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.call_tool(
            "artifact_put",
            {
                "datapack_id": datapack_id,
                "filename": filename,
                "content_type": content_type,
                "content_base64": base64.b64encode(content_bytes).decode("ascii"),
                "agent_id": agent_id or "meko_agent",
                "conversation_id": to_meko_conv_id(conversation_id or self.default_conversation_id),
            },
        )

    def artifact_get(
        self,
        datapack_id: str,
        content_hash: str,
        agent_id: str = "meko_agent",
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.call_tool(
            "artifact_get",
            {
                "datapack_id": datapack_id,
                "content_hash": content_hash,
                "agent_id": agent_id or "meko_agent",
                "conversation_id": to_meko_conv_id(conversation_id or self.default_conversation_id),
            },
        )


class LocalMekoStore:
    """Embedded Meko-compatible Context Engine backed by SQLite (`local` mode)
    or synchronized temporal/firewall overlay backed by live Meko MCP (`mcp` mode).
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        mode: str = "local",
        mcp_client: Optional[MekoMCPProtocolClient] = None,
    ) -> None:
        if mode not in SUPPORTED_MODES:
            raise ValueError(
                f"Unsupported MEKO_MODE='{mode}'. Supported runtime modes: {SUPPORTED_MODES}. "
                "For YugabyteDB YSQL deployment, apply schema/yugabytedb_schema.sql."
            )
        self.db_path = db_path
        self.mode = mode
        self.mcp_client = mcp_client
        self._lock = threading.RLock()

        # Live remote MCP sync telemetry (never silently swallow errors)
        self.remote_synced_count: int = 0
        self.remote_error_count: int = 0
        self.last_sync_error: Optional[str] = None
        self.remote_connected: bool = False

        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_sync_telemetry(self) -> Dict[str, Any]:
        return {
            "remote_connected": self.remote_connected if self.mode == "mcp" else False,
            "remote_synced_count": self.remote_synced_count,
            "remote_error_count": self.remote_error_count,
            "last_sync_error": self.last_sync_error,
            "mcp_session_id": self.mcp_client.session_id if self.mcp_client else None,
        }

    def _record_remote_ok(self) -> None:
        with self._lock:
            self.remote_synced_count += 1
            self.remote_connected = True

    def _record_remote_err(self, op: str, exc: Exception) -> None:
        with self._lock:
            self.remote_error_count += 1
            self.last_sync_error = f"{op}: {exc}"

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA foreign_keys=ON;

                CREATE TABLE IF NOT EXISTS datapacks (
                    datapack_id TEXT PRIMARY KEY,
                    datapack_name TEXT NOT NULL UNIQUE,
                    description TEXT NOT NULL DEFAULT '',
                    backend_mode TEXT NOT NULL DEFAULT 'local',
                    remote_datapack_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS memories (
                    memory_id TEXT PRIMARY KEY,
                    datapack_id TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    entity_key TEXT NOT NULL DEFAULT '',
                    attribute TEXT NOT NULL DEFAULT '',
                    value_repr TEXT NOT NULL DEFAULT '',
                    polarity TEXT NOT NULL DEFAULT 'neutral',
                    numeric_value REAL,
                    numeric_unit TEXT NOT NULL DEFAULT '',
                    authority_level TEXT NOT NULL DEFAULT 'agent_learning',
                    promotion_state TEXT NOT NULL DEFAULT 'learning',
                    agent_id TEXT NOT NULL DEFAULT 'meko_agent',
                    conversation_id TEXT NOT NULL DEFAULT '',
                    valid_from TEXT NOT NULL,
                    valid_to TEXT,
                    superseded_by TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    content_hash TEXT NOT NULL,
                    remote_memory_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_mem_dp_active ON memories(datapack_id, valid_to);
                CREATE INDEX IF NOT EXISTS idx_mem_entity ON memories(datapack_id, entity_key, attribute);

                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    datapack_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    title TEXT NOT NULL DEFAULT '',
                    remote_conversation_id TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS conversation_turns (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    datapack_id TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    input_text TEXT NOT NULL,
                    output_text TEXT NOT NULL,
                    reasoning TEXT NOT NULL DEFAULT '',
                    plan TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS decision_traces (
                    trace_id TEXT PRIMARY KEY,
                    parent_trace_id TEXT,
                    datapack_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL DEFAULT '',
                    agent_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    trigger_context TEXT NOT NULL,
                    proposed_action TEXT NOT NULL,
                    retrieved_memories_json TEXT NOT NULL DEFAULT '[]',
                    reasoning_steps_json TEXT NOT NULL DEFAULT '[]',
                    plan TEXT NOT NULL DEFAULT '',
                    tool_calls_json TEXT NOT NULL DEFAULT '[]',
                    rejected_alternatives_json TEXT NOT NULL DEFAULT '[]',
                    policy_checks_json TEXT NOT NULL DEFAULT '[]',
                    contradiction_ids_json TEXT NOT NULL DEFAULT '[]',
                    outcome TEXT NOT NULL,
                    outcome_reason TEXT NOT NULL DEFAULT '',
                    artifact_hash TEXT NOT NULL DEFAULT '',
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    tokens_sent INTEGER NOT NULL DEFAULT 0,
                    tokens_saved INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_trace_dp ON decision_traces(datapack_id, created_at);
                CREATE INDEX IF NOT EXISTS idx_trace_parent ON decision_traces(parent_trace_id);

                CREATE TABLE IF NOT EXISTS contradictions (
                    contradiction_id TEXT PRIMARY KEY,
                    datapack_id TEXT NOT NULL,
                    conflict_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    existing_memory_id TEXT NOT NULL,
                    existing_content TEXT NOT NULL DEFAULT '',
                    existing_authority TEXT NOT NULL DEFAULT 'agent_learning',
                    incoming_memory_id TEXT,
                    incoming_content TEXT NOT NULL DEFAULT '',
                    incoming_authority TEXT NOT NULL DEFAULT 'agent_learning',
                    trace_id TEXT,
                    entity_key TEXT NOT NULL DEFAULT '',
                    attribute TEXT NOT NULL DEFAULT '',
                    explanation TEXT NOT NULL,
                    detection_source TEXT NOT NULL DEFAULT 'deterministic',
                    confidence REAL NOT NULL DEFAULT 1.0,
                    status TEXT NOT NULL DEFAULT 'open',
                    resolution_strategy TEXT NOT NULL DEFAULT '',
                    resolved_by TEXT NOT NULL DEFAULT '',
                    resolution_note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_contra_dp ON contradictions(datapack_id, status);

                CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    datapack_id TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL DEFAULT 'application/json',
                    size_bytes INTEGER NOT NULL,
                    content_base64 TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(datapack_id, content_hash)
                );

                CREATE TABLE IF NOT EXISTS call_log (
                    call_id TEXT PRIMARY KEY,
                    datapack_id TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    agent_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL DEFAULT '',
                    ok INTEGER NOT NULL DEFAULT 1,
                    error_code TEXT NOT NULL DEFAULT '',
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    memory_n INTEGER NOT NULL DEFAULT 0,
                    kb_n INTEGER NOT NULL DEFAULT 0,
                    conversation_n INTEGER NOT NULL DEFAULT 0,
                    score_high INTEGER NOT NULL DEFAULT 0,
                    score_mid INTEGER NOT NULL DEFAULT 0,
                    score_low INTEGER NOT NULL DEFAULT 0,
                    tokens_sent INTEGER NOT NULL DEFAULT 0,
                    tokens_saved INTEGER NOT NULL DEFAULT 0,
                    tokens_if_raw INTEGER NOT NULL DEFAULT 0,
                    steps_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS context_gaps (
                    gap_id TEXT PRIMARY KEY,
                    datapack_id TEXT NOT NULL,
                    query_key TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    quality TEXT NOT NULL,
                    tool TEXT NOT NULL,
                    top_score REAL NOT NULL DEFAULT 0.0,
                    ask_count INTEGER NOT NULL DEFAULT 1,
                    state TEXT NOT NULL DEFAULT 'open',
                    taught_memory_id TEXT,
                    last_at TEXT NOT NULL,
                    UNIQUE(datapack_id, query_key)
                );
                """
            )
            # Safe migration for existing local DB files created before remote_* columns
            mem_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(memories)").fetchall()}
            if "remote_memory_id" not in mem_cols:
                self._conn.execute("ALTER TABLE memories ADD COLUMN remote_memory_id TEXT")
            conv_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(conversations)").fetchall()}
            if "remote_conversation_id" not in conv_cols:
                self._conn.execute("ALTER TABLE conversations ADD COLUMN remote_conversation_id TEXT")
            contra_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(contradictions)").fetchall()}
            if "detection_source" not in contra_cols:
                self._conn.execute(
                    "ALTER TABLE contradictions ADD COLUMN detection_source TEXT NOT NULL DEFAULT 'deterministic'"
                )
            if "confidence" not in contra_cols:
                self._conn.execute("ALTER TABLE contradictions ADD COLUMN confidence REAL NOT NULL DEFAULT 1.0")
            self._conn.commit()

    # ---------- Datapacks ----------
    def _resolve_or_create_remote_datapack(self, name: str, description: str = "") -> Optional[str]:
        if self.mode != "mcp" or not self.mcp_client:
            return None
        remote_id: Optional[str] = None
        try:
            existing = self.mcp_client.datapack_list(query=name, limit=20)
            self._record_remote_ok()
            if isinstance(existing, list):
                for item in existing:
                    if item.get("datapack_name") == name:
                        remote_id = item.get("datapack_id")
                        break
            if not remote_id:
                created = self.mcp_client.datapack_create(name=name)
                self._record_remote_ok()
                remote_id = created.get("datapack_id")
                if remote_id and description:
                    self.mcp_client.datapack_update(datapack_id=remote_id, description=description)
                    self._record_remote_ok()
        except Exception as exc:
            self._record_remote_err("ensure_datapack", exc)
            remote_id = None
        return remote_id

    def ensure_datapack(self, name: str, description: str = "") -> Datapack:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM datapacks WHERE datapack_name = ? OR datapack_id = ?", (name, name)
            ).fetchone()
            if row:
                dp = self._row_to_datapack(row)
                # Backfill remote_datapack_id when switching an existing local SQLite DB to `mcp` mode
                if self.mode == "mcp" and self.mcp_client and not dp.remote_datapack_id:
                    remote_id = self._resolve_or_create_remote_datapack(
                        name=dp.datapack_name,
                        description=dp.description or description,
                    )
                    if remote_id:
                        now = iso_now()
                        self._conn.execute(
                            """
                            UPDATE datapacks
                            SET remote_datapack_id = ?, backend_mode = 'mcp', updated_at = ?
                            WHERE datapack_id = ?
                            """,
                            (remote_id, now, dp.datapack_id),
                        )
                        self._conn.commit()
                        dp.remote_datapack_id = remote_id
                        dp.backend_mode = "mcp"
                        dp.updated_at = now
                return dp

            dp_id = str(uuid.uuid4())
            remote_id = self._resolve_or_create_remote_datapack(name=name, description=description)

            now = iso_now()
            self._conn.execute(
                """
                INSERT INTO datapacks (datapack_id, datapack_name, description, backend_mode, remote_datapack_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (dp_id, name, description, self.mode, remote_id, now, now),
            )
            self._conn.commit()
            return Datapack(
                datapack_id=dp_id,
                datapack_name=name,
                description=description,
                backend_mode=self.mode,
                remote_datapack_id=remote_id,
                created_at=now,
                updated_at=now,
            )

    def list_datapacks(self) -> List[Datapack]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM datapacks ORDER BY created_at DESC").fetchall()
            return [self._row_to_datapack(r) for r in rows]

    def get_datapack(self, datapack_id_or_name: str) -> Optional[Datapack]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM datapacks WHERE datapack_id = ? OR datapack_name = ?",
                (datapack_id_or_name, datapack_id_or_name),
            ).fetchone()
            return self._row_to_datapack(row) if row else None

    @staticmethod
    def _row_to_datapack(row: sqlite3.Row) -> Datapack:
        return Datapack(
            datapack_id=row["datapack_id"],
            datapack_name=row["datapack_name"],
            description=row["description"],
            backend_mode=row["backend_mode"],
            remote_datapack_id=row["remote_datapack_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ---------- Memories ----------
    def sync_memory_to_remote(self, mem: MemoryRecord) -> Optional[str]:
        """Mirror an active (non-quarantined) memory to live Meko MCP and store its remote UUID."""
        dp = self.get_datapack(mem.datapack_id)
        if self.mode != "mcp" or not self.mcp_client or not dp or not dp.remote_datapack_id:
            return mem.remote_memory_id
        try:
            reply = self.mcp_client.memory_add(
                datapack_id=dp.remote_datapack_id,
                text=mem.content,
                agent_id=mem.agent_id,
                conversation_id=mem.conversation_id or None,
                metadata={
                    **mem.metadata,
                    "mekotrace_id": mem.memory_id,
                    "memory_type": mem.memory_type.value,
                    "authority_level": mem.authority_level.value,
                    "entity_key": mem.entity_key,
                    "attribute": mem.attribute,
                    "valid_from": mem.valid_from,
                },
            )
            self._record_remote_ok()
            if isinstance(reply, dict):
                results = reply.get("results", [])
                if isinstance(results, list) and results and isinstance(results[0], dict):
                    mem.remote_memory_id = results[0].get("id")
                elif reply.get("id"):
                    mem.remote_memory_id = reply.get("id")
            if mem.remote_memory_id:
                with self._lock:
                    self._conn.execute(
                        "UPDATE memories SET remote_memory_id = ?, updated_at = ? WHERE memory_id = ?",
                        (mem.remote_memory_id, iso_now(), mem.memory_id),
                    )
                    self._conn.commit()
        except Exception as exc:
            self._record_remote_err("memory_add", exc)
        return mem.remote_memory_id

    def insert_memory(self, mem: MemoryRecord) -> MemoryRecord:
        t0 = time.perf_counter()
        if not mem.content_hash:
            mem.content_hash = content_sha256(mem.content)

        # Mirror ONLY accepted, non-quarantined memories to live Meko MCP server
        if mem.valid_to is None and not mem.metadata.get("firewall_quarantined"):
            self.sync_memory_to_remote(mem)

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memories (
                    memory_id, datapack_id, memory_type, content, entity_key, attribute,
                    value_repr, polarity, numeric_value, numeric_unit, authority_level,
                    promotion_state, agent_id, conversation_id, valid_from, valid_to,
                    superseded_by, metadata_json, content_hash, remote_memory_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mem.memory_id,
                    mem.datapack_id,
                    mem.memory_type.value,
                    mem.content,
                    mem.entity_key,
                    mem.attribute,
                    mem.value_repr,
                    mem.polarity.value,
                    mem.numeric_value,
                    mem.numeric_unit,
                    mem.authority_level.value,
                    mem.promotion_state.value,
                    mem.agent_id,
                    mem.conversation_id,
                    mem.valid_from,
                    mem.valid_to,
                    mem.superseded_by,
                    json.dumps(mem.metadata),
                    mem.content_hash,
                    mem.remote_memory_id,
                    mem.created_at,
                    mem.updated_at,
                ),
            )
            self._conn.commit()

        self._record_call(
            datapack_id=mem.datapack_id,
            tool="memory_add",
            agent_id=mem.agent_id,
            conversation_id=mem.conversation_id,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            memory_n=1,
            steps=[{"step": "memory_add", "ms": round((time.perf_counter() - t0) * 1000.0, 2), "n": 1, "ids": [mem.memory_id]}],
        )
        return mem

    def supersede_memory(self, old_memory_id: str, new_memory_id: str, valid_to: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE memories
                SET valid_to = ?, superseded_by = ?, updated_at = ?
                WHERE memory_id = ?
                """,
                (valid_to, new_memory_id, iso_now(), old_memory_id),
            )
            self._conn.commit()

    def promote_memory(self, datapack_id: str, memory_id: str) -> Optional[MemoryRecord]:
        t0 = time.perf_counter()
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM memories WHERE datapack_id = ? AND memory_id = ?",
                (datapack_id, memory_id),
            ).fetchone()
            if not row:
                return None
            mem = self._row_to_memory(row)
            new_auth = (
                mem.authority_level
                if mem.authority_level in (AuthorityLevel.COMPLIANCE_POLICY, AuthorityLevel.HUMAN_OVERRIDE)
                else AuthorityLevel.VERIFIED_PROMOTED
            )
            now = iso_now()
            self._conn.execute(
                """
                UPDATE memories
                SET promotion_state = ?, authority_level = ?, updated_at = ?
                WHERE memory_id = ?
                """,
                (PromotionState.PROMOTED.value, new_auth.value, now, memory_id),
            )
            self._conn.commit()
            mem.promotion_state = PromotionState.PROMOTED
            mem.authority_level = new_auth
            mem.updated_at = now

        dp = self.get_datapack(datapack_id)
        if self.mode == "mcp" and self.mcp_client and dp and dp.remote_datapack_id:
            target_remote_id = mem.remote_memory_id
            if target_remote_id:
                try:
                    self.mcp_client.memory_promote(
                        datapack_id=dp.remote_datapack_id,
                        memory_ids=[target_remote_id],
                        agent_id=mem.agent_id,
                        conversation_id=mem.conversation_id or None,
                    )
                    self._record_remote_ok()
                except Exception as exc:
                    self._record_remote_err("memory_promote", exc)
            else:
                self._record_remote_err(
                    "memory_promote",
                    ValueError(f"Local memory {memory_id} has no remote_memory_id synced from Meko."),
                )

        self._record_call(
            datapack_id=datapack_id,
            tool="memory_promote",
            agent_id=mem.agent_id,
            conversation_id=mem.conversation_id,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            kb_n=1,
            steps=[{"step": "memory_promote", "ms": round((time.perf_counter() - t0) * 1000.0, 2), "n": 1, "ids": [memory_id]}],
        )
        return mem

    def get_memory(self, memory_id: str) -> Optional[MemoryRecord]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM memories WHERE memory_id = ?", (memory_id,)).fetchone()
            return self._row_to_memory(row) if row else None

    def list_memories(
        self,
        datapack_id: str,
        active_only: bool = False,
        memory_type: Optional[MemoryType] = None,
        promotion_state: Optional[PromotionState] = None,
        as_of: Optional[str] = None,
    ) -> List[MemoryRecord]:
        clauses = ["datapack_id = ?"]
        params: List[Any] = [datapack_id]

        if as_of:
            clauses.append("valid_from <= ?")
            params.append(as_of)
            clauses.append("(valid_to IS NULL OR valid_to > ?)")
            params.append(as_of)
        elif active_only:
            clauses.append("valid_to IS NULL")
            clauses.append("superseded_by IS NULL")

        if memory_type:
            clauses.append("memory_type = ?")
            params.append(memory_type.value)
        if promotion_state:
            clauses.append("promotion_state = ?")
            params.append(promotion_state.value)

        sql = f"SELECT * FROM memories WHERE {' AND '.join(clauses)} ORDER BY valid_from DESC, created_at DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_memory(r) for r in rows]

    def context_search(
        self,
        datapack_id: str,
        query: str,
        agent_id: str = "meko_agent",
        conversation_id: str = "",
        limit: int = 5,
        as_of: Optional[str] = None,
        include_superseded: bool = False,
        query_entity: str = "",
        query_attribute: str = "",
        min_score: float = 0.15,
    ) -> Tuple[List[RetrievedMemoryHit], TokenSavingsSummary]:
        """Hybrid context_search across active memories & promoted collective KB.

        In `mcp` mode, also queries the live Meko MCP server's `context_search` and merges
        any remote collective/memory hits not already in the local temporal overlay.
        """
        t0 = time.perf_counter()
        if as_of:
            candidates = self.list_memories(datapack_id, as_of=as_of)
        else:
            candidates = self.list_memories(datapack_id, active_only=not include_superseded)

        scored: List[RetrievedMemoryHit] = []
        seen_hashes: set[str] = set()
        for mem in candidates:
            auth_bonus = {
                AuthorityLevel.HUMAN_OVERRIDE: 0.06,
                AuthorityLevel.COMPLIANCE_POLICY: 0.05,
                AuthorityLevel.VERIFIED_PROMOTED: 0.03,
                AuthorityLevel.AGENT_LEARNING: 0.0,
            }[mem.authority_level]
            h_score, raw_cos = hybrid_score(
                query=query,
                doc_text=mem.content,
                doc_entity=mem.entity_key,
                doc_attribute=mem.attribute,
                query_entity=query_entity,
                query_attribute=query_attribute,
                authority_bonus=auth_bonus,
            )
            if h_score >= min_score:
                source = "knowledge_base" if mem.promotion_state == PromotionState.PROMOTED else "memory"
                seen_hashes.add(mem.content_hash)
                scored.append(
                    RetrievedMemoryHit(
                        memory_id=mem.memory_id,
                        content=mem.content,
                        memory_type=mem.memory_type,
                        authority_level=mem.authority_level,
                        promotion_state=mem.promotion_state,
                        score=h_score,
                        raw_similarity_score=raw_cos,
                        source=source,
                        valid_from=mem.valid_from,
                        valid_to=mem.valid_to,
                        entity_key=mem.entity_key,
                        attribute=mem.attribute,
                    )
                )

        # In live `mcp` mode, query remote Meko `context_search` and merge any remote-only hits
        dp = self.get_datapack(datapack_id)
        if not as_of and self.mode == "mcp" and self.mcp_client and dp and dp.remote_datapack_id:
            try:
                remote_res = self.mcp_client.context_search(
                    datapack_id=dp.remote_datapack_id,
                    query=query,
                    agent_id=agent_id,
                    conversation_id=conversation_id or None,
                    limit=limit,
                )
                self._record_remote_ok()
                results_obj = remote_res.get("results", {}) if isinstance(remote_res, dict) else {}
                for bucket_name, source_label in (("memory", "memory"), ("knowledge_base", "knowledge_base")):
                    items = results_obj.get(bucket_name) or []
                    if not isinstance(items, list):
                        continue
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        txt = item.get("memory") or item.get("chunk_text") or item.get("text") or ""
                        if not txt:
                            continue
                        h = content_sha256(txt)
                        if h in seen_hashes:
                            continue
                        seen_hashes.add(h)
                        r_score = float(item.get("score") or (1.0 - float(item.get("distance", 0.4))))
                        scored.append(
                            RetrievedMemoryHit(
                                memory_id=str(item.get("id") or uuid.uuid4()),
                                content=txt,
                                memory_type=MemoryType.SEMANTIC,
                                authority_level=(
                                    AuthorityLevel.VERIFIED_PROMOTED
                                    if source_label == "knowledge_base"
                                    else AuthorityLevel.AGENT_LEARNING
                                ),
                                promotion_state=(
                                    PromotionState.PROMOTED
                                    if source_label == "knowledge_base"
                                    else PromotionState.LEARNING
                                ),
                                score=round(max(0.0, min(1.0, r_score)), 4),
                                raw_similarity_score=round(float(item.get("raw_similarity_score") or r_score), 4),
                                source=source_label,
                            )
                        )
            except Exception as exc:
                self._record_remote_err("context_search", exc)

        scored.sort(key=lambda h: (h.score, h.raw_similarity_score), reverse=True)
        top_hits = scored[:limit]

        # Meko official token savings formula (src/meko/docs/api.md)
        kb_hits = sum(1 for h in top_hits if h.source == "knowledge_base")
        mem_hits = sum(1 for h in top_hits if h.source == "memory")
        total_kb = sum(1 for m in candidates if m.promotion_state == PromotionState.PROMOTED)
        total_mem = len(candidates) - total_kb

        tokens_sent = kb_hits * 1000 + mem_hits * 200
        baseline = max(10000, total_kb * 1000 + total_mem * 200)
        tokens_saved = max(0, baseline - tokens_sent)
        saved_pct = round((tokens_saved / baseline) * 100.0, 2) if baseline > 0 else 0.0
        savings = TokenSavingsSummary(
            tokens_sent=tokens_sent,
            tokens_saved=tokens_saved,
            tokens_if_raw=baseline,
            saved_pct=saved_pct,
        )

        high_n = sum(1 for h in top_hits if h.score >= 0.75)
        mid_n = sum(1 for h in top_hits if 0.5 <= h.score < 0.75)
        low_n = sum(1 for h in top_hits if h.score < 0.5)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        self._record_call(
            datapack_id=datapack_id,
            tool="context_search",
            agent_id=agent_id,
            conversation_id=conversation_id,
            latency_ms=latency_ms,
            memory_n=mem_hits,
            kb_n=kb_hits,
            score_high=high_n,
            score_mid=mid_n,
            score_low=low_n,
            tokens_sent=tokens_sent,
            tokens_saved=tokens_saved,
            tokens_if_raw=baseline,
            steps=[
                {
                    "step": "hybrid_context_search",
                    "ms": round(latency_ms, 2),
                    "n": len(top_hits),
                    "ids": [h.memory_id for h in top_hits],
                }
            ],
        )

        if not as_of and agent_id != "meko_web_ui":
            top_score = top_hits[0].score if top_hits else 0.0
            if not top_hits:
                self._record_context_gap(datapack_id, query, "empty", "context_search", 0.0)
            elif kb_hits == 0 and top_score < 0.75:
                self._record_context_gap(datapack_id, query, "weak", "context_search", top_score)

        return top_hits, savings

    @staticmethod
    def _row_to_memory(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            memory_id=row["memory_id"],
            datapack_id=row["datapack_id"],
            memory_type=MemoryType(row["memory_type"]),
            content=row["content"],
            entity_key=row["entity_key"],
            attribute=row["attribute"],
            value_repr=row["value_repr"],
            polarity=Polarity(row["polarity"]),
            numeric_value=row["numeric_value"],
            numeric_unit=row["numeric_unit"],
            authority_level=AuthorityLevel(row["authority_level"]),
            promotion_state=PromotionState(row["promotion_state"]),
            agent_id=row["agent_id"],
            conversation_id=row["conversation_id"],
            valid_from=row["valid_from"],
            valid_to=row["valid_to"],
            superseded_by=row["superseded_by"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            content_hash=row["content_hash"],
            remote_memory_id=row["remote_memory_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ---------- Conversations & Turn-Attributed Decision Traces ----------
    def ensure_conversation(
        self,
        datapack_id: str,
        agent_id: str,
        title: str,
        conversation_id: Optional[str] = None,
    ) -> str:
        cid = to_meko_conv_id(conversation_id) if conversation_id else uuid.uuid4().hex
        with self._lock:
            row = self._conn.execute(
                "SELECT conversation_id, remote_conversation_id FROM conversations WHERE conversation_id = ?", (cid,)
            ).fetchone()
            if row:
                return cid

            remote_cid: Optional[str] = None
            dp = self.get_datapack(datapack_id)
            if self.mode == "mcp" and self.mcp_client and dp and dp.remote_datapack_id:
                try:
                    created = self.mcp_client.conversation_create(
                        datapack_id=dp.remote_datapack_id,
                        agent_id=agent_id,
                        title=title,
                        session_id=cid,
                    )
                    self._record_remote_ok()
                    if isinstance(created, dict):
                        remote_cid = created.get("id") or created.get("conversation_id")
                except Exception as exc:
                    self._record_remote_err("conversation_create", exc)

            now = iso_now()
            self._conn.execute(
                """
                INSERT INTO conversations (
                    conversation_id, datapack_id, agent_id, title, remote_conversation_id, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, '{}', ?, ?)
                """,
                (cid, datapack_id, agent_id, title, remote_cid, now, now),
            )
            self._conn.commit()
        return cid

    def _get_remote_conversation_id(self, conversation_id: str) -> Optional[str]:
        with self._lock:
            row = self._conn.execute(
                "SELECT remote_conversation_id FROM conversations WHERE conversation_id = ?", (conversation_id,)
            ).fetchone()
            return row["remote_conversation_id"] if row else None

    def add_conversation_turn(
        self,
        datapack_id: str,
        conversation_id: str,
        agent_id: str,
        input_text: str,
        output_text: str,
        reasoning: str = "",
        plan: Optional[List[str]] = None,
    ) -> str:
        msg_id = str(uuid.uuid4())
        now = iso_now()
        plan_list = list(plan) if isinstance(plan, list) else ([plan] if plan else [])
        plan_str = "\n".join(plan_list)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO conversation_turns (
                    message_id, conversation_id, datapack_id, agent_id, input_text, output_text, reasoning, plan, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (msg_id, conversation_id, datapack_id, agent_id, input_text, output_text, reasoning, plan_str, now),
            )
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?", (now, conversation_id)
            )
            self._conn.commit()

        dp = self.get_datapack(datapack_id)
        if self.mode == "mcp" and self.mcp_client and dp and dp.remote_datapack_id:
            remote_cid = self._get_remote_conversation_id(conversation_id)
            if remote_cid:
                try:
                    self.mcp_client.conversation_add_message(
                        datapack_id=dp.remote_datapack_id,
                        conversation_id=remote_cid,
                        agent_id=agent_id,
                        input_text=input_text,
                        output_text=output_text,
                        reasoning=reasoning,
                        plan=plan_list,
                    )
                    self._record_remote_ok()
                except Exception as exc:
                    self._record_remote_err("conversation_add_message", exc)
            else:
                self._record_remote_err(
                    "conversation_add_message",
                    ValueError(f"Conversation {conversation_id} has no remote_conversation_id."),
                )
        return msg_id

    # ---------- Decision Traces ----------
    def insert_decision_trace(self, trace: DecisionTrace) -> DecisionTrace:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO decision_traces (
                    trace_id, parent_trace_id, datapack_id, conversation_id, agent_id,
                    action_type, trigger_context, proposed_action, retrieved_memories_json,
                    reasoning_steps_json, plan, tool_calls_json, rejected_alternatives_json,
                    policy_checks_json, contradiction_ids_json, outcome, outcome_reason,
                    artifact_hash, latency_ms, tokens_sent, tokens_saved, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.trace_id,
                    trace.parent_trace_id,
                    trace.datapack_id,
                    trace.conversation_id,
                    trace.agent_id,
                    trace.action_type,
                    trace.trigger_context,
                    trace.proposed_action,
                    json.dumps([m.model_dump() for m in trace.retrieved_memories]),
                    json.dumps(trace.reasoning_steps),
                    trace.plan,
                    json.dumps([t.model_dump() for t in trace.tool_calls]),
                    json.dumps(trace.rejected_alternatives),
                    json.dumps([p.model_dump() for p in trace.policy_checks]),
                    json.dumps(trace.contradiction_ids),
                    trace.outcome.value,
                    trace.outcome_reason,
                    trace.artifact_hash,
                    trace.latency_ms,
                    trace.tokens_sent,
                    trace.tokens_saved,
                    trace.created_at,
                ),
            )
            self._conn.commit()
        return trace

    def get_decision_trace(self, trace_id: str) -> Optional[DecisionTrace]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM decision_traces WHERE trace_id = ?", (trace_id,)).fetchone()
            if not row:
                return None
            trace = self._row_to_trace(row)
            trace.contradictions = self.get_contradictions_by_ids(trace.contradiction_ids)
            return trace

    def list_decision_traces(self, datapack_id: str, limit: int = 100) -> List[DecisionTrace]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM decision_traces WHERE datapack_id = ? ORDER BY created_at DESC LIMIT ?",
                (datapack_id, limit),
            ).fetchall()
            out: List[DecisionTrace] = []
            for r in rows:
                t = self._row_to_trace(r)
                t.contradictions = self.get_contradictions_by_ids(t.contradiction_ids)
                out.append(t)
            return out

    def get_child_traces(self, parent_trace_id: str) -> List[DecisionTrace]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM decision_traces WHERE parent_trace_id = ? ORDER BY created_at ASC",
                (parent_trace_id,),
            ).fetchall()
            return [self._row_to_trace(r) for r in rows]

    @staticmethod
    def _row_to_trace(row: sqlite3.Row) -> DecisionTrace:
        return DecisionTrace(
            trace_id=row["trace_id"],
            parent_trace_id=row["parent_trace_id"],
            datapack_id=row["datapack_id"],
            conversation_id=row["conversation_id"],
            agent_id=row["agent_id"],
            action_type=row["action_type"],
            trigger_context=row["trigger_context"],
            proposed_action=row["proposed_action"],
            retrieved_memories=[RetrievedMemoryHit(**m) for m in json.loads(row["retrieved_memories_json"] or "[]")],
            reasoning_steps=json.loads(row["reasoning_steps_json"] or "[]"),
            plan=row["plan"],
            tool_calls=[ToolCallRecord(**t) for t in json.loads(row["tool_calls_json"] or "[]")],
            rejected_alternatives=json.loads(row["rejected_alternatives_json"] or "[]"),
            policy_checks=[PolicyCheckRecord(**p) for p in json.loads(row["policy_checks_json"] or "[]")],
            contradiction_ids=json.loads(row["contradiction_ids_json"] or "[]"),
            outcome=DecisionOutcome(row["outcome"]),
            outcome_reason=row["outcome_reason"],
            artifact_hash=row["artifact_hash"],
            latency_ms=row["latency_ms"],
            tokens_sent=row["tokens_sent"],
            tokens_saved=row["tokens_saved"],
            created_at=row["created_at"],
        )

    # ---------- Contradictions ----------
    def insert_contradiction(self, event: ContradictionEvent) -> ContradictionEvent:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO contradictions (
                    contradiction_id, datapack_id, conflict_type, severity, existing_memory_id,
                    existing_content, existing_authority, incoming_memory_id, incoming_content,
                    incoming_authority, trace_id, entity_key, attribute, explanation, detection_source,
                    confidence, status, resolution_strategy, resolved_by, resolution_note, created_at, resolved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.contradiction_id,
                    event.datapack_id,
                    event.conflict_type.value,
                    event.severity.value,
                    event.existing_memory_id,
                    event.existing_content,
                    event.existing_authority.value,
                    event.incoming_memory_id,
                    event.incoming_content,
                    event.incoming_authority.value,
                    event.trace_id,
                    event.entity_key,
                    event.attribute,
                    event.explanation,
                    event.detection_source,
                    event.confidence,
                    event.status.value,
                    event.resolution_strategy,
                    event.resolved_by,
                    event.resolution_note,
                    event.created_at,
                    event.resolved_at,
                ),
            )
            self._conn.commit()
        return event

    def update_contradiction_status(
        self,
        contradiction_id: str,
        status: ContradictionStatus,
        resolved_by: str,
        resolution_note: str,
        resolution_strategy: str = "human_override",
    ) -> Optional[ContradictionEvent]:
        now = iso_now()
        with self._lock:
            self._conn.execute(
                """
                UPDATE contradictions
                SET status = ?, resolved_by = ?, resolution_note = ?, resolution_strategy = ?, resolved_at = ?
                WHERE contradiction_id = ?
                """,
                (status.value, resolved_by, resolution_note, resolution_strategy, now, contradiction_id),
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM contradictions WHERE contradiction_id = ?", (contradiction_id,)
            ).fetchone()
            return self._row_to_contradiction(row) if row else None

    def get_contradictions_by_ids(self, ids: List[str]) -> List[ContradictionEvent]:
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM contradictions WHERE contradiction_id IN ({placeholders})", ids
            ).fetchall()
            return [self._row_to_contradiction(r) for r in rows]

    def list_contradictions(
        self, datapack_id: str, status: Optional[ContradictionStatus] = None
    ) -> List[ContradictionEvent]:
        clauses = ["datapack_id = ?"]
        params: List[Any] = [datapack_id]
        if status:
            clauses.append("status = ?")
            params.append(status.value)
        sql = f"SELECT * FROM contradictions WHERE {' AND '.join(clauses)} ORDER BY created_at DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [self._row_to_contradiction(r) for r in rows]

    @staticmethod
    def _row_to_contradiction(row: sqlite3.Row) -> ContradictionEvent:
        return ContradictionEvent(
            contradiction_id=row["contradiction_id"],
            datapack_id=row["datapack_id"],
            conflict_type=ConflictType(row["conflict_type"]),
            severity=ConflictSeverity(row["severity"]),
            existing_memory_id=row["existing_memory_id"],
            existing_content=row["existing_content"],
            existing_authority=AuthorityLevel(row["existing_authority"]),
            incoming_memory_id=row["incoming_memory_id"],
            incoming_content=row["incoming_content"],
            incoming_authority=AuthorityLevel(row["incoming_authority"]),
            trace_id=row["trace_id"],
            entity_key=row["entity_key"],
            attribute=row["attribute"],
            explanation=row["explanation"],
            detection_source=row["detection_source"] if "detection_source" in row.keys() else "deterministic",
            confidence=row["confidence"] if "confidence" in row.keys() else 1.0,
            status=ContradictionStatus(row["status"]),
            resolution_strategy=row["resolution_strategy"],
            resolved_by=row["resolved_by"],
            resolution_note=row["resolution_note"],
            created_at=row["created_at"],
            resolved_at=row["resolved_at"],
        )

    # ---------- Content-Addressed Artifacts (Meko artifact_put / artifact_get) ----------
    def put_artifact(
        self,
        datapack_id: str,
        filename: str,
        payload: Dict[str, Any],
        agent_id: str = "meko_agent",
        conversation_id: str = "",
    ) -> Dict[str, Any]:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        content_hash = hashlib.sha256(raw).hexdigest()
        b64 = base64.b64encode(raw).decode("ascii")
        now = iso_now()

        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM artifacts WHERE datapack_id = ? AND content_hash = ?",
                (datapack_id, content_hash),
            ).fetchone()
            if row:
                return {
                    "artifact_id": row["artifact_id"],
                    "content_hash": content_hash,
                    "filename": row["filename"],
                    "size_bytes": row["size_bytes"],
                    "stored_in": "db",
                    "created_at": row["created_at"],
                }
            art_id = str(uuid.uuid4())
            self._conn.execute(
                """
                INSERT INTO artifacts (artifact_id, datapack_id, content_hash, filename, content_type, size_bytes, content_base64, created_at)
                VALUES (?, ?, ?, ?, 'application/json', ?, ?, ?)
                """,
                (art_id, datapack_id, content_hash, filename, len(raw), b64, now),
            )
            self._conn.commit()

        dp = self.get_datapack(datapack_id)
        if self.mode == "mcp" and self.mcp_client and dp and dp.remote_datapack_id:
            try:
                self.mcp_client.artifact_put(
                    datapack_id=dp.remote_datapack_id,
                    filename=filename,
                    content_bytes=raw,
                    agent_id=agent_id,
                    conversation_id=conversation_id or None,
                )
                self._record_remote_ok()
            except Exception as exc:
                self._record_remote_err("artifact_put", exc)

        return {
            "artifact_id": art_id,
            "content_hash": content_hash,
            "filename": filename,
            "size_bytes": len(raw),
            "stored_in": "db",
            "created_at": now,
        }

    def get_artifact(self, datapack_id: str, content_hash: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM artifacts WHERE datapack_id = ? AND content_hash = ?",
                (datapack_id, content_hash),
            ).fetchone()
            if not row:
                return None
            decoded = json.loads(base64.b64decode(row["content_base64"]).decode("utf-8"))
            return {
                "artifact_id": row["artifact_id"],
                "content_hash": row["content_hash"],
                "filename": row["filename"],
                "size_bytes": row["size_bytes"],
                "content": decoded,
                "created_at": row["created_at"],
            }

    # ---------- Call Log, Metrics & Context Gaps ----------
    def _record_call(
        self,
        datapack_id: str,
        tool: str,
        agent_id: str,
        conversation_id: str,
        latency_ms: float,
        ok: bool = True,
        error_code: str = "",
        memory_n: int = 0,
        kb_n: int = 0,
        conversation_n: int = 0,
        score_high: int = 0,
        score_mid: int = 0,
        score_low: int = 0,
        tokens_sent: int = 0,
        tokens_saved: int = 0,
        tokens_if_raw: int = 0,
        steps: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO call_log (
                    call_id, datapack_id, tool, agent_id, conversation_id, ok, error_code,
                    latency_ms, memory_n, kb_n, conversation_n, score_high, score_mid,
                    score_low, tokens_sent, tokens_saved, tokens_if_raw, steps_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(uuid.uuid4()),
                    datapack_id,
                    tool,
                    agent_id,
                    conversation_id,
                    1 if ok else 0,
                    error_code,
                    round(latency_ms, 3),
                    memory_n,
                    kb_n,
                    conversation_n,
                    score_high,
                    score_mid,
                    score_low,
                    tokens_sent,
                    tokens_saved,
                    tokens_if_raw,
                    json.dumps(steps or []),
                    iso_now(),
                ),
            )
            self._conn.commit()

    def _record_context_gap(
        self, datapack_id: str, query_text: str, quality: str, tool: str, top_score: float
    ) -> None:
        q_key = " ".join(query_text.lower().split())[:200]
        now = iso_now()
        with self._lock:
            row = self._conn.execute(
                "SELECT gap_id, ask_count FROM context_gaps WHERE datapack_id = ? AND query_key = ?",
                (datapack_id, q_key),
            ).fetchone()
            if row:
                self._conn.execute(
                    """
                    UPDATE context_gaps
                    SET ask_count = ?, quality = ?, top_score = ?, state = 'open', last_at = ?
                    WHERE gap_id = ?
                    """,
                    (row["ask_count"] + 1, quality, top_score, now, row["gap_id"]),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO context_gaps (gap_id, datapack_id, query_key, query_text, quality, tool, top_score, ask_count, state, last_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 1, 'open', ?)
                    """,
                    (str(uuid.uuid4()), datapack_id, q_key, query_text[:1000], quality, tool, top_score, now),
                )
            self._conn.commit()

    def list_context_gaps(self, datapack_id: str) -> List[ContextGap]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM context_gaps WHERE datapack_id = ? ORDER BY last_at DESC LIMIT 50",
                (datapack_id,),
            ).fetchall()
            return [
                ContextGap(
                    gap_id=r["gap_id"],
                    datapack_id=r["datapack_id"],
                    query_key=r["query_key"],
                    query_text=r["query_text"],
                    quality=r["quality"],
                    tool=r["tool"],
                    top_score=r["top_score"],
                    ask_count=r["ask_count"],
                    state=r["state"],
                    taught_memory_id=r["taught_memory_id"],
                    last_at=r["last_at"],
                )
                for r in rows
            ]

    def get_datapack_metrics(self, datapack_id: str) -> Dict[str, Any]:
        """Mirror Meko's official `datapack_metrics` + MekoTrace governance KPIs + remote sync telemetry."""
        with self._lock:
            mem_rows = self._conn.execute(
                "SELECT promotion_state, valid_to, memory_type FROM memories WHERE datapack_id = ?",
                (datapack_id,),
            ).fetchall()
            active_memories = sum(1 for r in mem_rows if r["valid_to"] is None)
            superseded_memories = sum(1 for r in mem_rows if r["valid_to"] is not None)
            promoted_count = sum(1 for r in mem_rows if r["promotion_state"] == "promoted" and r["valid_to"] is None)
            learnings_count = sum(1 for r in mem_rows if r["promotion_state"] == "learning" and r["valid_to"] is None)

            trace_rows = self._conn.execute(
                "SELECT outcome, latency_ms FROM decision_traces WHERE datapack_id = ?", (datapack_id,)
            ).fetchall()
            total_traces = len(trace_rows)
            blocked_traces = sum(1 for r in trace_rows if r["outcome"] == "blocked")
            escalated_traces = sum(1 for r in trace_rows if r["outcome"] == "escalated")
            avg_trace_latency = (
                round(sum(r["latency_ms"] for r in trace_rows) / total_traces, 2) if total_traces else 0.0
            )

            contra_rows = self._conn.execute(
                "SELECT status, severity FROM contradictions WHERE datapack_id = ?", (datapack_id,)
            ).fetchall()
            total_contradictions = len(contra_rows)
            open_contradictions = sum(1 for r in contra_rows if r["status"] == "open")

            call_rows = self._conn.execute(
                """
                SELECT COUNT(*) AS calls,
                       SUM(CASE WHEN tool = 'context_search' THEN 1 ELSE 0 END) AS searches,
                       COALESCE(SUM(tokens_sent), 0) AS sent,
                       COALESCE(SUM(tokens_saved), 0) AS saved,
                       COALESCE(SUM(tokens_if_raw), 0) AS raw_base,
                       COALESCE(SUM(score_high), 0) AS s_high,
                       COALESCE(SUM(score_mid), 0) AS s_mid,
                       COALESCE(SUM(score_low), 0) AS s_low
                FROM call_log WHERE datapack_id = ?
                """,
                (datapack_id,),
            ).fetchone()

            art_count = self._conn.execute(
                "SELECT COUNT(*) AS c FROM artifacts WHERE datapack_id = ?", (datapack_id,)
            ).fetchone()["c"]
            gap_count = self._conn.execute(
                "SELECT COUNT(*) AS c FROM context_gaps WHERE datapack_id = ? AND state = 'open'",
                (datapack_id,),
            ).fetchone()["c"]

            raw_base = call_rows["raw_base"] or 0
            saved = call_rows["saved"] or 0
            saved_pct = round((saved / raw_base) * 100.0, 2) if raw_base > 0 else 0.0
            total_scored = (call_rows["s_high"] or 0) + (call_rows["s_mid"] or 0) + (call_rows["s_low"] or 0)
            rel_pct = (
                round(((call_rows["s_high"] + call_rows["s_mid"]) / total_scored) * 100.0, 2)
                if total_scored > 0
                else 100.0
            )

            return {
                "datapack_id": datapack_id,
                "backend_mode": self.mode,
                "mcp_sync": self.get_sync_telemetry(),
                "memories": {
                    "total": len(mem_rows),
                    "active": active_memories,
                    "superseded": superseded_memories,
                    "promoted_collective": promoted_count,
                    "learnings": learnings_count,
                },
                "decisions": {
                    "total_traces": total_traces,
                    "blocked": blocked_traces,
                    "escalated": escalated_traces,
                    "executed": total_traces - blocked_traces - escalated_traces,
                    "avg_latency_ms": avg_trace_latency,
                    "verified_artifacts": art_count,
                },
                "contradictions": {
                    "total": total_contradictions,
                    "open": open_contradictions,
                    "resolved": total_contradictions - open_contradictions,
                },
                "meko_context_efficiency": {
                    "total_calls": call_rows["calls"] or 0,
                    "searches": call_rows["searches"] or 0,
                    "tokens_sent": call_rows["sent"] or 0,
                    "tokens_saved": saved,
                    "tokens_if_raw": raw_base,
                    "saved_pct": saved_pct,
                    "relevant_pct": rel_pct,
                    "open_context_gaps": gap_count,
                },
            }


def load_dotenv_if_present(dotenv_path: Optional[Path] = None) -> Dict[str, str]:
    """Zero-dependency stdlib `.env` loader using `os.environ.setdefault` (real env vars always win)."""
    path = dotenv_path if dotenv_path is not None else (Path(__file__).resolve().parents[1] / ".env")
    loaded: Dict[str, str] = {}
    if not path.is_file():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()
        os.environ.setdefault(key, val)
        loaded[key] = os.environ[key]
    return loaded


def create_store_from_env(
    db_path_override: Optional[str] = None,
    dotenv_path: Optional[Path] = None,
) -> LocalMekoStore:
    """Factory creating the configured MekoTrace store (`local` or `mcp`). Raises ValueError on unsupported modes."""
    load_dotenv_if_present(dotenv_path=dotenv_path)
    mode = os.getenv("MEKO_MODE", "local").strip().lower()
    if mode not in SUPPORTED_MODES:
        raise ValueError(
            f"Unsupported MEKO_MODE='{mode}'. Supported runtime modes: 'local' (embedded SQLite Meko mirror) "
            "or 'mcp' (live YugabyteDB Meko Cloud / local `meko` MCP server). "
            "For distributed YugabyteDB YSQL deployment, apply schema/yugabytedb_schema.sql."
        )

    db_path = db_path_override or os.getenv("MEKO_LOCAL_DB", "./data/mekotrace.db")
    if mode == "mcp":
        mcp_url = os.getenv("MEKO_MCP_URL", "https://mcp.mekodata.ai/mcp")
        api_key = os.getenv("MEKO_API_KEY", "")
        mcp_client = MekoMCPProtocolClient(mcp_url=mcp_url, api_key=api_key)
        return LocalMekoStore(db_path=db_path, mode="mcp", mcp_client=mcp_client)

    return LocalMekoStore(db_path=db_path, mode="local")
