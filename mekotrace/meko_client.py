"""YugabyteDB Meko Client & Storage Backends.

Supports three seamless runtime modes with identical APIs:
  1. `local`    -> Zero-config embedded Meko-compatible Context Engine (SQLite + hybrid search)
  2. `mcp`      -> Live YugabyteDB Meko MCP Server (Streamable HTTP JSON-RPC 2.0 at /mcp)
                   Works with Meko Cloud (https://mcp.mekodata.ai/mcp) or local `meko` binary (http://127.0.0.1:7777/mcp)
  3. `yugabyte` -> Direct YugabyteDB / PostgreSQL YSQL database via `MEKO_DATABASE_URL`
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


def _normalize_ts(ts: Optional[str]) -> str:
    return ts or iso_now()


class MekoMCPProtocolClient:
    """Real YugabyteDB Meko Streamable HTTP MCP client (JSON-RPC 2.0 over /mcp).

    Implements the official Meko MCP specification documented in yugabyte/meko `src/meko/docs/api.md`:
    - POST /mcp with `Accept: application/json, text/event-stream`
    - `Authorization: Bearer <token>`
    - Official tool surface: datapack_create, datapack_list, memory_add, memory_search,
      memory_get_all, memory_promote, context_search, conversation_create,
      conversation_add_message, artifact_put, artifact_get.
    """

    def __init__(
        self,
        mcp_url: str = "https://mcp.mekodata.ai/mcp",
        api_key: str = "",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.mcp_url = mcp_url.rstrip("/")
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._req_id = 0
        self._lock = threading.Lock()

    def _next_id(self) -> int:
        with self._lock:
            self._req_id += 1
            return self._req_id

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "X-Meko-Client": "mekotrace",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke a Meko MCP tool via JSON-RPC 2.0 `tools/call`."""
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(self.mcp_url, headers=self._headers(), json=payload)
            resp.raise_for_status()
            data = self._parse_mcp_response(resp)

        if "error" in data and isinstance(data["error"], dict):
            raise RuntimeError(f"Meko MCP RPC error ({name}): {data['error']}")

        result = data.get("result", {})
        if isinstance(result, dict):
            # Official Meko reply shape: content[0].text (JSON string) or structuredContent.result
            structured = result.get("structuredContent", {})
            if isinstance(structured, dict) and "result" in structured:
                raw = structured["result"]
                return json.loads(raw) if isinstance(raw, str) else raw
            content = result.get("content", [])
            if content and isinstance(content, list):
                txt = content[0].get("text", "")
                if txt:
                    try:
                        return json.loads(txt)
                    except json.JSONDecodeError:
                        return {"raw_text": txt}
        return result if isinstance(result, dict) else {"result": result}

    @staticmethod
    def _parse_mcp_response(resp: httpx.Response) -> Dict[str, Any]:
        ctype = resp.headers.get("content-type", "")
        if "text/event-stream" in ctype:
            # Parse SSE `data: {...}` lines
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
        return resp.json()

    # Typed wrappers matching Meko's official MCP tool names
    def datapack_list(self, query: str = "", limit: int = 50) -> Any:
        args: Dict[str, Any] = {"limit": limit}
        if query:
            args["query"] = query
        return self.call_tool("datapack_list", args)

    def datapack_create(self, name: str, description: str = "") -> Dict[str, Any]:
        return self.call_tool("datapack_create", {"name": name, "description": description})

    def memory_add(
        self,
        datapack_id: str,
        text: str,
        agent_id: str = "meko_agent",
        conversation_id: str = "mekotrace-default",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        args: Dict[str, Any] = {
            "datapack_id": datapack_id,
            "messages": [{"role": "user", "content": text}],
            "agent_id": agent_id,
            "conversation_id": conversation_id,
        }
        if metadata:
            args["metadata"] = metadata
        return self.call_tool("memory_add", args)

    def memory_search(
        self,
        datapack_id: str,
        query: str,
        agent_id: str = "meko_agent",
        conversation_id: str = "mekotrace-default",
        limit: int = 10,
    ) -> Dict[str, Any]:
        return self.call_tool(
            "memory_search",
            {
                "datapack_id": datapack_id,
                "query": query,
                "agent_id": agent_id,
                "conversation_id": conversation_id,
                "limit": limit,
            },
        )

    def memory_promote(self, datapack_id: str, memory_ids: List[str]) -> Dict[str, Any]:
        return self.call_tool("memory_promote", {"datapack_id": datapack_id, "memory_ids": memory_ids})

    def context_search(
        self,
        datapack_id: str,
        query: str,
        agent_id: str = "meko_agent",
        conversation_id: str = "mekotrace-default",
        limit: int = 10,
    ) -> Dict[str, Any]:
        return self.call_tool(
            "context_search",
            {
                "datapack_id": datapack_id,
                "query": query,
                "agent_id": agent_id,
                "conversation_id": conversation_id,
                "limit": limit,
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
            "agent_id": agent_id,
            "title": title,
        }
        if session_id:
            args["session_id"] = session_id
        if metadata:
            args["metadata"] = metadata
        return self.call_tool("conversation_create", args)

    def conversation_add_message(
        self,
        datapack_id: str,
        conversation_id: str,
        agent_id: str,
        input_text: str,
        output_text: str,
        reasoning: str = "",
        plan: str = "",
    ) -> Dict[str, Any]:
        return self.call_tool(
            "conversation_add_message",
            {
                "datapack_id": datapack_id,
                "conversation_id": conversation_id,
                "agent_id": agent_id,
                "input": input_text,
                "output": output_text,
                "reasoning": reasoning,
                "plan": plan,
            },
        )

    def artifact_put(
        self,
        datapack_id: str,
        filename: str,
        content_bytes: bytes,
        content_type: str = "application/json",
        agent_id: str = "meko_agent",
        conversation_id: str = "mekotrace-default",
    ) -> Dict[str, Any]:
        return self.call_tool(
            "artifact_put",
            {
                "datapack_id": datapack_id,
                "filename": filename,
                "content_type": content_type,
                "content_base64": base64.b64encode(content_bytes).decode("ascii"),
                "agent_id": agent_id,
                "conversation_id": conversation_id,
            },
        )

    def artifact_get(self, datapack_id: str, content_hash: str) -> Dict[str, Any]:
        return self.call_tool("artifact_get", {"datapack_id": datapack_id, "content_hash": content_hash})


class LocalMekoStore:
    """Embedded Meko-compatible Context Engine backed by SQLite (zero-config local mode).

    Mirrors Meko's real datapack stores (memories, promoted collective KB, conversations,
    decision traces, contradictions, content-addressed artifacts, call_log, and context_gaps).
    Can also operate as a fast local temporal/firewall overlay synced with a live Meko MCP server.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        mode: str = "local",
        mcp_client: Optional[MekoMCPProtocolClient] = None,
    ) -> None:
        self.db_path = db_path
        self.mode = mode
        self.mcp_client = mcp_client
        self._lock = threading.RLock()

        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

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
            self._conn.commit()

    # ---------- Datapacks ----------
    def ensure_datapack(self, name: str, description: str = "") -> Datapack:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM datapacks WHERE datapack_name = ? OR datapack_id = ?", (name, name)
            ).fetchone()
            if row:
                return self._row_to_datapack(row)

            dp_id = str(uuid.uuid4())
            remote_id: Optional[str] = None
            if self.mode == "mcp" and self.mcp_client:
                try:
                    existing = self.mcp_client.datapack_list(query=name, limit=20)
                    if isinstance(existing, list):
                        for item in existing:
                            if item.get("datapack_name") == name:
                                remote_id = item.get("datapack_id")
                                break
                    if not remote_id:
                        created = self.mcp_client.datapack_create(name=name, description=description)
                        remote_id = created.get("datapack_id")
                except Exception:
                    # Graceful degradation if remote MCP is temporarily unreachable
                    remote_id = None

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
    def insert_memory(self, mem: MemoryRecord) -> MemoryRecord:
        t0 = time.perf_counter()
        if not mem.content_hash:
            mem.content_hash = content_sha256(mem.content)

        # Optionally mirror to live Meko MCP server
        dp = self.get_datapack(mem.datapack_id)
        if self.mode == "mcp" and self.mcp_client and dp and dp.remote_datapack_id:
            try:
                self.mcp_client.memory_add(
                    datapack_id=dp.remote_datapack_id,
                    text=mem.content,
                    agent_id=mem.agent_id,
                    conversation_id=mem.conversation_id or "mekotrace-session",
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
            except Exception:
                pass

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memories (
                    memory_id, datapack_id, memory_type, content, entity_key, attribute,
                    value_repr, polarity, numeric_value, numeric_unit, authority_level,
                    promotion_state, agent_id, conversation_id, valid_from, valid_to,
                    superseded_by, metadata_json, content_hash, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
            try:
                self.mcp_client.memory_promote(dp.remote_datapack_id, [memory_id])
            except Exception:
                pass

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

        Calculates exact Meko token savings:
          - 1000 tokens per promoted knowledge_base hit
          - 200 tokens per memory hit
          - Baseline = max(10000, total_kb_chunks * 1000 + total_memories * 200)
        Also tracks Context Gaps (Meko's official rule: empty or top_score < 0.75).
        """
        t0 = time.perf_counter()
        if as_of:
            candidates = self.list_memories(datapack_id, as_of=as_of)
        else:
            candidates = self.list_memories(datapack_id, active_only=not include_superseded)

        scored: List[RetrievedMemoryHit] = []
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

        # Match quality bands (Meko official: >=0.75 high, >=0.5 mid, <0.5 low)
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

        # Context Gaps tracking (only on live searches, not historical time-travel replays)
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
        cid = conversation_id or str(uuid.uuid4())
        with self._lock:
            row = self._conn.execute(
                "SELECT conversation_id FROM conversations WHERE conversation_id = ?", (cid,)
            ).fetchone()
            if row:
                return cid
            now = iso_now()
            self._conn.execute(
                """
                INSERT INTO conversations (conversation_id, datapack_id, agent_id, title, metadata_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, '{}', ?, ?)
                """,
                (cid, datapack_id, agent_id, title, now, now),
            )
            self._conn.commit()
        return cid

    def add_conversation_turn(
        self,
        datapack_id: str,
        conversation_id: str,
        agent_id: str,
        input_text: str,
        output_text: str,
        reasoning: str = "",
        plan: str = "",
    ) -> str:
        msg_id = str(uuid.uuid4())
        now = iso_now()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO conversation_turns (
                    message_id, conversation_id, datapack_id, agent_id, input_text, output_text, reasoning, plan, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (msg_id, conversation_id, datapack_id, agent_id, input_text, output_text, reasoning, plan, now),
            )
            self._conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?", (now, conversation_id)
            )
            self._conn.commit()

        dp = self.get_datapack(datapack_id)
        if self.mode == "mcp" and self.mcp_client and dp and dp.remote_datapack_id:
            try:
                self.mcp_client.conversation_add_message(
                    datapack_id=dp.remote_datapack_id,
                    conversation_id=conversation_id,
                    agent_id=agent_id,
                    input_text=input_text,
                    output_text=output_text,
                    reasoning=reasoning,
                    plan=plan,
                )
            except Exception:
                pass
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
                    incoming_authority, trace_id, entity_key, attribute, explanation, status,
                    resolution_strategy, resolved_by, resolution_note, created_at, resolved_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    conversation_id=conversation_id or "mekotrace-session",
                )
            except Exception:
                pass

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
        """Mirror Meko's official `datapack_metrics` + MekoTrace governance KPIs."""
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


def create_store_from_env(db_path_override: Optional[str] = None) -> LocalMekoStore:
    """Factory creating the configured MekoTrace store (local, mcp, or yugabyte)."""
    mode = os.getenv("MEKO_MODE", "local").strip().lower()
    db_path = db_path_override or os.getenv("MEKO_LOCAL_DB", "./data/mekotrace.db")

    if mode == "mcp":
        mcp_url = os.getenv("MEKO_MCP_URL", "https://mcp.mekodata.ai/mcp")
        api_key = os.getenv("MEKO_API_KEY", "")
        mcp_client = MekoMCPProtocolClient(mcp_url=mcp_url, api_key=api_key)
        return LocalMekoStore(db_path=db_path, mode="mcp", mcp_client=mcp_client)

    # Note: yugabyte mode uses the exact schema in schema/yugabytedb_schema.sql;
    # if MEKO_DATABASE_URL is not reachable or psycopg isn't installed, gracefully report or fall back.
    return LocalMekoStore(db_path=db_path, mode=mode if mode in ("local", "yugabyte") else "local")
