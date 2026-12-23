"""MekoTrace FastAPI Server: REST API, Native JSON-RPC 2.0 /mcp Server, and Interactive Workbench UI."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from mekotrace.engine import MekoTraceEngine
from mekotrace.meko_client import MCP_PROTOCOL_VERSION, LocalMekoStore, create_store_from_env
from mekotrace.models import (
    AuthorityLevel,
    ContradictionStatus,
    MemoryType,
    Polarity,
    ResolutionPolicy,
    ToolCallRecord,
)
from mekotrace.scenarios import SCENARIO_CATALOG, run_enterprise_scenario

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "web"
RESULTS_PATH = ROOT / "results" / "eval_summary.json"


# ---------- Request Schemas ----------
class CreateDatapackRequest(BaseModel):
    name: str = Field(..., min_length=3, max_length=60)
    description: str = ""


class CommitMemoryRequest(BaseModel):
    content: str = Field(..., min_length=3)
    memory_type: MemoryType = MemoryType.SEMANTIC
    authority_level: AuthorityLevel = AuthorityLevel.AGENT_LEARNING
    agent_id: str = "workbench-agent"
    datapack_id: Optional[str] = None
    entity_key: str = ""
    attribute: str = ""
    value_repr: str = ""
    polarity: Optional[Polarity] = None
    numeric_value: Optional[float] = None
    numeric_unit: str = ""
    valid_from: Optional[str] = None
    auto_promote: bool = False
    resolution_policy: ResolutionPolicy = ResolutionPolicy.AUTHORITY_WINS


class RecordDecisionRequest(BaseModel):
    agent_id: str = "execution-agent"
    action_type: str = "agent_action"
    trigger_context: str = Field(..., min_length=3)
    proposed_action: str = Field(..., min_length=3)
    reasoning_steps: List[str] = Field(default_factory=list)
    plan: str = ""
    tool_calls: List[ToolCallRecord] = Field(default_factory=list)
    rejected_alternatives: List[str] = Field(default_factory=list)
    parent_trace_id: Optional[str] = None
    datapack_id: Optional[str] = None
    decision_timestamp: Optional[str] = None
    top_k: int = 5


class ReplayDecisionRequest(BaseModel):
    as_of: Optional[str] = None


class ResolveContradictionRequest(BaseModel):
    resolved_by: str = "human-operator"
    resolution_note: str = "Reviewed and resolved via MekoTrace Workbench."
    action: str = "human_override"  # "human_override" | "dismiss" | "accept_incoming"


MEKOTRACE_MCP_TOOLS = [
    {
        "name": "mekotrace_commit_memory",
        "description": "Commit a typed temporal memory into YugabyteDB Meko through the MekoTrace Contradiction Firewall.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Memory or policy text."},
                "memory_type": {"type": "string", "enum": ["episodic", "semantic", "procedural", "policy"]},
                "authority_level": {
                    "type": "string",
                    "enum": ["agent_learning", "verified_promoted", "compliance_policy", "human_override"],
                },
                "agent_id": {"type": "string"},
                "datapack_id": {"type": "string"},
                "valid_from": {"type": "string"},
                "auto_promote": {"type": "boolean"},
            },
            "required": ["content"],
        },
    },
    {
        "name": "mekotrace_check_decision",
        "description": "Evaluate a proposed agent action against active Meko memories via the Contradiction Firewall and record an immutable DecisionTrace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "string"},
                "action_type": {"type": "string"},
                "trigger_context": {"type": "string"},
                "proposed_action": {"type": "string"},
                "parent_trace_id": {"type": "string"},
                "datapack_id": {"type": "string"},
                "decision_timestamp": {"type": "string"},
            },
            "required": ["trigger_context", "proposed_action"],
        },
    },
    {
        "name": "mekotrace_replay_decision",
        "description": "Replay a past DecisionTrace against active Meko memory state at a target ISO-8601 timestamp (counterfactual time-travel).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "trace_id": {"type": "string"},
                "as_of": {"type": "string", "description": "Optional ISO-8601 timestamp; defaults to live state."},
            },
            "required": ["trace_id"],
        },
    },
]


def create_app(engine: Optional[MekoTraceEngine] = None) -> FastAPI:
    app = FastAPI(
        title="MekoTrace: Auditable Multi-Agent Decision Memory and Contradiction Firewall",
        version="1.0.0",
        description="ContextCon submission built on YugabyteDB Meko primitives.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    state_engine = engine or MekoTraceEngine(store=create_store_from_env())
    app.state.engine = state_engine

    # ---------- Native MekoTrace MCP Server Endpoint (JSON-RPC 2.0 Streamable HTTP) ----------
    @app.post("/mcp")
    async def mekotrace_mcp_endpoint(request: Request) -> JSONResponse:
        """Expose MekoTrace firewall tools over Streamable HTTP MCP so Cursor, Codex, or custom MCP clients can call them directly."""
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                status_code=400,
                content={"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
            )

        req_id = body.get("id")
        method = body.get("method", "")
        params = body.get("params") or {}

        if method == "initialize":
            return JSONResponse(
                content={
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "MekoTrace", "version": "1.0.0"},
                    },
                },
                headers={"MCP-Protocol-Version": MCP_PROTOCOL_VERSION},
            )

        if method == "notifications/initialized":
            return JSONResponse(status_code=202, content={})

        if method == "ping":
            return JSONResponse(content={"jsonrpc": "2.0", "id": req_id, "result": {}})

        if method == "tools/list":
            return JSONResponse(
                content={"jsonrpc": "2.0", "id": req_id, "result": {"tools": MEKOTRACE_MCP_TOOLS}}
            )

        if method == "tools/call":
            tool_name = params.get("name")
            args = params.get("arguments") or {}
            eng: MekoTraceEngine = app.state.engine

            try:
                if tool_name == "mekotrace_commit_memory":
                    res = eng.commit_memory(
                        content=args["content"],
                        memory_type=MemoryType(args.get("memory_type", "semantic")),
                        authority_level=AuthorityLevel(args.get("authority_level", "agent_learning")),
                        agent_id=args.get("agent_id", "mcp-client-agent"),
                        datapack_id=args.get("datapack_id"),
                        valid_from=args.get("valid_from"),
                        auto_promote=bool(args.get("auto_promote", False)),
                    )
                    payload = res.model_dump()
                elif tool_name == "mekotrace_check_decision":
                    tr = eng.record_decision(
                        agent_id=args.get("agent_id", "mcp-client-agent"),
                        action_type=args.get("action_type", "mcp_action"),
                        trigger_context=args["trigger_context"],
                        proposed_action=args["proposed_action"],
                        parent_trace_id=args.get("parent_trace_id"),
                        datapack_id=args.get("datapack_id"),
                        decision_timestamp=args.get("decision_timestamp"),
                    )
                    payload = tr.model_dump()
                elif tool_name == "mekotrace_replay_decision":
                    rep = eng.replay_decision(
                        trace_id=args["trace_id"],
                        as_of=args.get("as_of"),
                    )
                    payload = rep.model_dump()
                else:
                    return JSONResponse(
                        content={
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {"code": -32601, "message": f"Unknown tool: {tool_name}"},
                        }
                    )

                serialized = json.dumps(payload, sort_keys=True)
                return JSONResponse(
                    content={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": serialized}],
                            "structuredContent": {"result": payload},
                            "isError": False,
                        },
                    }
                )
            except Exception as exc:
                return JSONResponse(
                    content={
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                            "isError": True,
                        },
                    }
                )

        return JSONResponse(
            content={
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        )

    # ---------- Health & Config ----------
    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        return {
            "status": "ok",
            "service": "MekoTrace",
            "backend_mode": eng.store.mode,
            "mcp_url": os.getenv("MEKO_MCP_URL", "https://mcp.mekodata.ai/mcp") if eng.store.mode == "mcp" else None,
            "mcp_sync": eng.store.get_sync_telemetry(),
            "semantic_llm": eng.get_semantic_llm_telemetry(),
            "mcp_endpoint": "/mcp",
            "default_datapack_id": eng.default_datapack.datapack_id,
            "default_datapack_name": eng.default_datapack.datapack_name,
            "datapacks_count": len(eng.list_datapacks()),
        }

    # ---------- Datapacks ----------
    @app.get("/api/datapacks")
    def list_datapacks() -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        return {"datapacks": [d.model_dump() for d in eng.list_datapacks()]}

    @app.post("/api/datapacks")
    def create_datapack(req: CreateDatapackRequest) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        dp = eng.create_datapack(name=req.name, description=req.description)
        return {"datapack": dp.model_dump()}

    # ---------- Memories ----------
    @app.get("/api/memories")
    def list_memories(
        datapack_id: Optional[str] = None,
        active_only: bool = False,
        memory_type: Optional[MemoryType] = None,
    ) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        mems = eng.list_memories(datapack_id=datapack_id, active_only=active_only, memory_type=memory_type)
        return {"memories": [m.model_dump() for m in mems], "count": len(mems)}

    @app.post("/api/memories")
    def commit_memory(req: CommitMemoryRequest) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        res = eng.commit_memory(
            content=req.content,
            memory_type=req.memory_type,
            authority_level=req.authority_level,
            agent_id=req.agent_id,
            datapack_id=req.datapack_id,
            entity_key=req.entity_key,
            attribute=req.attribute,
            value_repr=req.value_repr,
            polarity=req.polarity,
            numeric_value=req.numeric_value,
            numeric_unit=req.numeric_unit,
            valid_from=req.valid_from,
            auto_promote=req.auto_promote,
            resolution_policy=req.resolution_policy,
        )
        return res.model_dump()

    @app.post("/api/memories/{memory_id}/promote")
    def promote_memory(memory_id: str, datapack_id: Optional[str] = None) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        promoted = eng.promote_memory(memory_id=memory_id, datapack_id=datapack_id)
        if not promoted:
            raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
        return {"memory": promoted.model_dump()}

    # ---------- Decision Traces & Lineage ----------
    @app.get("/api/decisions")
    def list_decisions(datapack_id: Optional[str] = None, limit: int = Query(50, ge=1, le=200)) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        traces = eng.list_traces(datapack_id=datapack_id, limit=limit)
        return {"traces": [t.model_dump() for t in traces], "count": len(traces)}

    @app.post("/api/decisions")
    def record_decision(req: RecordDecisionRequest) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        trace = eng.record_decision(
            agent_id=req.agent_id,
            action_type=req.action_type,
            trigger_context=req.trigger_context,
            proposed_action=req.proposed_action,
            reasoning_steps=req.reasoning_steps,
            plan=req.plan,
            tool_calls=req.tool_calls,
            rejected_alternatives=req.rejected_alternatives,
            parent_trace_id=req.parent_trace_id,
            datapack_id=req.datapack_id,
            decision_timestamp=req.decision_timestamp,
            top_k=req.top_k,
        )
        return {"trace": trace.model_dump()}

    @app.get("/api/decisions/{trace_id}/lineage")
    def get_decision_lineage(trace_id: str) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        try:
            return eng.get_lineage(trace_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/decisions/{trace_id}/replay")
    def replay_decision(trace_id: str, req: ReplayDecisionRequest) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        try:
            res = eng.replay_decision(trace_id=trace_id, as_of=req.as_of)
            return res.model_dump()
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    # ---------- Contradiction Firewall ----------
    @app.get("/api/contradictions")
    def list_contradictions(
        datapack_id: Optional[str] = None,
        status: Optional[ContradictionStatus] = None,
    ) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        items = eng.list_contradictions(datapack_id=datapack_id, status=status)
        return {"contradictions": [c.model_dump() for c in items], "count": len(items)}

    @app.post("/api/contradictions/{contradiction_id}/resolve")
    def resolve_contradiction(contradiction_id: str, req: ResolveContradictionRequest) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        try:
            updated = eng.resolve_contradiction(
                contradiction_id=contradiction_id,
                resolved_by=req.resolved_by,
                resolution_note=req.resolution_note,
                action=req.action,
            )
            return {"contradiction": updated.model_dump()}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    # ---------- Time Travel & Context Gaps ----------
    @app.get("/api/time-travel")
    def time_travel(
        as_of: str = Query(..., description="ISO-8601 timestamp to inspect active memory state"),
        datapack_id: Optional[str] = None,
        memory_type: Optional[MemoryType] = None,
    ) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        mems = eng.time_travel_state(as_of=as_of, datapack_id=datapack_id, memory_type=memory_type)
        return {"as_of": as_of, "memories": [m.model_dump() for m in mems], "count": len(mems)}

    @app.get("/api/context-gaps")
    def list_context_gaps(datapack_id: Optional[str] = None) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        gaps = eng.list_context_gaps(datapack_id=datapack_id)
        return {"gaps": [g.model_dump() for g in gaps], "count": len(gaps)}

    # ---------- Metrics & Scenarios ----------
    @app.get("/api/metrics")
    def get_metrics(datapack_id: Optional[str] = None) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        return eng.get_metrics(datapack_id=datapack_id)

    @app.get("/api/scenarios")
    def list_scenarios() -> Dict[str, Any]:
        return {"scenarios": SCENARIO_CATALOG}

    @app.post("/api/scenarios/{scenario_id}/run")
    def run_scenario(scenario_id: str, datapack_id: Optional[str] = None) -> Dict[str, Any]:
        eng: MekoTraceEngine = app.state.engine
        try:
            return run_enterprise_scenario(eng, scenario_id=scenario_id, datapack_id=datapack_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/reset")
    def reset_demo_workspace() -> Dict[str, Any]:
        """Reset active datapack state cleanly for interactive demos."""
        eng: MekoTraceEngine = app.state.engine
        if eng.store.db_path == ":memory:":
            fresh_store = LocalMekoStore(db_path=":memory:", mode=eng.store.mode, mcp_client=eng.store.mcp_client)
            app.state.engine = MekoTraceEngine(store=fresh_store)
        else:
            dp_id = eng.default_datapack.datapack_id
            with eng.store._lock:
                for tbl in (
                    "contradictions",
                    "decision_traces",
                    "conversation_turns",
                    "conversations",
                    "memories",
                    "artifacts",
                    "call_log",
                    "context_gaps",
                ):
                    eng.store._conn.execute(f"DELETE FROM {tbl} WHERE datapack_id = ?", (dp_id,))
                eng.store._conn.commit()
        return {"status": "reset_complete", "datapack_id": app.state.engine.default_datapack.datapack_id}

    @app.get("/api/eval/results")
    def get_eval_results() -> Dict[str, Any]:
        if RESULTS_PATH.exists():
            return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        return {"status": "not_run", "message": "Run `python eval/run_memory_eval.py` to generate results."}

    # ---------- Static Frontend Workbench ----------
    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/")
        def serve_index():
            return FileResponse(str(WEB_DIR / "index.html"))

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    host = os.getenv("MEKOTRACE_HOST", "127.0.0.1")
    port = int(os.getenv("MEKOTRACE_PORT", "8080"))
    uvicorn.run("api.server:app", host=host, port=port, reload=False)
