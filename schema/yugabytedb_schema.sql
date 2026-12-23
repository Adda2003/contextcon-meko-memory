-- MekoTrace Distributed SQL Schema for YugabyteDB (YSQL / PostgreSQL-compatible)
-- Supports multi-tenant datapacks, versioned temporal memory, promoted collective knowledge,
-- immutable decision trace lineage DAGs, active contradiction firewall events, Meko call logs,
-- context gaps, and content-addressed SHA-256 artifacts.

CREATE TABLE IF NOT EXISTS datapacks (
    datapack_id TEXT PRIMARY KEY,
    datapack_name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    backend_mode TEXT NOT NULL DEFAULT 'local',
    remote_datapack_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS memories (
    memory_id TEXT PRIMARY KEY,
    datapack_id TEXT NOT NULL REFERENCES datapacks(datapack_id) ON DELETE CASCADE,
    memory_type TEXT NOT NULL CHECK (memory_type IN ('episodic', 'semantic', 'procedural', 'policy')),
    content TEXT NOT NULL,
    entity_key TEXT NOT NULL DEFAULT '',
    attribute TEXT NOT NULL DEFAULT '',
    value_repr TEXT NOT NULL DEFAULT '',
    polarity TEXT NOT NULL DEFAULT 'neutral' CHECK (polarity IN ('allow', 'deny', 'neutral')),
    numeric_value DOUBLE PRECISION,
    numeric_unit TEXT NOT NULL DEFAULT '',
    authority_level TEXT NOT NULL DEFAULT 'agent_learning'
        CHECK (authority_level IN ('agent_learning', 'verified_promoted', 'compliance_policy', 'human_override')),
    promotion_state TEXT NOT NULL DEFAULT 'learning'
        CHECK (promotion_state IN ('learning', 'kept', 'promoted')),
    agent_id TEXT NOT NULL DEFAULT 'meko_agent',
    conversation_id TEXT NOT NULL DEFAULT '',
    valid_from TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    valid_to TIMESTAMPTZ,
    superseded_by TEXT REFERENCES memories(memory_id),
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_hash TEXT NOT NULL,
    remote_memory_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_memories_datapack_active
    ON memories (datapack_id, valid_to, memory_type);
CREATE INDEX IF NOT EXISTS idx_memories_entity_attr
    ON memories (datapack_id, entity_key, attribute);

CREATE TABLE IF NOT EXISTS conversations (
    conversation_id TEXT PRIMARY KEY,
    datapack_id TEXT NOT NULL REFERENCES datapacks(datapack_id) ON DELETE CASCADE,
    agent_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    remote_conversation_id TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS conversation_turns (
    message_id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
    datapack_id TEXT NOT NULL REFERENCES datapacks(datapack_id) ON DELETE CASCADE,
    agent_id TEXT NOT NULL,
    input_text TEXT NOT NULL,
    output_text TEXT NOT NULL,
    reasoning TEXT NOT NULL DEFAULT '',
    plan TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS decision_traces (
    trace_id TEXT PRIMARY KEY,
    parent_trace_id TEXT REFERENCES decision_traces(trace_id),
    datapack_id TEXT NOT NULL REFERENCES datapacks(datapack_id) ON DELETE CASCADE,
    conversation_id TEXT NOT NULL DEFAULT '',
    agent_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    trigger_context TEXT NOT NULL,
    proposed_action TEXT NOT NULL,
    retrieved_memories JSONB NOT NULL DEFAULT '[]'::jsonb,
    reasoning_steps JSONB NOT NULL DEFAULT '[]'::jsonb,
    plan TEXT NOT NULL DEFAULT '',
    tool_calls JSONB NOT NULL DEFAULT '[]'::jsonb,
    rejected_alternatives JSONB NOT NULL DEFAULT '[]'::jsonb,
    policy_checks JSONB NOT NULL DEFAULT '[]'::jsonb,
    contradiction_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    outcome TEXT NOT NULL CHECK (outcome IN ('executed', 'blocked', 'escalated', 'overridden')),
    outcome_reason TEXT NOT NULL DEFAULT '',
    artifact_hash TEXT NOT NULL DEFAULT '',
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    tokens_sent INTEGER NOT NULL DEFAULT 0,
    tokens_saved INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_traces_datapack_time
    ON decision_traces (datapack_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_traces_parent
    ON decision_traces (parent_trace_id);

CREATE TABLE IF NOT EXISTS contradictions (
    contradiction_id TEXT PRIMARY KEY,
    datapack_id TEXT NOT NULL REFERENCES datapacks(datapack_id) ON DELETE CASCADE,
    conflict_type TEXT NOT NULL
        CHECK (conflict_type IN ('numeric_conflict', 'polarity_conflict', 'state_value_conflict', 'temporal_stale_action', 'semantic_conflict')),
    severity TEXT NOT NULL CHECK (severity IN ('low', 'medium', 'high', 'critical')),
    existing_memory_id TEXT NOT NULL REFERENCES memories(memory_id),
    existing_content TEXT NOT NULL DEFAULT '',
    existing_authority TEXT NOT NULL DEFAULT 'agent_learning',
    incoming_memory_id TEXT,
    incoming_content TEXT NOT NULL DEFAULT '',
    incoming_authority TEXT NOT NULL DEFAULT 'agent_learning',
    trace_id TEXT REFERENCES decision_traces(trace_id),
    entity_key TEXT NOT NULL DEFAULT '',
    attribute TEXT NOT NULL DEFAULT '',
    explanation TEXT NOT NULL,
    detection_source TEXT NOT NULL DEFAULT 'deterministic',
    confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    status TEXT NOT NULL DEFAULT 'open'
        CHECK (status IN ('open', 'auto_resolved_existing', 'auto_resolved_incoming', 'human_overridden', 'dismissed')),
    resolution_strategy TEXT NOT NULL DEFAULT '',
    resolved_by TEXT NOT NULL DEFAULT '',
    resolution_note TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    resolved_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_contradictions_datapack_status
    ON contradictions (datapack_id, status);

CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    datapack_id TEXT NOT NULL REFERENCES datapacks(datapack_id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    filename TEXT NOT NULL,
    content_type TEXT NOT NULL DEFAULT 'application/json',
    size_bytes INTEGER NOT NULL,
    content_base64 TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (datapack_id, content_hash)
);

CREATE TABLE IF NOT EXISTS call_log (
    call_id TEXT PRIMARY KEY,
    datapack_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL DEFAULT '',
    ok BOOLEAN NOT NULL DEFAULT TRUE,
    error_code TEXT NOT NULL DEFAULT '',
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    memory_n INTEGER NOT NULL DEFAULT 0,
    kb_n INTEGER NOT NULL DEFAULT 0,
    conversation_n INTEGER NOT NULL DEFAULT 0,
    score_high INTEGER NOT NULL DEFAULT 0,
    score_mid INTEGER NOT NULL DEFAULT 0,
    score_low INTEGER NOT NULL DEFAULT 0,
    tokens_sent INTEGER NOT NULL DEFAULT 0,
    tokens_saved INTEGER NOT NULL DEFAULT 0,
    tokens_if_raw INTEGER NOT NULL DEFAULT 0,
    steps JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS context_gaps (
    gap_id TEXT PRIMARY KEY,
    datapack_id TEXT NOT NULL,
    query_key TEXT NOT NULL,
    query_text TEXT NOT NULL,
    quality TEXT NOT NULL CHECK (quality IN ('empty', 'weak')),
    tool TEXT NOT NULL,
    top_score DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    ask_count INTEGER NOT NULL DEFAULT 1,
    state TEXT NOT NULL DEFAULT 'open' CHECK (state IN ('open', 'taught', 'dismissed')),
    taught_memory_id TEXT,
    last_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (datapack_id, query_key)
);
