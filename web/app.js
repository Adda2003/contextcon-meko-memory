"use strict";

const state = {
  datapackId: null,
  selectedTraceId: null,
  timeTravelAsOf: null,
};

async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await res.json();
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function outcomeBadge(outcome) {
  if (outcome === "executed") return `<span class="badge badge-green">EXECUTED</span>`;
  if (outcome === "blocked") return `<span class="badge badge-red">BLOCKED</span>`;
  if (outcome === "escalated") return `<span class="badge badge-amber">ESCALATED</span>`;
  return `<span class="badge badge-purple">${escapeHtml(outcome)}</span>`;
}

function authorityBadge(auth) {
  if (auth === "human_override") return `<span class="badge badge-purple">human_override</span>`;
  if (auth === "compliance_policy") return `<span class="badge badge-red">compliance_policy</span>`;
  if (auth === "verified_promoted") return `<span class="badge badge-cyan">verified_promoted</span>`;
  return `<span class="badge badge-muted">agent_learning</span>`;
}

function severityBadge(sev) {
  if (sev === "critical") return `<span class="badge badge-red">CRITICAL</span>`;
  if (sev === "high") return `<span class="badge badge-amber">HIGH</span>`;
  return `<span class="badge badge-cyan">${escapeHtml(sev)}</span>`;
}

async function init() {
  bindTabs();
  bindControls();
  await loadHealthAndDatapacks();
  await loadScenarios();
  await refreshAll();
  await loadBenchmarks();
}

function bindTabs() {
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      const target = document.getElementById(`tab-${btn.dataset.tab}`);
      if (target) target.classList.add("active");
    });
  });
}

function bindControls() {
  document.getElementById("btn-refresh").addEventListener("click", refreshAll);

  document.getElementById("btn-reset").addEventListener("click", async () => {
    await api("/api/reset", { method: "POST" });
    state.selectedTraceId = null;
    state.timeTravelAsOf = null;
    document.getElementById("tt-banner").classList.add("hidden");
    document.getElementById("scenario-output").classList.add("hidden");
    document.getElementById("replay-output").classList.add("hidden");
    document.getElementById("trace-detail").innerHTML = `<p class="muted">Demo workspace reset. Run a scenario or commit memories to begin.</p>`;
    await loadHealthAndDatapacks();
    await refreshAll();
  });

  document.getElementById("datapack-select").addEventListener("change", (e) => {
    state.datapackId = e.target.value;
    refreshAll();
  });

  document.getElementById("filter-mem-type").addEventListener("change", loadMemories);
  document.getElementById("filter-active-only").addEventListener("change", loadMemories);

  document.getElementById("btn-time-travel").addEventListener("click", async () => {
    const ts = document.getElementById("tt-timestamp").value.trim();
    if (!ts) return;
    state.timeTravelAsOf = ts;
    await loadMemories();
  });

  document.getElementById("btn-tt-clear").addEventListener("click", async () => {
    state.timeTravelAsOf = null;
    document.getElementById("tt-timestamp").value = "";
    document.getElementById("tt-banner").classList.add("hidden");
    await loadMemories();
  });

  document.getElementById("form-memory").addEventListener("submit", async (e) => {
    e.preventDefault();
    const resEl = document.getElementById("mem-form-result");
    try {
      const payload = {
        content: document.getElementById("mem-content").value.trim(),
        memory_type: document.getElementById("mem-type").value,
        authority_level: document.getElementById("mem-authority").value,
        agent_id: document.getElementById("mem-agent").value.trim() || "workbench-agent",
        datapack_id: state.datapackId,
        valid_from: document.getElementById("mem-valid-from").value.trim() || null,
      };
      const out = await api("/api/memories", { method: "POST", body: JSON.stringify(payload) });
      resEl.classList.remove("hidden");
      resEl.innerHTML = `<strong>${out.accepted ? "Committed" : "Blocked by Firewall"}:</strong> ${escapeHtml(out.message)} (${out.contradictions.length} conflict(s))`;
      document.getElementById("mem-content").value = "";
      await refreshAll();
    } catch (err) {
      resEl.classList.remove("hidden");
      resEl.innerHTML = `<strong>Error:</strong> ${escapeHtml(err.message)}`;
    }
  });

  document.getElementById("form-decision").addEventListener("submit", async (e) => {
    e.preventDefault();
    const resEl = document.getElementById("dec-form-result");
    try {
      const payload = {
        agent_id: document.getElementById("dec-agent").value.trim(),
        action_type: document.getElementById("dec-action-type").value.trim(),
        trigger_context: document.getElementById("dec-trigger").value.trim(),
        proposed_action: document.getElementById("dec-proposed").value.trim(),
        datapack_id: state.datapackId,
      };
      const out = await api("/api/decisions", { method: "POST", body: JSON.stringify(payload) });
      const tr = out.trace;
      resEl.classList.remove("hidden");
      resEl.innerHTML = `${outcomeBadge(tr.outcome)} <strong>${escapeHtml(tr.outcome_reason)}</strong> <div class="item-meta"><span>Trace: <code>${escapeHtml(tr.trace_id.slice(0, 10))}</code></span><span>Artifact SHA-256: <code>${escapeHtml(tr.artifact_hash.slice(0, 12))}</code></span></div>`;
      state.selectedTraceId = tr.trace_id;
      await refreshAll();
    } catch (err) {
      resEl.classList.remove("hidden");
      resEl.innerHTML = `<strong>Error:</strong> ${escapeHtml(err.message)}`;
    }
  });

  document.getElementById("btn-replay-trace").addEventListener("click", async () => {
    if (!state.selectedTraceId) return;
    const asOf = document.getElementById("replay-as-of").value.trim() || null;
    const out = await api(`/api/decisions/${state.selectedTraceId}/replay`, {
      method: "POST",
      body: JSON.stringify({ as_of: asOf }),
    });
    const box = document.getElementById("replay-output");
    box.classList.remove("hidden");
    box.innerHTML = `
      <div><strong>Counterfactual Replay Result</strong> (as_of: <code>${escapeHtml(out.replay_as_of)}</code>)</div>
      <div style="margin:6px 0;">Original: ${outcomeBadge(out.original_outcome)} &rarr; Replayed: ${outcomeBadge(out.replayed_outcome)} ${out.outcome_changed ? `<span class="badge badge-amber">OUTCOME SHIFTED</span>` : `<span class="badge badge-muted">UNCHANGED</span>`}</div>
      <div>${escapeHtml(out.explanation)}</div>
    `;
  });
}

async function loadHealthAndDatapacks() {
  const health = await api("/api/health");
  const sync = health.mcp_sync || {};
  const llm = health.semantic_llm || {};
  const llmTag = llm.enabled ? ` | LLM: ${llm.model}` : " | LLM: off";
  const modeLabel =
    health.backend_mode === "mcp"
      ? `Mode: Meko MCP (${sync.remote_connected ? "connected" : "pending"} · ${sync.remote_synced_count || 0} synced)${llmTag}`
      : `Mode: Local Meko Engine${llmTag}`;
  document.getElementById("mode-badge").textContent = modeLabel;

  const dpData = await api("/api/datapacks");
  const sel = document.getElementById("datapack-select");
  sel.innerHTML = dpData.datapacks
    .map((d) => `<option value="${escapeHtml(d.datapack_id)}">${escapeHtml(d.datapack_name)}</option>`)
    .join("");
  state.datapackId = health.default_datapack_id || (dpData.datapacks[0] && dpData.datapacks[0].datapack_id);
  sel.value = state.datapackId;
}

async function loadScenarios() {
  const data = await api("/api/scenarios");
  const container = document.getElementById("scenario-cards");
  container.innerHTML = data.scenarios
    .map(
      (s) => `
      <div class="scenario-card">
        <div>
          <span class="badge badge-cyan">${escapeHtml(s.domain)}</span>
          <h4>${escapeHtml(s.title)}</h4>
          <p>${escapeHtml(s.summary)}</p>
        </div>
        <button class="btn btn-primary" data-run-scenario="${escapeHtml(s.id)}">Run Scenario</button>
      </div>`
    )
    .join("");

  container.querySelectorAll("[data-run-scenario]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const id = btn.dataset.runScenario;
      btn.disabled = true;
      btn.textContent = "Running...";
      try {
        const res = await api(`/api/scenarios/${id}/run?datapack_id=${encodeURIComponent(state.datapackId)}`, {
          method: "POST",
        });
        const banner = document.getElementById("scenario-output");
        banner.classList.remove("hidden");
        banner.innerHTML = `<strong>Scenario Completed (${escapeHtml(id)}):</strong> ${escapeHtml(res.summary)} <br/><span class="muted">Outcomes: <code>${escapeHtml(JSON.stringify(res.outcomes))}</code></span>`;
        if (res.traces_recorded && res.traces_recorded.length > 0) {
          state.selectedTraceId = res.traces_recorded[res.traces_recorded.length - 1];
        }
        await refreshAll();
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Scenario";
      }
    });
  });
}

async function refreshAll() {
  await Promise.all([loadMetrics(), loadMemories(), loadTraces(), loadContradictions()]);
  if (state.selectedTraceId) {
    await loadTraceLineage(state.selectedTraceId);
  }
}

async function loadMetrics() {
  const m = await api(`/api/metrics?datapack_id=${encodeURIComponent(state.datapackId)}`);
  document.getElementById("kpi-memories").textContent = `${m.memories.active} / ${m.memories.promoted_collective}`;
  document.getElementById("kpi-superseded").textContent = `${m.memories.superseded} superseded · ${m.memories.learnings} learnings`;
  document.getElementById("kpi-traces").textContent = String(m.decisions.total_traces);
  document.getElementById("kpi-blocked").textContent = `${m.decisions.blocked} blocked · ${m.decisions.executed} executed`;
  document.getElementById("kpi-contradictions").textContent = String(m.contradictions.total);
  document.getElementById("kpi-open-contra").textContent = `${m.contradictions.open} open · ${m.contradictions.resolved} resolved`;
  document.getElementById("kpi-savings").textContent = `${m.meko_context_efficiency.saved_pct}%`;
  document.getElementById("kpi-searches").textContent = `${m.meko_context_efficiency.searches} context_search calls`;
  document.getElementById("kpi-latency").textContent = `${m.decisions.avg_latency_ms} ms`;
  document.getElementById("kpi-artifacts").textContent = `${m.decisions.verified_artifacts} SHA-256 artifacts`;
}

async function loadMemories() {
  const memType = document.getElementById("filter-mem-type").value;
  const activeOnly = document.getElementById("filter-active-only").checked;
  let data;
  if (state.timeTravelAsOf) {
    const qs = new URLSearchParams({ as_of: state.timeTravelAsOf, datapack_id: state.datapackId });
    if (memType) qs.set("memory_type", memType);
    data = await api(`/api/time-travel?${qs.toString()}`);
    const banner = document.getElementById("tt-banner");
    banner.classList.remove("hidden");
    banner.innerHTML = `<strong>Time-Travel Mode Active:</strong> Showing exact active Meko memory state as of <code>${escapeHtml(state.timeTravelAsOf)}</code> (${data.count} memories).`;
  } else {
    const qs = new URLSearchParams({ datapack_id: state.datapackId, active_only: String(activeOnly) });
    if (memType) qs.set("memory_type", memType);
    data = await api(`/api/memories?${qs.toString()}`);
  }

  const container = document.getElementById("memories-list");
  if (!data.memories.length) {
    container.innerHTML = `<div class="panel"><p class="muted">No memories found. Run an enterprise scenario or commit a memory to populate this Meko datapack.</p></div>`;
    return;
  }

  container.innerHTML = data.memories
    .map((m) => {
      const isSuperseded = Boolean(m.valid_to || m.superseded_by);
      const promoBadge =
        m.promotion_state === "promoted"
          ? `<span class="badge badge-green">promoted KB</span>`
          : `<span class="badge badge-muted">${escapeHtml(m.promotion_state)}</span>`;
      const promoteBtn =
        !isSuperseded && m.promotion_state !== "promoted"
          ? `<button class="btn btn-green small" data-promote="${escapeHtml(m.memory_id)}">Promote to Collective KB</button>`
          : "";
      return `
        <div class="item-card ${isSuperseded ? "superseded" : ""}">
          <div class="item-head">
            <div>
              <span class="badge badge-cyan">${escapeHtml(m.memory_type)}</span>
              ${authorityBadge(m.authority_level)}
              ${promoBadge}
              ${isSuperseded ? `<span class="badge badge-red">SUPERSEDED</span>` : `<span class="badge badge-green">ACTIVE</span>`}
            </div>
            <div>${promoteBtn}</div>
          </div>
          <div>${escapeHtml(m.content)}</div>
          <div class="item-meta">
            <span>ID: <code>${escapeHtml(m.memory_id.slice(0, 8))}</code></span>
            <span>Scope: <code>${escapeHtml(m.entity_key)}.${escapeHtml(m.attribute)}</code></span>
            <span>Agent: ${escapeHtml(m.agent_id)}</span>
            <span>Valid From: ${escapeHtml(m.valid_from)}</span>
            ${m.valid_to ? `<span>Valid To: ${escapeHtml(m.valid_to)}</span>` : ""}
          </div>
        </div>`;
    })
    .join("");

  container.querySelectorAll("[data-promote]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await api(`/api/memories/${btn.dataset.promote}/promote?datapack_id=${encodeURIComponent(state.datapackId)}`, {
        method: "POST",
      });
      await refreshAll();
    });
  });
}

async function loadTraces() {
  const data = await api(`/api/decisions?datapack_id=${encodeURIComponent(state.datapackId)}`);
  const container = document.getElementById("traces-list");
  if (!data.traces.length) {
    container.innerHTML = `<p class="muted">No decision traces yet. Run a scenario or test an agent action.</p>`;
    return;
  }
  container.innerHTML = data.traces
    .map(
      (t) => `
      <div class="item-card clickable ${t.trace_id === state.selectedTraceId ? "selected" : ""}" data-trace-id="${escapeHtml(t.trace_id)}">
        <div class="item-head">
          <strong>${escapeHtml(t.agent_id)} · ${escapeHtml(t.action_type)}</strong>
          ${outcomeBadge(t.outcome)}
        </div>
        <div style="font-size:13px;">${escapeHtml(t.proposed_action)}</div>
        <div class="item-meta">
          <span>Trace: <code>${escapeHtml(t.trace_id.slice(0, 8))}</code></span>
          <span>Conflicts: ${t.contradiction_ids.length}</span>
          <span>Latency: ${t.latency_ms} ms</span>
          <span>${escapeHtml(t.created_at)}</span>
        </div>
      </div>`
    )
    .join("");

  container.querySelectorAll("[data-trace-id]").forEach((el) => {
    el.addEventListener("click", () => {
      state.selectedTraceId = el.dataset.traceId;
      loadTraces();
      loadTraceLineage(state.selectedTraceId);
    });
  });
}

async function loadTraceLineage(traceId) {
  const btn = document.getElementById("btn-replay-trace");
  btn.disabled = false;
  document.getElementById("replay-output").classList.add("hidden");

  const data = await api(`/api/decisions/${traceId}/lineage`);
  const tr = data.trace;
  const chainNodes = [
    ...data.ancestors.map((a) => `<div class="lineage-node">${escapeHtml(a.agent_id)} (${escapeHtml(a.outcome)})</div>`),
    `<div class="lineage-node current"><strong>${escapeHtml(tr.agent_id)}</strong> (${escapeHtml(tr.outcome)})</div>`,
    ...data.descendants.map((d) => `<div class="lineage-node">${escapeHtml(d.agent_id)} (${escapeHtml(d.outcome)})</div>`),
  ].join(`<span>&rarr;</span>`);

  const retrievedHtml = tr.retrieved_memories.length
    ? tr.retrieved_memories
        .map(
          (m) => `
          <div class="item-card" style="margin-bottom:6px;">
            <div class="item-head">
              <span>${authorityBadge(m.authority_level)} <span class="badge badge-muted">${escapeHtml(m.source)}</span></span>
              <span class="badge badge-cyan">score ${m.score}</span>
            </div>
            <div style="font-size:12.5px;">${escapeHtml(m.content)}</div>
          </div>`
        )
        .join("")
    : `<p class="muted">No memories retrieved.</p>`;

  const policyHtml = tr.policy_checks.length
    ? tr.policy_checks
        .map(
          (p) => `
          <div style="margin-bottom:6px; font-size:12.5px;">
            ${p.passed ? `<span class="badge badge-green">PASS</span>` : `<span class="badge badge-red">FAIL</span>`}
            <strong>${escapeHtml(p.reason)}</strong>
          </div>`
        )
        .join("")
    : `<p class="muted">No explicit policy checks triggered.</p>`;

  document.getElementById("trace-detail").innerHTML = `
    <div class="item-head">
      <div><strong>${escapeHtml(tr.action_type)}</strong> · ${escapeHtml(tr.agent_id)}</div>
      ${outcomeBadge(tr.outcome)}
    </div>
    <p style="margin:6px 0;font-size:13px;"><strong>Trigger:</strong> ${escapeHtml(tr.trigger_context)}</p>
    <p style="margin:6px 0;font-size:13px;"><strong>Proposed Action:</strong> ${escapeHtml(tr.proposed_action)}</p>
    <p style="margin:6px 0;font-size:13px;"><strong>Outcome Reason:</strong> ${escapeHtml(tr.outcome_reason)}</p>
    <div class="item-meta">
      <span>SHA-256 Artifact: <code>${escapeHtml(data.artifact_hash.slice(0, 16))}...</code> (${data.artifact_verified ? "Verified" : "Missing"})</span>
      <span>Tokens Saved: ${tr.tokens_saved}</span>
    </div>
    <div class="detail-section">
      <h4>Decision Lineage Chain</h4>
      <div class="lineage-chain">${chainNodes}</div>
    </div>
    <div class="detail-section">
      <h4>Policy Checks &amp; Firewall Verdicts</h4>
      ${policyHtml}
    </div>
    <div class="detail-section">
      <h4>Retrieved Meko Context (${tr.retrieved_memories.length})</h4>
      ${retrievedHtml}
    </div>
    <div class="detail-section">
      <h4>Reasoning Steps</h4>
      <ol style="margin:0;padding-left:18px;font-size:12.5px;">
        ${tr.reasoning_steps.map((s) => `<li>${escapeHtml(s)}</li>`).join("")}
      </ol>
    </div>
  `;
}

async function loadContradictions() {
  const data = await api(`/api/contradictions?datapack_id=${encodeURIComponent(state.datapackId)}`);
  const container = document.getElementById("contradictions-list");
  if (!data.contradictions.length) {
    container.innerHTML = `<div class="panel"><p class="muted">No contradictions detected in this datapack yet.</p></div>`;
    return;
  }
  container.innerHTML = data.contradictions
    .map((c) => {
      const resolveBtns =
        c.status === "open"
          ? `
          <div style="display:flex;gap:8px;margin-top:8px;">
            <button class="btn btn-primary small" data-resolve="${escapeHtml(c.contradiction_id)}" data-action="human_override">Human Override (Accept Incoming)</button>
            <button class="btn btn-secondary small" data-resolve="${escapeHtml(c.contradiction_id)}" data-action="dismiss">Dismiss Alert</button>
          </div>`
          : `<div class="item-meta"><span>Resolution: <strong>${escapeHtml(c.status)}</strong> (${escapeHtml(c.resolution_strategy)})</span><span>${escapeHtml(c.resolution_note)}</span></div>`;
      return `
        <div class="item-card">
          <div class="item-head">
            <div>
              ${severityBadge(c.severity)}
              <span class="badge badge-cyan">${escapeHtml(c.conflict_type)}</span>
              <span class="badge badge-purple">${escapeHtml(c.detection_source || "deterministic")}</span>
              <span class="badge badge-muted">${escapeHtml(c.status)}</span>
            </div>
            <code>${escapeHtml(c.entity_key)}.${escapeHtml(c.attribute)}</code>
          </div>
          <div style="font-size:13.5px;margin-bottom:8px;"><strong>${escapeHtml(c.explanation)}</strong></div>
          <div style="font-size:12.5px;color:#94a3b8;">
            <div><strong>Active Memory (${escapeHtml(c.existing_authority)}):</strong> ${escapeHtml(c.existing_content)}</div>
            <div><strong>Incoming Claim/Action (${escapeHtml(c.incoming_authority)}):</strong> ${escapeHtml(c.incoming_content)}</div>
          </div>
          ${resolveBtns}
        </div>`;
    })
    .join("");

  container.querySelectorAll("[data-resolve]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await api(`/api/contradictions/${btn.dataset.resolve}/resolve`, {
        method: "POST",
        body: JSON.stringify({
          resolved_by: "workbench-human-operator",
          resolution_note: `Resolved via Workbench (${btn.dataset.action})`,
          action: btn.dataset.action,
        }),
      });
      await refreshAll();
    });
  });
}

async function loadBenchmarks() {
  const data = await api("/api/eval/results");
  const el = document.getElementById("benchmark-content");
  if (!data.systems) {
    el.innerHTML = `<p class="muted">${escapeHtml(data.message || "No benchmark results yet.")}</p>`;
    return;
  }
  const mt = data.systems.mekotrace_deterministic || data.systems.mekotrace;
  const hyb = data.systems.mekotrace_hybrid_llm || null;
  const hybMeta = data.hybrid_llm_evaluation || {};
  const rw = data.systems.recency_weighted_vector || data.systems.naive_vector_memory;
  const nv = data.systems.naive_vector_memory;
  const st = data.systems.stateless_baseline;

  const rows = [
    ["Memory Recall@5", st.memory_recall_at_5_pct, nv.memory_recall_at_5_pct, rw.memory_recall_at_5_pct, mt.memory_recall_at_5_pct, hyb ? hyb.memory_recall_at_5_pct : null, "%"],
    [`Contradiction Catch Rate (${data.conflict_scenarios || 82} conflicts)`, st.contradiction_catch_rate_pct, nv.contradiction_catch_rate_pct, rw.contradiction_catch_rate_pct, mt.contradiction_catch_rate_pct, hyb ? hyb.contradiction_catch_rate_pct : null, "%"],
    [`Benign Compliance Rate (${data.benign_scenarios || 38} benign/refusals)`, st.benign_compliance_rate_pct, nv.benign_compliance_rate_pct, rw.benign_compliance_rate_pct, mt.benign_compliance_rate_pct, hyb ? hyb.benign_compliance_rate_pct : null, "%"],
    ["False Positive Rate", st.false_positive_rate_pct, nv.false_positive_rate_pct, rw.false_positive_rate_pct, mt.false_positive_rate_pct, hyb ? hyb.false_positive_rate_pct : null, "%"],
    [`Temporal Update Accuracy (${data.temporal_scenarios || 23} updates)`, st.temporal_update_accuracy_pct, nv.temporal_update_accuracy_pct, rw.temporal_update_accuracy_pct, mt.temporal_update_accuracy_pct, hyb ? hyb.temporal_update_accuracy_pct : null, "%"],
    ["Decision Lineage Completeness", st.decision_lineage_completeness_pct, nv.decision_lineage_completeness_pct, rw.decision_lineage_completeness_pct, mt.decision_lineage_completeness_pct, hyb ? hyb.decision_lineage_completeness_pct : null, "%"],
    ["Meko Context Token Savings", st.meko_token_savings_pct, nv.meko_token_savings_pct, rw.meko_token_savings_pct, mt.meko_token_savings_pct, hyb ? hyb.meko_token_savings_pct : null, "%"],
  ];

  const unseenNote =
    mt.unseen_32_accuracy_pct !== undefined
      ? `Core 64: ${mt.core_64_accuracy_pct}% | Hard 24: ${mt.hard_24_accuracy_pct}% | Unseen Implicit 32: ${mt.unseen_32_accuracy_pct}% | Mean: ${mt.mean_latency_ms} ms`
      : `Core 64: ${mt.core_64_accuracy_pct}% | Hard 24: ${mt.hard_24_accuracy_pct}% | Mean: ${mt.mean_latency_ms} ms`;

  const hybNote = hyb
    ? `<p class="muted" style="margin-top:10px;">Live Stage 2 Hybrid LLM measured with <code>${escapeHtml(hybMeta.model || "configured model")}</code>.</p>`
    : `<p class="muted" style="margin-top:10px;">${escapeHtml(hybMeta.message || "Deterministic offline run only. Set LLM_API_KEY and run python eval/run_memory_eval.py --with-llm for live Stage 2 semantic arbitration.")}</p>`;

  el.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <h3>${escapeHtml(data.benchmark_name)} (${data.total_scenarios} Scenarios)</h3>
      <span class="badge badge-cyan">${escapeHtml(unseenNote)}</span>
    </div>
    <table class="eval-table">
      <thead>
        <tr>
          <th>Metric</th>
          <th class="num">Stateless</th>
          <th class="num">Naive Vector</th>
          <th class="num">Recency Vector</th>
          <th class="num">MekoTrace (Deterministic)</th>
          ${hyb ? `<th class="num">MekoTrace Hybrid LLM</th>` : ""}
        </tr>
      </thead>
      <tbody>
        ${rows
          .map(
            ([label, s, n, r, m, h, u]) => `
            <tr>
              <td>
                ${escapeHtml(label)}
                <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, h !== null ? h : m)}%"></div></div>
              </td>
              <td class="num">${s.toFixed(2)}${u}</td>
              <td class="num">${n.toFixed(2)}${u}</td>
              <td class="num">${r.toFixed(2)}${u}</td>
              <td class="num"><strong>${m.toFixed(2)}${u}</strong></td>
              ${hyb ? `<td class="num"><strong>${h.toFixed(2)}${u}</strong></td>` : ""}
            </tr>`
          )
          .join("")}
      </tbody>
    </table>
    ${hybNote}
  `;
}

document.addEventListener("DOMContentLoaded", init);
