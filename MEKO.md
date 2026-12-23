# Meko datapacks — MekoTrace

This repository follows the [YugabyteDB Meko](https://github.com/yugabyte/meko) datapack convention.
Agents interacting with MekoTrace read and write governed operational memory, shared policies,
decision traces, and immutable audit artifacts inside dedicated Meko datapacks.

| Datapack | Purpose |
|---|---|
| `mekotrace-enterprise-ops` | Primary operational context graph: typed episodic, semantic, procedural, and policy memories across FinOps, SRE, Compliance, and Support agents. |
| `mekotrace-eval-benchmark` | Isolated deterministic evaluation workspace used by `eval/run_memory_eval.py` to measure recall, contradiction catch rate, temporal accuracy, and lineage completeness. |

## Connecting Meko Cloud or Local Meko

Set the following environment variables (see `.env.example`) to route MekoTrace's MCP client
directly to [Meko Cloud](https://cloud.mekodata.ai) or a local `meko` binary:

```bash
export MEKO_MODE=mcp
export MEKO_MCP_URL=https://mcp.mekodata.ai/mcp   # or http://127.0.0.1:7777/mcp
export MEKO_API_KEY=<your-meko-token>
```

MekoTrace speaks Meko's native Streamable HTTP MCP protocol (`/mcp`) using the official tool surface:
`datapack_create`, `datapack_list`, `memory_add`, `memory_search`, `memory_get_all`, `memory_update`,
`memory_promote`, `context_search`, `conversation_create`, `conversation_add_message`, `artifact_put`,
and `artifact_get`.
