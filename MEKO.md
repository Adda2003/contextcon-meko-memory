# Meko Datapacks: MekoTrace

This repository follows the [YugabyteDB Meko](https://github.com/yugabyte/meko) datapack convention.
Agents interacting with MekoTrace read and write operational memory, shared policies,
decision traces, and SHA-256 audit artifacts inside dedicated Meko datapacks.

| Datapack | Purpose |
|---|---|
| `mekotrace-enterprise-ops` | Default operational context graph (`MEKO_DEFAULT_DATAPACK`): typed episodic, semantic, procedural, and policy memories across FinOps, SRE, Compliance, and Support agents. |
| `mekotrace-eval-benchmark` | Isolated evaluation workspace used by `eval/run_memory_eval.py` across 120 scenarios (64 Core, 24 Hard Adversarial, 32 Unseen Implicit) to measure recall, contradiction catch rate, temporal accuracy, and lineage completeness. |

## Connecting Meko Cloud or Local Meko

Set the following variables in `.env` (see `.env.example`) or your shell to route MekoTrace's MCP client
to [Meko Cloud](https://cloud.mekodata.ai) or a local `meko` binary:

```bash
export MEKO_MODE=mcp
export MEKO_MCP_URL=https://mcp.mekodata.ai/mcp   # or http://127.0.0.1:7777/mcp
export MEKO_API_KEY=<your-meko-token>
export MEKO_DEFAULT_DATAPACK=mekotrace-enterprise-ops
```

Verify live Meko Cloud connectivity end-to-end (handshake, datapack create, write + promote, recall, conflict resolution, and SHA-256 audit replay) with one command:

```bash
python scripts/verify_live_meko.py
```

MekoTrace speaks Meko's native Streamable HTTP MCP protocol (`/mcp`) using the official `yugabyte/meko` tool surface:
`datapack_create`, `datapack_list`, `datapack_update`, `memory_add`, `memory_search`,
`memory_promote`, `context_search`, `conversation_create`, `conversation_add_message`, `artifact_put`,
and `artifact_get`.
