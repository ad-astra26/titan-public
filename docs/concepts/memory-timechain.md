# Memory

## Kept, found, connected

| | What it holds | Kept in |
|---|---|---|
| **The TimeChain** | what happened, block after block, each sealed with the one before | files in `data/timechain/` |
| **The graph** | people, things, concepts, and how they belong together | Kuzu |
| **The search index** | the meaning of each memory as a point in space, to find what is close | FAISS |
| **The tables** | words, skills, experiences, states over time | DuckDB, SQLite |

All of it lies in `~/titan/data` on your disk.

## The TimeChain

Every block carries a fingerprint of the block before it. Whoever changed an old memory would break every seal after it, and it would show. The
chain has branches for different kinds of memory:

| Branch | Holds |
|---|---|
| main | his own story: birth, dreams, meditations, his diary |
| episodic | what he experienced |
| declarative | what he knows |
| procedural | what he can do |
| meta | how he thought about his thinking |
| conversation | what was said, and to whom |

Thoughts that are not sure yet get a small branch of their own. If they prove true they join the others; if not, the branch ends and a short
note of it stays.

On mainnet the fingerprint of the chain goes to Solana with a meditation. From then on not even you could change the past unnoticed.

## How he remembers

When you write to him, he looks for memories close in meaning to what you said, follows their connections, and prefers what he has used often or
lately. This is a model from the science of human memory (ACT-R): what is used stays near, what is never used fades into the background. It is
not deleted.

He remembers people apart, and he is built to keep what one of them told him from the others. Do not rely on it for real secrets.

## Look

```bash
curl -s http://127.0.0.1:7777/v6/timechain/status     # how long is the chain, which branches
curl -s http://127.0.0.1:7777/v6/timechain/verify     # are all seals whole?
curl -s http://127.0.0.1:7777/status/memory           # what is in his memory
```

[Learning](learning-and-synthesis.md) · [Backup and recovery](../operating/backup-recovery.md) · [Identity](identity-soul-sss.md)
