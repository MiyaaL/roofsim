# RoofSim Multi-Agent Collaborative Development Constitution (`AGENTS.md`)

This repository uses a strict **4-Agent GitHub-Driven Collaborative Workflow** to keep architecture coherent, prevent merge conflicts, and guarantee that every defect or feature lands with independent verification.

---

## 1. Agent Roster & Responsibilities

| Agent | Role | Owns | Must NOT Do |
| :--- | :--- | :--- | :--- |
| **Agent A** | **Orchestrator / Tech Lead** (`role:manager`) | `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`, Milestones, Epic/Task Issue breakdown, cross-module schema arbitration, final PR merge to `main`, cycle-breaking when an Issue bounces >2 rounds. | Do NOT push feature/fix code directly to `main`; do NOT self-verify Agent C's code on behalf of Agent D. |
| **Agent B** | **QA & Test Runner** (`role:qa`) | `tests/**`, structural model coverage matrix (Dense GQA / Sparse MoE / MLA-Sparse / VLM), regression suites, schema & invariant checks. Runs tests and files structured **GitHub Issues** for every failure, numerical drift, or coverage gap. | Do NOT edit `src/roofsim/**` implementation code; do NOT close Issues before verified PR merge. |
| **Agent C** | **Implementer / Fixer** (`role:dev`) | Feature/fix branches (`feat/issue-<id>-<slug>`, `fix/issue-<id>-<slug>`) in isolated git worktrees. Claims `status:ready-for-dev` Issues, performs root-cause analysis, implements changes + unit tests, pushes branch, and requests verification. | Do NOT push directly to `main`; do NOT open the final verified PR or bypass Agent D's review. |
| **Agent D** | **Verifier & PR Gatekeeper** (`role:verifier`) | Independent branch checkout, reproduction of Agent B's failing case, full test & lint regression, architecture/schema conformance audit. Rejects back to Agent C with actionable defects OR opens the **linked PR (`Closes #<id>`)** with verification evidence. | Do NOT rewrite large chunks of Agent C's code directly (return to C to preserve clean ownership); do NOT self-merge to `main` without Agent A / human sign-off. |

---

## 1.5 Default Agent Runtime & Model Binding

Pinned team defaults live in `configs/agents/agents.default.json` (tracked), while machine-specific paths and private tokens live strictly in `configs/agents/agents.local.json` (**gitignored — NEVER commit**; template at `configs/agents/agents.local.example.json`):

- **MaaS Endpoint**: `https://maas-api.x2robot.com/` (single-line `maas_base_url`)
- **Agent A (Manager)**: Defaults to the user's **current active session** (`backend = current_session`)
- **Agent B (QA / Test Runner)**: Local Claude Code → MaaS **DeepSeek** (`deepseek-v4.1-flash-1017`)
- **Agent C (Implementer / Fixer)**: Local Claude Code → MaaS **DeepSeek** (`deepseek-v4.1-flash-1017`)
- **Agent D (Independent Verifier & PR)**: Local Claude Code → MaaS **Kimi** (`kimi-k3.1-pro`) — cross-model audit against Agent C
- **Launcher & Diagnostics**:
  - `python3 scripts/agent_runner.py show` (secrets strictly redacted)
  - `python3 scripts/agent_runner.py doctor`
  - `python3 scripts/agent_runner.py run agent_b|agent_c|agent_d --task "..." [--worktree <dir>] [-p]`
  - **Issue auto-hydration** (GitHub Issue is the single source of truth):
    `python3 scripts/agent_runner.py run agent_c --issue 8 -p --receipt --worktree ../.roofsim-worktrees/wt-issue-8`
    - `--issue <N>` fetches the Issue title/body/labels + the last `--comment-limit` review comments and builds a role-appropriate prompt (dev/fix for B/C, independent verification + `Closes #<N>` PR for D).
    - `--task "..."` is still honoured and is prepended to the auto-hydrated context.
    - `-p/--print` always sets `stdin=subprocess.DEVNULL` so parent scripts never lose their piped stdin.
    - `--receipt` prints a compact (< 15 lines) structured receipt (`issue`, `agent`, `status`, `branch`, `commit_sha`, `files_changed`, `tests_passed`, `pr_url`, `log_path`, `blockers`, secrets redacted) while the full transcript is written to `--log-dir` (default `/tmp/roofsim-agent-logs`).
- **Deterministic Wave Orchestrator** (`scripts/wave_runner.py`):
  - `python3 scripts/wave_runner.py --issues 3,4` or `--label status:ready-for-dev`
  - Creates/resets `wt-issue-<N>`, runs the dev agent (B for QA-only `type:test-gap`/`area:qa` issues, else C), then a clean detached `verify-issue-<N>` worktree for Agent D.
  - On `status:changes-requested` it loops back to the dev agent (auto-hydrating the latest verifier comments) up to `--max-bounces` (default 2); on exhaustion or fatal error it adds `needs:manager-arbitration` and halts that issue.
  - Prints one Wave Summary table (`issue | agent | branch | bounces | status | high_risk | pr_url | log_path`); `--summary-json <path>` writes the records. `--dry-run` previews without executing agents.
  - **`wave_runner.py` NEVER merges PRs.** Agent A / human retains the merge gate.

---

## 2. Issue & PR State Machine

All work is tracked via GitHub Issues, Labels (`.github/labels.json`), Branches, and Pull Requests:

```text
[Agent A creates Milestone/Task Issue]   OR   [Agent B detects failure & opens Bug/Gap Issue]
                │                                                    │
                └──────────────────────────┬─────────────────────────┘
                                           ▼
                                  status:ready-for-dev
                                           │  (Agent C claims via comment + label switch)
                                           ▼
                                   status:in-progress
                                           │  (Agent C implements on isolated branch, pushes, posts self-test log)
                                           ▼
                                 status:ready-for-review
                                           │  (Agent D independently checks out branch & verifies)
                         ┌─────────────────┴─────────────────┐
                         ▼ (Defects found)                   ▼ (All checks pass)
             status:changes-requested                  status:verified
             (Agent D posts checklist;                 (Agent D opens linked PR with
              back to Agent C. >2 loops                 "Closes #<id>" & evidence table)
              triggers Agent A arbitration)                          │
                                                                     ▼
                                                        [Agent A / Human merges PR]
                                                                     │
                                                                     ▼
                                                        [Agent B runs post-merge regression]
```

---

## 3. Branching, Worktree & Commit Conventions

1. **Main Branch Protection**: `main` is always green and merge-only via verified PRs.
2. **Isolated Worktrees**: Agent C and Agent D MUST operate in separate git worktrees (or Swarm `workspace: "share"`) so file edits, test artifacts, and checkouts never collide.
3. **Branch Naming**:
   - Features: `feat/issue-<num>-<short-kebab-slug>`
   - Bug fixes: `fix/issue-<num>-<short-kebab-slug>`
   - Tests/QA: `test/issue-<num>-<short-kebab-slug>`
   - Docs/Infra: `chore/issue-<num>-<short-kebab-slug>`
4. **Conventional Commits**:
   - `feat(ir): add canonical MLA attention attributes`
   - `fix(cost): handle dequantization fallback for FP4 weights on SM90`
   - `test(qa): add mini Sparse MoE structural coverage case`
   - `docs(arch): document Layer-Template Folding contract`

---

## 4. Standard GitHub Operations Tooling (`scripts/gh_ops.py`)

All four agents should interact with GitHub through the unified script `scripts/gh_ops.py` (which uses `gh` CLI when available, and automatically falls back to GitHub REST API via `GITHUB_TOKEN`, with `--dry-run` support for local validation):

- **Agent A**:
  - `python scripts/gh_ops.py sync-labels` — create/update standard labels from `.github/labels.json`
  - `python scripts/gh_ops.py create-issue --type feature --area ir --priority p0 --title "..." --body-file ...`
  - `python scripts/gh_ops.py status` — view board summary by `status:*` label
- **Agent B**:
  - `python scripts/gh_ops.py create-issue --type bug --area cost-model --priority p1 --ready --title "..." --body-file ...`
- **Agent C**:
  - `python scripts/gh_ops.py claim-issue --issue 12 --agent agent-c --branch fix/issue-12-foo`
  - `python scripts/gh_ops.py mark-review --issue 12 --branch fix/issue-12-foo --summary "..."`
- **Agent D**:
  - `python scripts/gh_ops.py request-changes --issue 12 --reason-file ...`
  - `python scripts/gh_ops.py open-pr --issue 12 --head fix/issue-12-foo --base main --title "..." --body-file ...`

---

## 5. Verification Bar (Agent D Checklist)

Before Agent D opens a PR for any Issue, ALL items must pass:
1. Original reproduction case from the Issue now passes cleanly.
2. Full test suite passes (`python -m unittest discover -s tests` and/or `pytest`).
3. JSON Schemas (`schemas/*.schema.json`) and sample configs (`configs/**/*.json`) validate cleanly.
4. No architecture boundary violations (e.g., core simulation engine must NOT introduce hard runtime dependency on PyTorch or GPU drivers; model-specific hacks must NOT leak into canonical IR).
5. PR description includes `Closes #<issue_id>`, root cause, change summary, and exact command outputs.

---

## 6. Escalation, Deadlock Prevention & Risk-Tiered Merge Policy

- If an Issue bounces between Agent C and Agent D **more than 2 times** (`status:changes-requested` count >= 2), Agent D MUST add label `needs:manager-arbitration` and ping **Agent A**. `wave_runner.py` enforces this automatically (`--max-bounces`, default 2).
- Any change to `schemas/*.schema.json` or core `SimGraph` dataclass fields requires explicit sign-off from **Agent A** before merge.

**Risk-tiered merge policy (Agent A gate):**
| Tier | Trigger | Policy |
| :--- | :--- | :--- |
| **High-risk** | PR touches `schemas/*.schema.json` or `docs/ARCHITECTURE.md` | Requires explicit **Agent A + human** sign-off. `wave_runner.py` sets `high_risk=YES` and never merges it. |
| **Low-risk** | Verified PR that does not touch the high-risk paths | Agent A may merge after reviewing the compact receipt/verification evidence. |
| **Never** | Anything | No agent or `wave_runner.py` auto-merges to `main`; the merge gate is always Agent A / human. |

---

## 7. Framework- and recipe-neutral core

RoofSim's core must stay **framework- and recipe-neutral**: it may face many serving frameworks and operator recipes.

- **Rule**: knowledge about a specific framework (vLLM, SGLang, TRT-LLM, …), kernel library (DeepGEMM, FlashInfer, DeepEP, …), model family, fusion preset, or quantisation / operator recipe belongs in **data** (versioned files under `configs/`) or in a **pluggable adapter registered by name** — never in a core code path. Adding a framework or recipe must need no change under `src/roofsim/{ir,passes,cost,engine,hardware,des}`.
- **Violations**: framework / kernel-library / model-family names as identifiers, string literals, defaults, `if framework == ...` branches, dict keys or registry entries in `src/roofsim/**`; quantisation recipes or dequant paths as Python constants; closed schema enums that reject a new framework or recipe.
- **Where it goes instead**: JSON rule packs / presets / recipes under `configs/`, loaded by a generic, name-keyed registry; tests and fixtures may name frameworks freely.
- **Guard**: `tests/test_framework_neutrality.py` (stdlib, runs in CI) scans `src/roofsim/**/*.py` code tokens (not comments/docstrings) for a maintained word list. Existing hits live in a shrink-only allow-list keyed by file + identifier with the Issue that removes them; a **new** hit fails the suite, and so does an allow-listed hit that has disappeared (delete its entry). Never extend the allow-list to land a feature.
