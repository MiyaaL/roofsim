# RoofSim 4-Agent GitHub Collaborative Playbook

This playbook defines the concrete operational procedures and prompt briefs for **Agent A (Manager)**, **Agent B (QA/Tester)**, **Agent C (Implementer)**, and **Agent D (Verifier & PR Submitter)**.

---

## 1. Prerequisites for Live GitHub Sync

Once you create the remote repository on GitHub (e.g., `https://github.com/<owner>/roofsim.git`):

```bash
cd C:\Users\Administrator\Desktop\codes\roofsim
git remote add origin https://github.com/<owner>/roofsim.git
git push -u origin main
```

Choose **one** GitHub authentication method for `scripts/gh_ops.py`:
- **Option 1 (Recommended)**: Install GitHub CLI (`gh`) and run `gh auth login`.
- **Option 2 (Zero-CLI fallback)**: Export a Personal Access Token (`repo` scope) as environment variable `GITHUB_TOKEN`:
  ```powershell
  $env:GITHUB_TOKEN = "ghp_xxxxxxxxxxxx"
  $env:ROOFSIM_GH_REPO = "<owner>/roofsim"
  ```

Then initialize labels and Milestone M1 issues (Agent A):
```bash
python scripts/gh_ops.py sync-labels
python scripts/bootstrap_issues.py --dry-run
python scripts/bootstrap_issues.py
```

---

## 1.5 Fixed Agent Runtime Config & Launching Agents B/C/D

All agent runtime defaults are pinned in `configs/agents/agents.default.json`:
- **MaaS Base URL**: `https://maas-api.x2robot.com/`
- **Agent A**: User's current active session (`current_session`)
- **Agent B & Agent C**: Local Claude Code + `deepseek-v4.1-flash-1017`
- **Agent D**: Local Claude Code + `kimi-k3.1-pro`

Private overrides (local paths, optional `maas_auth_token`, `github_token`) go in gitignored `configs/agents/agents.local.json` (copy from `configs/agents/agents.local.example.json`). By default, MaaS authentication inherits cleanly from local `~/.claude/settings.json` without duplicating tokens into the repository.

```bash
# Inspect merged config (secrets redacted) and check health + gitignore safety
python3 scripts/agent_runner.py show
python3 scripts/agent_runner.py doctor

# Launch Agent B / C / D via local Claude Code (add -p for headless non-interactive run, --dry-run to preview)
python3 scripts/agent_runner.py run agent_b --task "Run full test suite and file GitHub Issues for any failure or coverage gap"
python3 scripts/agent_runner.py run agent_c --worktree ../roofsim-wt-issue-1 --task "Claim and implement Issue #1"
python3 scripts/agent_runner.py run agent_d --worktree ../roofsim-verify-1 --task "Independently verify Issue #1 branch and submit linked PR"
```

### Issue Auto-Hydration (`--issue`) & Compact Receipts (`--receipt`)

Instead of manually pasting an Issue body into `--task`, let the runner hydrate it from GitHub
(Issue title, body, labels, and the last `--comment-limit` review comments):

```bash
# Agent C: implement Issue #8 in its isolated worktree, headless
python3 scripts/agent_runner.py run agent_c --issue 8 -p --receipt \
  --worktree ../.roofsim-worktrees/wt-issue-8 --log-dir /tmp/roofsim-agent-logs

# Agent D: independently verify Issue #8 and open the linked PR
python3 scripts/agent_runner.py run agent_d --issue 8 -p --receipt \
  --worktree ../.roofsim-worktrees/verify-issue-8
```

- `--issue <N>` builds a role-appropriate prompt: dev/fix workflow for Agent B/C, and independent
  verification + `Closes #N` PR for Agent D. If `--task` is also supplied it is prepended.
- `-p/--print` forces `stdin=subprocess.DEVNULL`, so piped parent scripts never lose their stdin.
- `--receipt` prints a compact **< 15-line** structured receipt
  (`issue, agent, status, branch, commit_sha, files_changed, tests_passed, pr_url, log_path, blockers`,
  secrets redacted) and stores the full Claude Code transcript strictly under `--log-dir`
  (default `/tmp/roofsim-agent-logs`).

### Run Timeouts (`--timeout`) & Done-Grace Termination

- `--timeout SECONDS` caps each agent run (default `runtime.agent_timeout_s` in
  `configs/agents/agents.default.json`, 5400 s = 90 min; `0` = unlimited). On expiry the agent's
  whole process group (Claude Code + its tool subprocesses) gets SIGTERM, then SIGKILL; the receipt
  says `"status": "timeout"` and the exit code is 124.
- Headless `--issue` runs also watch the Issue: once it moves into the agent's target status
  (`ready-for-review`/`verified` for dev, `verified`/`changes-requested` for the verifier) the
  agent gets `--done-grace` seconds (default `runtime.done_grace_s`, 120 s) to exit on its own,
  then it is terminated and the run counts as successful (`"termination": "done-grace"`).

### CI Gate (`status:verified` ⇒ green CI)

CI (`.github/workflows/ci.yml`) runs on pushes to `main`, `feat/**`, `fix/**`, `test/**`,
`chore/**` and on PRs to `main`; a per-SHA `concurrency` group lets the PR run cancel the
duplicate push run for the same commit. The CI gate ignores such a cancelled `push` run whenever a
`pull_request` run exists for the same workflow and SHA (regardless of run-id order); the PR run
itself must still be `completed/success`. Every `gh` call is bounded by a timeout.

```bash
# Agent D: opens the PR, then sets status:verified ONLY if every run for the head SHA is
# completed/success (polls up to 30 min). Exit 0 = verified, 3 = CI pending, 1 = CI failed.
python3 scripts/gh_ops.py open-pr --issue 12 --head fix/issue-12-x --title "..." --body-file pr.md --wait-ci 1800
# Re-check later: re-running open-pr is idempotent (reuses the open PR, never rewrites its body),
# or use mark-verified directly:
python3 scripts/gh_ops.py mark-verified --issue 12 --head fix/issue-12-x --wait-ci 1800
# Agent A / B: post-merge check of the main run for a merge commit
python3 scripts/gh_ops.py main-ci --sha <merge-sha> --wait
```

---

## 1.6 Deterministic Wave Orchestration (`scripts/wave_runner.py`)

Agent A can offload the repetitive dev → verify → bounce loop for a whole wave of Issues:

```bash
# Preview the plan for Issues #3 and #4 (no agents launched, no network writes)
python3 scripts/wave_runner.py --issues 3,4 --dry-run

# Execute a wave selected by Issue numbers or by label
python3 scripts/wave_runner.py --issues 3,4 --parallel 2 --summary-json /tmp/wave.json
python3 scripts/wave_runner.py --label status:ready-for-dev --max-bounces 2
```

Per Issue, `wave_runner.py`:
1. Picks the dev agent — `agent_b` for QA-only (`type:test-gap` / `role:qa`+`area:qa`) Issues,
   otherwise `agent_c` — then creates/resets `wt-issue-<N>` and runs it via
   `agent_runner.py --issue <N> -p --receipt`.
2. When the Issue reaches `status:ready-for-review`, fetches `origin/<branch>` into a clean
   detached `verify-issue-<N>` worktree and runs `agent_d` (Kimi, cross-model audit).
3. On `status:changes-requested`, loops back to the dev agent (auto-hydrating Agent D's latest
   comments) until `--max-bounces` (default 2). On exhaustion or a fatal error it adds the
   `needs:manager-arbitration` label via `gh_ops` and halts that Issue cleanly.
4. On `status:verified`, records the PR URL / changed files and flags `high_risk` when
   `schemas/*.schema.json` or `docs/ARCHITECTURE.md` are touched. It re-checks the head SHA's CI
   (`--ci-wait SECONDS` to poll) and reports `ci-pending` / `ci-failed` instead of `verified`
   unless every run is `completed/success`. If Agent D's `open-pr` exited 3/1 (PR opened, CI
   pending/failed, Issue left at `status:ready-for-review`) the wave reports the same
   `ci-pending` / `ci-failed` instead of escalating; if CI has gone green meanwhile it sets
   `status:verified` through the same CI-gated `mark_verified`. An agent run that hits
   `--agent-timeout` (receipt `status: timeout`) escalates with `needs:manager-arbitration`;
   the wave's own subprocess bound is the effective agent timeout (`--agent-timeout`, else
   `runtime.agent_timeout_s`) + 300 s, unbounded only for an explicit `--agent-timeout 0`.
5. Prints one Wave Summary table for Agent A:
   `issue | agent | branch | bounces | status | high_risk | pr_url | log_path`.

**Merge policy:** `wave_runner.py` **never auto-merges**. High-risk verified PRs require explicit
Agent A + human sign-off; low-risk verified PRs may be merged by Agent A after the receipt review.

---

## 2. Step-by-Step Lifecycle of an Issue

### Step 1: Planning & Task Creation (Agent A)
- Agent A reads `docs/ROADMAP.md` and `docs/ARCHITECTURE.md`, breaks work into atomic Issues with clear acceptance criteria, and labels them `status:ready-for-dev` + `area:*` + `priority:*`.

### Step 2: Test Execution & Bug Reporting (Agent B)
- Agent B pulls latest `main` and runs the test matrix:
  ```bash
  python -m unittest discover -s tests -v
  # or once pytest is installed:
  pytest -v
  ```
- When a test fails, numerical assertion drifts, or a structural coverage gap is found, Agent B files a structured GitHub Issue using `.github/ISSUE_TEMPLATE/bug_report.yml` fields via:
  ```bash
  python scripts/gh_ops.py create-issue \
    --type bug \
    --area cost-model \
    --priority p1 \
    --ready \
    --title "[Bug] FP4 dequant fallback missing on SM90 chip profile" \
    --body-file bug_report.md
  ```

### Step 3: Claim, Isolate, Diagnose & Fix (Agent C)
1. Find open `status:ready-for-dev` issues:
   ```bash
   python scripts/gh_ops.py list-issues --label status:ready-for-dev
   ```
2. Claim the issue and create an isolated branch/worktree:
   ```bash
   python scripts/gh_ops.py claim-issue --issue 12 --agent agent-c --branch fix/issue-12-sm90-fp4
   git worktree add ../roofsim-wt-issue-12 -b fix/issue-12-sm90-fp4 origin/main
   ```
3. Diagnose root cause, implement fix + unit tests, run local checks, commit & push:
   ```bash
   git push -u origin fix/issue-12-sm90-fp4
   ```
4. Hand off to Agent D:
   ```bash
   python scripts/gh_ops.py mark-review \
     --issue 12 \
     --branch fix/issue-12-sm90-fp4 \
     --summary "Root cause: ... | Fix: ... | Local tests: 24/24 passed"
   ```

### Step 4: Independent Verification & Linked PR Submission (Agent D)
1. Watch `status:ready-for-review` issues:
   ```bash
   python scripts/gh_ops.py list-issues --label status:ready-for-review
   ```
2. Check out Agent C's branch in Agent D's own isolated worktree:
   ```bash
   git fetch origin
   git worktree add ../roofsim-verify-12 origin/fix/issue-12-sm90-fp4
   ```
3. Run independent verification:
   - Reproduce Agent B's failing test / acceptance criteria.
   - Run full regression suite (`unittest` / `pytest`), linter (`ruff`), schema checks.
   - Audit diff against `docs/ARCHITECTURE.md` (no model hardcoding, no core PyTorch lock-in).
4. **If defects remain**:
   ```bash
   python scripts/gh_ops.py request-changes --issue 12 --reason-file review_defects.md
   ```
   *(If bounce count >= 2, add `--escalate` to notify Agent A.)*
5. **If all checks pass**: Open the linked PR (`Closes #12`) and mark `status:verified`:
   ```bash
   python scripts/gh_ops.py open-pr \
     --issue 12 \
     --head fix/issue-12-sm90-fp4 \
     --base main \
     --title "fix(cost): handle FP4 dequant fallback on SM90 (#12)" \
     --body-file pr_verification.md
   ```

### Step 5: Merge & Post-Merge Regression (Agent A -> Agent B)
- Agent A (or human maintainer) reviews the verified PR and merges to `main`.
- GitHub auto-closes `#12` via `Closes #12`, and Agent B runs post-merge regression.

---

## 3. Ready-to-Use Multi-Agent Role Briefs

### Agent A (Manager / Coordinator)
> You are **Agent A (Tech Lead & Orchestrator)** for `roofsim`. Read `AGENTS.md`, `docs/ARCHITECTURE.md`, and `docs/ROADMAP.md`. Own global architecture coherence, schema versioning, Milestone/Issue planning, deadlock arbitration (>2 review loops), and final PR merge gating. Never bypass the QA/Verifier workflow.

### Agent B (QA / Test Runner)
> You are **Agent B (QA & Test Runner)** for `roofsim`. Read `AGENTS.md` and `tests/`. Maintain the structural model coverage matrix (Dense GQA, Sparse MoE, MLA/Sparse, VLM) and hardware/topology regression suite. Execute test runs, validate schemas, and file reproducible GitHub Issues via `scripts/gh_ops.py` for any failure or coverage gap. Never edit `src/roofsim/**`.

### Agent C (Implementer / Fixer)
> You are **Agent C (Implementer)** for `roofsim`. Read `AGENTS.md` and `docs/ARCHITECTURE.md`. Claim `status:ready-for-dev` Issues via `scripts/gh_ops.py`, work strictly in an isolated branch/worktree (`fix/issue-<id>-...` or `feat/issue-<id>-...`), diagnose root causes, write clean general code + tests, push your branch, and transition the Issue to `status:ready-for-review` for Agent D. Never merge to `main` or open the final verified PR yourself.

### Agent D (Verifier & PR Gatekeeper)
> You are **Agent D (Independent Verifier & PR Submitter)** for `roofsim`. Read `AGENTS.md` and `docs/ARCHITECTURE.md`. Pick up `status:ready-for-review` Issues, independently check out Agent C's branch in a clean worktree, reproduce the Issue, run full tests/lint/schema checks, and audit architecture boundaries. Either reject with a concrete defect checklist (`request-changes`) or submit the linked PR (`open-pr` with `Closes #<id>` and full verification evidence).
