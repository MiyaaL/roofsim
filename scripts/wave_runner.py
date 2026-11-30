#!/usr/bin/env python3
"""Deterministic Wave Orchestrator for RoofSim's 4-Agent workflow.

Runs an end-to-end dev -> verify -> (bounce) loop for one or more GitHub Issues,
entirely on pure Python stdlib. The orchestrator NEVER merges PRs: Agent A (or a
human maintainer) retains the final merge gate. High-risk PRs that touch
``schemas/*.schema.json`` or ``docs/ARCHITECTURE.md`` are explicitly flagged in
the wave summary so they can receive extra sign-off.

Key behaviours
--------------
- Picks Agent B for QA-only (``type:test-gap`` / ``role:qa``) Issues, else Agent C.
- Creates an isolated dev worktree (``wt-issue-<N>``) from ``origin/main`` on the
  first round, and then a clean detached verification worktree (``verify-issue-<N>``).
- Preserves the dev worktree and branch HEAD across ``changes-requested`` bounces
  so Agent C's committed/pushed fix is never reset back to ``origin/main``.
- Loops dev <-> verifier on ``status:changes-requested`` up to ``--max-bounces``;
  on exhaustion (or a fatal error) it adds ``needs:manager-arbitration`` and stops.
- Re-checks the head SHA's CI before reporting ``verified``: anything not
  ``completed/success`` is reported as ``ci-pending`` / ``ci-failed`` instead.
  A verifier whose ``open-pr`` exited 3/1 (PR opened, CI pending/failed, Issue
  left at ready-for-review) is reported the same way, not escalated.
- An agent run that hits its wall-clock limit (receipt ``status: timeout``)
  escalates with ``needs:manager-arbitration``.
- Prints a concise Wave Summary table for Agent A.

The GitHub client and the agent launcher are injectable so the state machine can
be unit-tested completely offline.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
AGENT_RUNNER = SCRIPTS_DIR / "agent_runner.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gh_ops  # noqa: E402  (same-directory sibling script)

DEFAULT_WORKTREE_BASE = "../.roofsim-worktrees"
DEFAULT_LOG_DIR = "/tmp/roofsim-agent-logs"
ESCALATION_LABEL = "needs:manager-arbitration"
#: Record statuses when Agent D verified but CI on the head SHA is not green (Issue #70).
CI_PENDING_STATUS = "ci-pending"
CI_FAILED_STATUS = "ci-failed"
#: Receipt status agent_runner emits when an agent run hits its wall-clock limit.
AGENT_TIMEOUT_STATUS = "timeout"
DEFAULT_CI_WAIT_S = 0.0
#: Margin above the agent's wall-clock limit before the wave kills a wedged agent_runner
#: (covers process-group teardown, the done-grace period and receipt writing).
OUTER_TIMEOUT_MARGIN_S = 300.0

HIGH_RISK_PATTERNS = ("schemas/*.schema.json", "docs/ARCHITECTURE.md")


# --------------------------------------------------------------------------- #
# Pure helpers (easily unit tested)
# --------------------------------------------------------------------------- #
def _label_names(raw_labels: Any) -> list[str]:
    return [lb["name"] if isinstance(lb, dict) else str(lb) for lb in (raw_labels or [])]


def _labels_from(issue: Any) -> set[str]:
    """Normalize an issue dict, label list, or bare label string into a set of names."""
    if isinstance(issue, dict):
        return set(_label_names(issue.get("labels")))
    if isinstance(issue, (list, tuple, set)):
        return set(_label_names(list(issue)))
    if isinstance(issue, str):
        return {issue}
    return set()


def status_of(issue: dict[str, Any] | None) -> str:
    """Return the ``status:*`` label of an Issue (or '' when absent)."""
    for name in _label_names((issue or {}).get("labels")):
        if name.startswith("status:"):
            return name
    return ""


def pick_dev_agent(issue: dict[str, Any] | str | list[str]) -> str:
    """Agent B owns QA-only issues; everyone else is implemented by Agent C."""
    labels = _labels_from(issue)
    if "type:test-gap" in labels:
        return "agent_b"
    if "area:qa" in labels and "role:qa" in labels and "type:feature" not in labels:
        return "agent_b"
    return "agent_c"


def slugify(title: str, max_len: int = 40) -> str:
    """Turn an issue title into a short kebab-case branch slug."""
    slug = "".join(ch.lower() if ch.isalnum() else "-" for ch in (title or ""))
    while "--" in slug:
        slug = slug.replace("--", "-")
    slug = slug.strip("-")[:max_len].strip("-")
    return slug or "task"


def branch_for_issue(issue_num: int, slug: str, issue: dict[str, Any] | str | list[str] | None = None) -> str:
    labels = _labels_from(issue)
    if "type:test-gap" in labels:
        prefix = "test"
    elif "type:bug" in labels:
        prefix = "fix"
    else:
        prefix = "feat"
    return f"{prefix}/issue-{issue_num}-{slug}"


def is_high_risk(files: list[str] | None) -> bool:
    """High-risk = JSON schemas or the architecture contract need explicit sign-off."""
    for path in files or []:
        normalized = str(path).replace("\\", "/").lstrip("./")
        for pattern in HIGH_RISK_PATTERNS:
            if fnmatch.fnmatch(normalized, pattern):
                return True
    return False


# --------------------------------------------------------------------------- #
# Default implementations (real subprocess / git)
# --------------------------------------------------------------------------- #
def _run_git(args: list[str], cwd: Path | str | None = None) -> subprocess.CompletedProcess:
    # Resolve at call time so tests/tools can redirect the repo root.
    target = REPO_ROOT if cwd is None else cwd
    return subprocess.run(
        ["git", "-C", str(target), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _rev_parse(ref: str, cwd: Path | str | None = None) -> str:
    """Return the commit SHA for ``ref`` or an empty string when it does not exist."""
    res = _run_git(["rev-parse", "--verify", "--quiet", ref], cwd=cwd)
    return res.stdout.strip() if res.returncode == 0 else ""


def effective_agent_timeout(timeout_s: float | None = None) -> float | None:
    """The wall-clock limit agent_runner will actually apply (``None`` = unlimited).

    ``timeout_s`` (``--agent-timeout``) wins; otherwise the same
    ``runtime.agent_timeout_s`` resolution agent_runner uses (default + local
    config), falling back to its module default. ``<= 0`` means unlimited.
    """
    import agent_runner  # sibling script; imported lazily (it is heavier than gh_ops)

    if timeout_s is None:
        try:
            cfg = agent_runner.load_effective_config()
            return agent_runner.resolve_supervision(cfg, argparse.Namespace(timeout=None))["timeout_s"]
        except Exception:  # unreadable config: agent_runner falls back to the same default
            timeout_s = agent_runner.DEFAULT_AGENT_TIMEOUT_S
    return float(timeout_s) if float(timeout_s) > 0 else None


def outer_timeout_for(timeout_s: float | None = None) -> float | None:
    """Safety bound for the ``agent_runner`` subprocess: effective limit + margin.

    Only an *explicitly* unlimited agent timeout (``0``) leaves it unbounded.
    """
    effective = effective_agent_timeout(timeout_s)
    return effective + OUTER_TIMEOUT_MARGIN_S if effective is not None else None


def default_agent_runner(
    agent_id: str,
    issue_num: int,
    *,
    worktree: str | Path,
    branch: str,
    role: str,
    log_dir: str = DEFAULT_LOG_DIR,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    """Launch ``agent_runner.py --issue <N> -p --receipt`` and parse its receipt.

    ``timeout_s`` is forwarded as ``--timeout`` (``None`` = agent_runner's config
    default). agent_runner enforces the limit itself; the outer subprocess gets
    a safety margin so a wedged runner can never hang the wave forever.
    """
    cmd = [
        sys.executable,
        str(AGENT_RUNNER),
        "run",
        agent_id,
        "--issue",
        str(issue_num),
        "--worktree",
        str(worktree),
        "-p",
        "--receipt",
        "--log-dir",
        str(log_dir),
    ]
    if timeout_s is not None:
        cmd.extend(["--timeout", f"{float(timeout_s):g}"])
    outer = outer_timeout_for(timeout_s)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=outer,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "returncode": 124,
            "stdout": exc.stdout if isinstance(exc.stdout, str) else "",
            "stderr": exc.stderr if isinstance(exc.stderr, str) else "",
            "status": AGENT_TIMEOUT_STATUS,
            "log_path": "",
        }
    parsed: dict[str, Any] = {}
    try:
        parsed = json.loads((proc.stdout or "").strip())
    except Exception:
        parsed = {}
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "status": parsed.get("status"),
        "log_path": parsed.get("log_path", ""),
    }


class WaveOrchestrator:
    """Per-issue state machine with injectable GitHub client and agent runner."""

    def __init__(
        self,
        issues: list[int],
        *,
        github: Any,
        runner: Callable[..., dict[str, Any]] | None = None,
        worktree_base: str | Path = DEFAULT_WORKTREE_BASE,
        log_dir: str = DEFAULT_LOG_DIR,
        max_bounces: int = 2,
        dry_run: bool = False,
        parallel: int = 2,
        prepare_worktrees: bool = True,
        agent_timeout_s: float | None = None,
        ci_wait_s: float = DEFAULT_CI_WAIT_S,
        ci_poll_s: float = 30.0,
    ) -> None:
        self.issues = list(issues)
        self.github = github
        self.log_dir = log_dir
        self.max_bounces = max(1, int(max_bounces))
        self.dry_run = dry_run
        self.parallel = max(1, int(parallel))
        self.worktree_base = Path(worktree_base)
        self.prepare_worktrees = prepare_worktrees and not dry_run
        self.runner = runner or self._default_runner
        self.agent_timeout_s = agent_timeout_s
        self.ci_wait_s = max(0.0, float(ci_wait_s))
        self.ci_poll_s = max(0.1, float(ci_poll_s))

    def _default_runner(self, agent_id: str, issue_num: int, **kwargs: Any) -> dict[str, Any]:
        return default_agent_runner(
            agent_id, issue_num, log_dir=self.log_dir, timeout_s=self.agent_timeout_s, **kwargs
        )

    # -- worktree lifecycle -------------------------------------------------- #
    @staticmethod
    def _branch_has_commits_ahead(branch: str) -> bool:
        """True when ``branch`` (local or ``origin/``) has commits not in origin/main."""
        for ref in (f"refs/heads/{branch}", f"refs/remotes/origin/{branch}"):
            if not _rev_parse(ref):
                continue
            res = _run_git(["rev-list", "--count", f"origin/main..{ref}"])
            count = res.stdout.strip()
            if res.returncode == 0 and count.isdigit() and int(count) > 0:
                return True
        return False

    @staticmethod
    def _checkout_existing_branch(path: Path, branch: str) -> None:
        """Attach ``path`` to ``branch`` without discarding any committed work."""
        current = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=path).stdout.strip()
        if current == branch:
            return
        if _rev_parse(f"refs/heads/{branch}"):
            _run_git(["checkout", branch], cwd=path)
        elif _rev_parse(f"refs/remotes/origin/{branch}"):
            _run_git(["checkout", "-b", branch, "--track", f"origin/{branch}"], cwd=path)

    def _prepare_dev_worktree(self, path: Path, branch: str, *, resume: bool = False) -> None:
        """Create the dev worktree, or preserve it across review bounces.

        A genuinely fresh workflow starts from a clean ``origin/main``. Any
        resumed workflow (``resume=True``, e.g. after ``status:changes-requested``)
        or a branch that already has commits ahead of ``origin/main`` is left
        untouched so Agent C's prior commits survive every bounce round.
        """
        if not self.prepare_worktrees:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        _run_git(["fetch", "origin", "--prune"], cwd=REPO_ROOT)

        # Preserve when explicitly resuming or when the branch already carries work.
        preserve = resume or self._branch_has_commits_ahead(branch)

        if path.exists():
            if preserve:
                # NEVER reset to origin/main on a bounce: keep Agent C's commits
                # (and any uncommitted edits) intact for the next dev round.
                self._checkout_existing_branch(path, branch)
                return
            # Genuinely fresh workflow reusing a stale worktree directory.
            _run_git(["checkout", "-B", branch, "origin/main"], cwd=path)
            _run_git(["reset", "--hard", "origin/main"], cwd=path)
            return

        if preserve:
            if _rev_parse(f"refs/heads/{branch}"):
                _run_git(["worktree", "add", str(path), branch], cwd=REPO_ROOT)
            elif _rev_parse(f"refs/remotes/origin/{branch}"):
                _run_git(
                    ["worktree", "add", "-b", branch, str(path), f"origin/{branch}"],
                    cwd=REPO_ROOT,
                )
            else:
                _run_git(
                    ["worktree", "add", "-B", branch, str(path), "origin/main"],
                    cwd=REPO_ROOT,
                )
            return

        _run_git(["worktree", "add", "-B", branch, str(path), "origin/main"], cwd=REPO_ROOT)

    def _prepare_verify_worktree(self, path: Path, branch: str) -> None:
        if not self.prepare_worktrees:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        _run_git(["fetch", "origin", branch], cwd=REPO_ROOT)
        if path.exists():
            _run_git(["worktree", "remove", "--force", str(path)], cwd=REPO_ROOT)
        _run_git(["worktree", "add", "--detach", str(path), f"origin/{branch}"], cwd=REPO_ROOT)

    # -- result helpers ------------------------------------------------------ #
    @staticmethod
    def _new_record(issue_num: int) -> dict[str, Any]:
        return {
            "issue": issue_num,
            "agent": "",
            "branch": "",
            "bounces": 0,
            "status": "pending",
            "high_risk": False,
            "pr_url": "",
            "log_path": "",
            "files_changed": [],
            "blockers": [],
        }

    def _escalate(self, record: dict[str, Any], reason: str) -> dict[str, Any]:
        record["status"] = "escalated"
        record["blockers"].append(reason)
        try:
            self.github.add_label(record["issue"], ESCALATION_LABEL)
        except Exception as exc:  # pragma: no cover - defensive
            record["blockers"].append(f"failed to add {ESCALATION_LABEL}: {exc}")
        return record

    def _check_ci(self, branch: str, pr: dict[str, Any]) -> dict[str, Any]:
        """Re-check the head SHA's CI exactly like ``gh_ops.py mark-verified`` does."""
        sha = pr.get("headRefOid") or (pr.get("head") or {}).get("sha") or ""
        if not sha:
            try:
                sha = self.github.get_branch_sha(branch)
            except Exception as exc:
                return {"state": gh_ops.CI_PENDING, "reason": f"cannot resolve head SHA: {exc}", "runs": []}
        try:
            return self.github.ci_status(
                sha,
                wait_s=self.ci_wait_s,
                poll_s=self.ci_poll_s,
                require_events=(gh_ops.PR_EVENT,),
            )
        except Exception as exc:
            return {"state": gh_ops.CI_PENDING, "reason": f"CI lookup failed: {exc}", "runs": []}

    def _open_pr_for(self, branch: str) -> dict[str, Any] | None:
        try:
            pr = self.github.find_pr_for_branch(branch)
        except Exception:
            return None
        if not pr or str(pr.get("state") or "open").lower() != "open":
            return None
        return pr

    def _gate_verified(self, issue_num: int, branch: str, pr: dict[str, Any]) -> dict[str, Any]:
        """Set ``status:verified`` through the CI-gated ``mark_verified`` (never directly)."""
        sha = pr.get("headRefOid") or (pr.get("head") or {}).get("sha") or None
        try:
            res = self.github.mark_verified(
                issue_num,
                branch,
                sha=sha,
                pr_url=pr.get("url") or pr.get("html_url") or "",
                poll_s=self.ci_poll_s,
            ) or {}
        except Exception as exc:
            return {"state": gh_ops.CI_PENDING, "reason": f"mark-verified failed: {exc}", "runs": []}
        if res.get("verified"):
            return res.get("ci") or {"state": gh_ops.CI_SUCCESS, "reason": "", "runs": []}
        ci = dict(res.get("ci") or {})
        if ci.get("state") == gh_ops.CI_SUCCESS or not ci:
            ci = {"state": gh_ops.CI_PENDING, "reason": "status:verified could not be set", "runs": []}
        return ci

    def _finalize_verified(self, record: dict[str, Any], branch: str) -> dict[str, Any]:
        pr = self.github.find_pr_for_branch(branch)
        if not pr:
            return self._escalate(record, "verified but no PR found for branch")
        return self._finalize_pr(record, record["issue"], branch, pr, issue_verified=True)

    def _finalize_pr(
        self,
        record: dict[str, Any],
        issue_num: int,
        branch: str,
        pr: dict[str, Any],
        *,
        issue_verified: bool,
    ) -> dict[str, Any]:
        """Report ``verified`` / ``ci-pending`` / ``ci-failed`` for an opened PR.

        ``issue_verified=False``: Agent D opened the PR but ``open-pr``'s CI gate
        kept the Issue at ready-for-review. If CI has turned green since, the
        wave applies the same gate (``mark_verified``) before reporting verified.
        """
        pr_num = pr.get("number")
        record["pr_url"] = pr.get("url") or pr.get("html_url", "")
        files = self.github.list_pr_files(pr_num) if pr_num is not None else []
        record["files_changed"] = list(files or [])
        record["high_risk"] = is_high_risk(record["files_changed"])
        # status:verified is only trustworthy with green CI on the head SHA.
        ci = self._check_ci(branch, pr)
        if ci.get("state") == gh_ops.CI_SUCCESS and not issue_verified:
            ci = self._gate_verified(issue_num, branch, pr)
        record["ci"] = ci.get("state", gh_ops.CI_PENDING)
        if ci.get("state") == gh_ops.CI_SUCCESS:
            record["status"] = "verified"
        elif ci.get("state") == gh_ops.CI_FAILURE:
            record["status"] = CI_FAILED_STATUS
            record["blockers"].append(f"CI failed: {ci.get('reason', '')}")
        else:
            record["status"] = CI_PENDING_STATUS
            record["blockers"].append(f"CI not finished: {ci.get('reason', '')}")
        return record

    @staticmethod
    def _timed_out(res: dict[str, Any]) -> bool:
        return res.get("status") == AGENT_TIMEOUT_STATUS or res.get("returncode") == 124

    # -- per-issue state machine -------------------------------------------- #
    def process_issue(self, issue_num: int) -> dict[str, Any]:
        record = self._new_record(issue_num)

        try:
            issue = self.github.get_issue(issue_num) or {}
        except Exception:
            issue = {}
        labels = _label_names(issue.get("labels"))
        dev_agent = pick_dev_agent(issue if issue else labels)
        slug = slugify(issue.get("title", "")) or f"issue-{issue_num}"
        branch = branch_for_issue(issue_num, slug, issue if issue else labels)
        record["agent"] = dev_agent
        record["branch"] = branch

        if self.dry_run:
            record["status"] = "dry-run"
            print(f"[DRY-RUN] #{issue_num}: {dev_agent} ({branch}) -> agent_d verify (no PR merge)")
            return record

        dev_wt = self.worktree_base / f"wt-issue-{issue_num}"
        verify_wt = self.worktree_base / f"verify-issue-{issue_num}"

        while True:
            # ---- dev / fix round ------------------------------------------
            # Resume (never reset) the dev worktree on review bounces so Agent C's
            # previously committed/pushed fix survives into the next round.
            self._prepare_dev_worktree(dev_wt, branch, resume=record["bounces"] > 0)
            dres = self.runner(
                dev_agent, issue_num, worktree=str(dev_wt), branch=branch, role="dev"
            ) or {}
            record["log_path"] = dres.get("log_path") or record["log_path"]
            if self._timed_out(dres):
                return self._escalate(record, f"dev agent {dev_agent} timed out (status: timeout)")

            issue = self.github.get_issue(issue_num) or {}
            status = status_of(issue)

            if status == "status:verified":
                return self._finalize_verified(record, branch)
            if status != "status:ready-for-review":
                if dres.get("returncode", 0) not in (0, None):
                    reason = f"dev agent {dev_agent} exited with code {dres.get('returncode')}"
                else:
                    reason = f"dev did not reach status:ready-for-review (got {status or 'none'})"
                return self._escalate(record, reason)

            # ---- independent verification round ---------------------------
            self._prepare_verify_worktree(verify_wt, branch)
            vres = self.runner(
                "agent_d", issue_num, worktree=str(verify_wt), branch=branch, role="verifier"
            ) or {}
            record["log_path"] = vres.get("log_path") or record["log_path"]
            if self._timed_out(vres):
                return self._escalate(record, "verifier agent_d timed out (status: timeout)")

            issue = self.github.get_issue(issue_num) or {}
            status = status_of(issue)

            if status == "status:verified":
                return self._finalize_verified(record, branch)
            if status == "status:ready-for-review":
                # ``open-pr`` exits 3 (CI pending) / 1 (CI failed) and leaves the
                # Issue at ready-for-review once it has opened the PR: that is a
                # CI outcome, not a verifier failure.
                pr = self._open_pr_for(branch)
                if pr:
                    return self._finalize_pr(record, issue_num, branch, pr, issue_verified=False)
            if status == "status:changes-requested":
                record["bounces"] += 1
                if record["bounces"] >= self.max_bounces:
                    return self._escalate(
                        record, f"max bounces ({self.max_bounces}) reached on Issue #{issue_num}"
                    )
                # Loop back: the next dev launch auto-hydrates Agent D's latest comments.
                continue
            if vres.get("returncode", 0) not in (0, None):
                return self._escalate(
                    record, f"verifier agent_d exited with code {vres.get('returncode')}"
                )
            return self._escalate(
                record, f"verifier did not transition status (got {status or 'none'})"
            )

    # -- wave execution ------------------------------------------------------ #
    def run(self) -> list[dict[str, Any]]:
        results: dict[int, dict[str, Any]] = {}
        if self.parallel > 1 and len(self.issues) > 1:
            with ThreadPoolExecutor(max_workers=self.parallel) as pool:
                futures = {pool.submit(self.process_issue, n): n for n in self.issues}
                for fut in as_completed(futures):
                    n = futures[fut]
                    try:
                        results[n] = fut.result()
                    except Exception as exc:  # pragma: no cover - defensive
                        rec = self._new_record(n)
                        results[n] = self._escalate(rec, f"orchestrator error: {exc}")
        else:
            for n in self.issues:
                try:
                    results[n] = self.process_issue(n)
                except Exception as exc:  # pragma: no cover - defensive
                    rec = self._new_record(n)
                    results[n] = self._escalate(rec, f"orchestrator error: {exc}")
        # Deterministic ordering regardless of completion order.
        return [results[n] for n in self.issues if n in results]


def format_summary(records: list[dict[str, Any]]) -> str:
    """Render the concise Wave Summary table for Agent A."""
    headers = [
        "issue",
        "agent",
        "branch",
        "bounces",
        "status",
        "high_risk",
        "pr_url",
        "log_path",
    ]
    rows = []
    for rec in records:
        rows.append(
            [
                f"#{rec.get('issue', '')}",
                str(rec.get("agent", "")),
                str(rec.get("branch", "")),
                str(rec.get("bounces", 0)),
                str(rec.get("status", "")),
                "YES" if rec.get("high_risk") else "no",
                str(rec.get("pr_url", "")),
                str(rec.get("log_path", "")),
            ]
        )
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = min(max(widths[i], len(cell)), 48)

    def fmt(row: list[str]) -> str:
        return " | ".join(cell[: widths[i]].ljust(widths[i]) for i, cell in enumerate(row))

    lines = ["Wave Summary", fmt(headers), "-+-".join("-" * w for w in widths)]
    lines.extend(fmt(row) for row in rows)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_issues(raw: str | None) -> list[int]:
    if not raw:
        return []
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip().lstrip("#")
        if not part:
            continue
        try:
            out.append(int(part))
        except ValueError:
            raise SystemExit(f"Invalid issue number: {part!r}") from None
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RoofSim deterministic multi-agent Wave Orchestrator")
    p.add_argument("--issues", default=None, help="Comma-separated Issue numbers, e.g. 3,4")
    p.add_argument(
        "--label",
        default=None,
        help="Select open Issues by label instead of --issues (e.g. status:ready-for-dev)",
    )
    p.add_argument("--max-bounces", type=int, default=2, help="Rejections before escalation (default 2)")
    p.add_argument(
        "--worktree-base",
        default=DEFAULT_WORKTREE_BASE,
        help=f"Base dir for wt-issue-<N>/verify-issue-<N> (default {DEFAULT_WORKTREE_BASE})",
    )
    p.add_argument("--log-dir", default=DEFAULT_LOG_DIR, help=f"Agent log dir (default {DEFAULT_LOG_DIR})")
    p.add_argument("--parallel", type=int, default=2, help="Concurrent issues (default 2)")
    p.add_argument("--dry-run", action="store_true", help="Print the planned wave without executing agents")
    p.add_argument("--summary-json", default=None, help="Write the wave summary records as JSON to this path")
    p.add_argument(
        "--agent-timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Per agent-run wall-clock limit forwarded to agent_runner --timeout (default: runtime.agent_timeout_s)",
    )
    p.add_argument(
        "--ci-wait",
        type=float,
        default=DEFAULT_CI_WAIT_S,
        metavar="SECONDS",
        help="After status:verified, poll the head SHA's CI up to SECONDS before reporting ci-pending (default 0)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    issues = _parse_issues(args.issues)

    github = gh_ops.GitHubClient(repo=gh_ops.detect_repo_slug(), dry_run=args.dry_run)
    if not issues and args.label:
        try:
            listed = github.list_issues(label=args.label)
        except Exception as exc:
            print(f"[ERROR] Failed to list issues by label {args.label!r}: {exc}", file=sys.stderr)
            return 1
        issues = [int(i["number"]) for i in listed]

    if not issues and args.label:
        print(f"[INFO] No open issues matched label {args.label!r}; nothing to do.")
        return 0
    if not issues:
        print("[ERROR] Provide --issues 3,4 or --label status:ready-for-dev.", file=sys.stderr)
        return 2

    orchestrator = WaveOrchestrator(
        issues,
        github=github,
        worktree_base=args.worktree_base,
        log_dir=args.log_dir,
        max_bounces=args.max_bounces,
        dry_run=args.dry_run,
        parallel=args.parallel,
        agent_timeout_s=args.agent_timeout,
        ci_wait_s=args.ci_wait,
    )
    records = orchestrator.run()
    print("\n" + format_summary(records))

    if args.summary_json:
        path = Path(args.summary_json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSummary JSON written to {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
