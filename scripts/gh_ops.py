#!/usr/bin/env python3
"""Unified GitHub operations CLI for RoofSim's 4-Agent workflow (Agents A/B/C/D).

Transport strategy (zero third-party dependencies):
1. Uses GitHub CLI (`gh`) automatically if installed and authenticated.
2. Falls back to GitHub REST API v3 using `GITHUB_TOKEN` + `ROOFSIM_GH_REPO` (or git origin URL).
3. Supports `--dry-run` everywhere for offline / local verification.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
LABELS_FILE = REPO_ROOT / ".github" / "labels.json"
LOCAL_AGENT_CONFIG = REPO_ROOT / "configs" / "agents" / "agents.local.json"


def _local_agent_config_path() -> Path:
    """Local config path, overridable via ``$ROOFSIM_AGENTS_LOCAL_CONFIG`` (hermetic tests)."""
    env_val = os.environ.get("ROOFSIM_AGENTS_LOCAL_CONFIG", "").strip()
    return Path(env_val).expanduser() if env_val else LOCAL_AGENT_CONFIG


def _load_local_agent_cfg() -> dict[str, Any]:
    path = _local_agent_config_path()
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}

STATUS_LABELS = [
    "status:todo",
    "status:ready-for-dev",
    "status:in-progress",
    "status:ready-for-review",
    "status:changes-requested",
    "status:verified",
]

# --------------------------------------------------------------------------- #
# CI gate (Issue #70): ``status:verified`` requires green CI on the head SHA.
# --------------------------------------------------------------------------- #
CI_SUCCESS = "success"
CI_PENDING = "pending"
CI_FAILURE = "failure"
#: Process exit codes for the CI-gated sub-commands (open-pr / mark-verified / main-ci).
CI_EXIT_CODES = {CI_SUCCESS: 0, CI_FAILURE: 1, CI_PENDING: 3}
#: Event of the run a just-opened PR must have before it counts as CI-verified.
PR_EVENT = "pull_request"


def _run_key(run: dict[str, Any]) -> str:
    return str(run.get("workflow_id") or run.get("path") or run.get("name") or "?")


def _run_order(run: dict[str, Any]) -> tuple[str, int]:
    """Chronological order: ``created_at`` first (ISO-8601 sorts lexically), then id."""
    try:
        run_id = int(run.get("id") or 0)
    except (TypeError, ValueError):
        run_id = 0
    return (str(run.get("created_at") or ""), run_id)


def _is_cancelled(run: dict[str, Any]) -> bool:
    return run.get("status") == "completed" and run.get("conclusion") == "cancelled"


def _run_line(run: dict[str, Any]) -> str:
    state = str(run.get("status") or "?")
    if state == "completed":
        state = f"completed/{run.get('conclusion') or '?'}"
    return (
        f"{run.get('name') or _run_key(run)} [{run.get('event') or '?'}] {state} "
        f"{run.get('html_url') or ''}".rstrip()
    )


def summarize_ci(
    runs: list[dict[str, Any]] | None,
    *,
    require_events: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    """Reduce the workflow runs of one head SHA to ``success`` / ``pending`` / ``failure``.

    Rules (strict — every run must be ``completed/success``):

    - no runs at all -> ``pending`` (Actions may not have registered the push yet);
    - any run not ``completed`` -> ``pending``;
    - any completed run whose conclusion is not ``success`` -> ``failure`` ...
    - ... except an *expected* ``cancelled`` duplicate, which is ignored:

      * a cancelled ``push`` run of a workflow that also has a ``pull_request``
        run for the same SHA — ``ci.yml``'s per-SHA ``concurrency`` group lets
        the PR run cancel the push run, and this holds regardless of which of
        the two runs has the larger id (the PR run stays in the gate, so a
        pending or failed PR run still blocks);
      * a cancelled run superseded by a newer run of the same workflow and
        event (e.g. a re-run after a manual cancel);
    - every event in ``require_events`` (e.g. ``pull_request`` once a PR is open)
      must have at least one run, otherwise ``pending``.
    """
    runs = [dict(r) for r in (runs or []) if r]
    by_workflow: dict[str, list[dict[str, Any]]] = {}
    for run in runs:
        by_workflow.setdefault(_run_key(run), []).append(run)
    considered: list[dict[str, Any]] = []
    superseded: list[dict[str, Any]] = []
    for group in by_workflow.values():
        group.sort(key=_run_order)
        has_pr_run = any(str(r.get("event") or "") == PR_EVENT for r in group)
        for idx, run in enumerate(group):
            if _is_cancelled(run) and (
                (has_pr_run and str(run.get("event") or "") == "push")
                or any(
                    str(later.get("event") or "") == str(run.get("event") or "")
                    for later in group[idx + 1:]
                )
            ):
                superseded.append(run)
                continue
            considered.append(run)

    lines = [_run_line(r) for r in considered]
    if not considered:
        return {"state": CI_PENDING, "reason": "no workflow runs found for the head SHA yet", "runs": lines}
    failed = [r for r in considered if r.get("status") == "completed" and r.get("conclusion") != "success"]
    if failed:
        return {
            "state": CI_FAILURE,
            "reason": "failed run(s): " + "; ".join(_run_line(r) for r in failed),
            "runs": lines,
        }
    pending = [r for r in considered if r.get("status") != "completed"]
    if pending:
        return {
            "state": CI_PENDING,
            "reason": "run(s) still in progress: " + "; ".join(_run_line(r) for r in pending),
            "runs": lines,
        }
    seen_events = {str(r.get("event") or "") for r in considered}
    missing = [e for e in require_events if e not in seen_events]
    if missing:
        return {
            "state": CI_PENDING,
            "reason": f"no {'/'.join(missing)} run registered for the head SHA yet",
            "runs": lines,
        }
    return {"state": CI_SUCCESS, "reason": f"{len(considered)} run(s) completed/success", "runs": lines}


def wait_for_ci(
    fetch_runs: Callable[[], list[dict[str, Any]]],
    *,
    timeout_s: float = 0.0,
    poll_s: float = 30.0,
    require_events: tuple[str, ...] | list[str] = (),
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Poll ``fetch_runs`` until CI leaves ``pending`` or ``timeout_s`` elapses.

    ``timeout_s <= 0`` checks exactly once. Transient fetch errors count as
    ``pending`` (never as success).
    """
    deadline = clock() + max(0.0, float(timeout_s))
    poll_s = max(0.1, float(poll_s))
    while True:
        try:
            result = summarize_ci(fetch_runs(), require_events=require_events)
        except Exception as exc:  # network hiccup: keep waiting, never pass the gate
            result = {"state": CI_PENDING, "reason": f"could not list workflow runs: {exc}", "runs": []}
        remaining = deadline - clock()
        if result["state"] != CI_PENDING or remaining <= 0:
            return result
        sleep(min(poll_s, remaining))


def format_ci_report(sha: str, result: dict[str, Any]) -> str:
    lines = [f"CI for {sha[:12] or '?'}: {result.get('state')} — {result.get('reason', '')}"]
    lines.extend(f"  - {line}" for line in result.get("runs") or [])
    return "\n".join(lines)


def detect_repo_slug(override: str | None = None) -> str:
    if override:
        return override.strip()
    env_repo = os.environ.get("ROOFSIM_GH_REPO", "").strip()
    if env_repo:
        return env_repo
    local_repo = str(_load_local_agent_cfg().get("github", {}).get("repo", "") or "").strip()
    if local_repo:
        return local_repo
    try:
        url = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "config", "--get", "remote.origin.url"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        m = re.search(r"github\.com[:/]([^/]+/[^/.]+?)(?:\.git)?$", url)
        if m:
            return m.group(1)
    except Exception:
        pass
    return "<owner>/roofsim"


class GitHubClient:
    """Thin GitHub transport with transparent retries on transient REST failures.

    Retries are configurable so unit tests can disable the backoff sleeps entirely
    (e.g. ``GitHubClient(..., retries=3, backoff=0.0)``).
    """

    def __init__(
        self,
        repo: str,
        dry_run: bool = False,
        *,
        retries: int = 3,
        timeout: float = 20.0,
        backoff: float = 0.5,
        sleep_func: Callable[[float], None] | None = None,
    ) -> None:
        self.repo = repo
        self.dry_run = dry_run
        self.retries = max(1, int(retries))
        self.timeout = timeout
        self.backoff = max(0.0, float(backoff))
        self._sleep = sleep_func or time.sleep
        self._clock: Callable[[], float] = time.monotonic
        self.gh_bin = shutil.which("gh")
        local_secrets = _load_local_agent_cfg().get("secrets", {})
        token_env = str(local_secrets.get("github_token_env", "GITHUB_TOKEN") or "GITHUB_TOKEN")
        self.token = (
            os.environ.get(token_env, "").strip()
            or os.environ.get("GITHUB_TOKEN", "").strip()
            or str(local_secrets.get("github_token", "") or "").strip()
        )

    def _backoff_sleep(self, attempt: int) -> None:
        """Short exponential backoff between transient retries (attempt is 0-based)."""
        delay = self.backoff * (2 ** attempt)
        if delay > 0:
            self._sleep(delay)

    def _ensure_live_auth(self) -> str:
        if self.gh_bin:
            return "gh"
        if self.token and not self.repo.startswith("<owner>"):
            return "rest"
        raise RuntimeError(
            "No live GitHub transport available. Either install & authenticate `gh` CLI "
            "or set `GITHUB_TOKEN` and `ROOFSIM_GH_REPO=<owner>/roofsim` (or pass --dry-run)."
        )

    def _rest(self, method: str, endpoint: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"https://api.github.com/repos/{self.repo}{endpoint}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {self.token}",
            "User-Agent": "roofsim-gh-ops",
            "Content-Type": "application/json",
        }
        last_exc: BaseException | None = None
        for attempt in range(self.retries):
            req = urllib.request.Request(url, data=data, method=method, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw else {}
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                # 5xx responses are transient; 4xx are caller errors and must surface immediately.
                if 500 <= int(exc.code) < 600 and attempt < self.retries - 1:
                    last_exc = exc
                    self._backoff_sleep(attempt)
                    continue
                raise RuntimeError(
                    f"GitHub API {method} {endpoint} failed ({exc.code}): {body}"
                ) from exc
            except (TimeoutError, urllib.error.URLError) as exc:
                # NB: HTTPError subclasses URLError, so it is handled above.
                if attempt < self.retries - 1:
                    last_exc = exc
                    self._backoff_sleep(attempt)
                    continue
                raise RuntimeError(
                    f"GitHub API {method} {endpoint} failed after {self.retries} attempt(s): {exc}"
                ) from exc
        raise RuntimeError(
            f"GitHub API {method} {endpoint} failed after {self.retries} attempt(s): {last_exc}"
        )

    @staticmethod
    def _label_names(raw_labels: Any) -> list[str]:
        return [lb["name"] if isinstance(lb, dict) else str(lb) for lb in (raw_labels or [])]

    def get_issue(self, issue_num: int) -> dict[str, Any]:
        """Fetch a single Issue with normalized ``labels`` (list of names)."""
        if self.dry_run:
            print(f"[DRY-RUN] Would fetch issue #{issue_num} from {self.repo}")
            return {"number": issue_num, "title": "", "body": "", "labels": [], "state": "open"}
        mode = self._ensure_live_auth()
        if mode == "gh":
            data = json.loads(
                self._run_gh(["issue", "view", str(issue_num), "--json", "number,title,body,labels,state"])
                or "{}"
            )
        else:
            data = self._rest("GET", f"/issues/{issue_num}")
        data = dict(data or {})
        data["number"] = int(data.get("number", issue_num))
        data["labels"] = self._label_names(data.get("labels"))
        return data

    def list_issue_comments(self, issue_num: int, limit: int = 10) -> list[dict[str, Any]]:
        """Return the most recent ``limit`` comments, oldest-first, normalized."""
        limit = max(0, int(limit))
        if self.dry_run:
            print(f"[DRY-RUN] Would fetch comments for issue #{issue_num} from {self.repo}")
            return []
        mode = self._ensure_live_auth()
        if mode == "gh":
            data = json.loads(
                self._run_gh(["issue", "view", str(issue_num), "--json", "comments"]) or "{}"
            )
            comments = data.get("comments", []) or []
        else:
            comments = self._rest("GET", f"/issues/{issue_num}/comments?per_page=100") or []
        normalized = [
            {
                "author": (c.get("author") or {}).get("login") if isinstance(c.get("author"), dict)
                else (c.get("user") or {}).get("login", ""),
                "body": c.get("body", ""),
                "created_at": c.get("created_at", ""),
            }
            for c in comments
        ]
        return normalized[-limit:] if limit else []

    def find_pr_for_branch(self, head_branch: str) -> dict[str, Any] | None:
        """Return the first open/closed PR whose head is ``head_branch``, or ``None``."""
        if self.dry_run:
            print(f"[DRY-RUN] Would look up PR for branch {head_branch} in {self.repo}")
            return None
        mode = self._ensure_live_auth()
        if mode == "gh":
            items = json.loads(
                self._run_gh([
                    "pr", "list", "--head", head_branch, "--state", "all",
                    "--json", "number,url,title,state,headRefName,headRefOid",
                ]) or "[]"
            )
        else:
            owner = self.repo.split("/", 1)[0]
            q = urllib.parse.urlencode({"head": f"{owner}:{head_branch}", "state": "all", "per_page": "10"})
            items = self._rest("GET", f"/pulls?{q}") or []
        if not items:
            return None
        pr = dict(items[0])
        pr.setdefault("url", pr.get("html_url", ""))
        return pr

    def find_open_pr(self, head_branch: str, base: str | None = None) -> dict[str, Any] | None:
        """Return the *open* PR from ``head_branch`` (into ``base`` if given), or ``None``."""
        if self.dry_run:
            print(f"[DRY-RUN] Would look up an open PR for {head_branch} in {self.repo}")
            return None
        mode = self._ensure_live_auth()
        if mode == "gh":
            cmd = [
                "pr", "list", "--head", head_branch, "--state", "open",
                "--json", "number,url,title,state,headRefName,headRefOid,baseRefName",
            ]
            if base:
                cmd.extend(["--base", base])
            items = json.loads(self._run_gh(cmd) or "[]")
        else:
            owner = self.repo.split("/", 1)[0]
            params = {"head": f"{owner}:{head_branch}", "state": "open", "per_page": "10"}
            if base:
                params["base"] = base
            items = self._rest("GET", f"/pulls?{urllib.parse.urlencode(params)}") or []
        if not items:
            return None
        pr = dict(items[0])
        pr.setdefault("url", pr.get("html_url", ""))
        return pr

    def list_pr_files(self, pr_num: int) -> list[str]:
        """Return changed file paths for a PR (best-effort, empty on dry-run)."""
        if self.dry_run:
            print(f"[DRY-RUN] Would list files for PR #{pr_num} in {self.repo}")
            return []
        mode = self._ensure_live_auth()
        if mode == "gh":
            data = json.loads(
                self._run_gh(["pr", "view", str(pr_num), "--json", "files"]) or "{}"
            )
            return [f.get("path", "") for f in data.get("files", []) if f.get("path")]
        files = self._rest("GET", f"/pulls/{pr_num}/files?per_page=100") or []
        return [f.get("filename", "") for f in files if f.get("filename")]

    def _check_output(self, cmd: list[str]) -> str:
        """Run a ``gh`` command bounded by ``self.timeout`` (a hung call must never block forever)."""
        try:
            return subprocess.check_output(cmd, text=True, timeout=self.timeout).strip()
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"`{' '.join(cmd[:3])} ...` timed out after {self.timeout:g}s") from exc

    def _gh_api(self, endpoint: str) -> Any:
        """``gh api repos/<repo><endpoint>`` (``gh api`` has no ``--repo`` flag)."""
        out = self._check_output([self.gh_bin or "gh", "api", f"repos/{self.repo}{endpoint}"])
        return json.loads(out) if out else {}

    def _api_get(self, endpoint: str) -> Any:
        mode = self._ensure_live_auth()
        return self._gh_api(endpoint) if mode == "gh" else self._rest("GET", endpoint)

    def get_branch_sha(self, branch: str) -> str:
        """Return the commit SHA the remote ``branch`` currently points at."""
        if self.dry_run:
            print(f"[DRY-RUN] Would resolve head SHA of {branch} in {self.repo}")
            return ""
        data = self._api_get(f"/git/ref/heads/{urllib.parse.quote(branch, safe='/')}") or {}
        return str((data.get("object") or {}).get("sha") or "")

    def list_workflow_runs(
        self,
        head_sha: str,
        *,
        branch: str | None = None,
        event: str | None = None,
    ) -> list[dict[str, Any]]:
        """``GET /actions/runs?head_sha=`` normalized to the fields the CI gate needs."""
        if self.dry_run:
            print(f"[DRY-RUN] Would list workflow runs for {head_sha[:12]} in {self.repo}")
            return []
        params = {"head_sha": head_sha, "per_page": "100"}
        if branch:
            params["branch"] = branch
        if event:
            params["event"] = event
        data = self._api_get(f"/actions/runs?{urllib.parse.urlencode(params)}") or {}
        keys = ("id", "name", "workflow_id", "path", "status", "conclusion", "event",
                "head_branch", "head_sha", "html_url", "created_at", "run_attempt")
        return [{k: run.get(k) for k in keys} for run in data.get("workflow_runs", []) or []]

    def ci_status(
        self,
        head_sha: str,
        *,
        wait_s: float = 0.0,
        poll_s: float = 30.0,
        branch: str | None = None,
        event: str | None = None,
        require_events: tuple[str, ...] | list[str] = (),
    ) -> dict[str, Any]:
        """Summarize (and optionally wait for) the CI conclusion of ``head_sha``."""
        if not head_sha:
            return {"state": CI_PENDING, "reason": "head SHA could not be resolved", "runs": []}
        return wait_for_ci(
            lambda: self.list_workflow_runs(head_sha, branch=branch, event=event),
            timeout_s=wait_s,
            poll_s=poll_s,
            require_events=require_events,
            sleep=self._sleep,
            clock=self._clock,
        )

    def mark_verified(
        self,
        issue_num: int,
        head: str,
        *,
        sha: str | None = None,
        pr_url: str | None = None,
        wait_ci: float = 0.0,
        poll_s: float = 30.0,
        require_pr_run: bool = True,
    ) -> dict[str, Any]:
        """Set ``status:verified`` ONLY if every workflow run for the head SHA is green.

        When a PR exists for ``head`` (or ``pr_url`` is given) a ``pull_request``
        run must also be registered, so a just-opened PR can never be marked
        verified on the strength of an older push run alone.
        Returns ``{"verified": bool, "sha": ..., "ci": {...}}``.
        """
        if self.dry_run:
            print(f"[DRY-RUN] Would gate status:verified for #{issue_num} on CI of {head}")
            return {"verified": False, "sha": sha or "", "ci": {"state": CI_PENDING, "reason": "dry-run", "runs": []}}
        if pr_url is None:
            pr = self.find_pr_for_branch(head)
            pr_url = (pr or {}).get("url") or (pr or {}).get("html_url") or ""
            sha = sha or (pr or {}).get("headRefOid") or ((pr or {}).get("head") or {}).get("sha")
        sha = sha or self.get_branch_sha(head)
        require = (PR_EVENT,) if (pr_url and require_pr_run) else ()
        result = self.ci_status(sha, wait_s=wait_ci, poll_s=poll_s, require_events=require)
        report = format_ci_report(sha or "", result)
        if result["state"] != CI_SUCCESS:
            print(report, file=sys.stderr)
            print(
                f"[CI-GATE] Refusing to set status:verified on #{issue_num}: CI is {result['state']}. "
                f"Re-run `python3 scripts/gh_ops.py mark-verified --issue {issue_num} --head {head} "
                "--wait-ci 1800` once CI finishes (or fix the failure).",
                file=sys.stderr,
            )
            return {"verified": False, "sha": sha or "", "ci": result, "pr_url": pr_url}
        print(report)
        comment = (
            "[Agent D] Independent verification passed and CI is green on the head SHA."
            + (f" Linked PR: {pr_url}" if pr_url else "")
            + f"\n\n```\n{report}\n```"
        )
        self.transition_issue(issue_num, "status:verified", comment, extra_labels=["role:verifier"])
        return {"verified": True, "sha": sha or "", "ci": result, "pr_url": pr_url}

    def add_label(self, issue_num: int, label: str) -> None:
        """Add a single label without changing the existing ``status:*`` label."""
        if self.dry_run:
            print(f"[DRY-RUN] Would add label '{label}' to issue #{issue_num} in {self.repo}")
            return
        mode = self._ensure_live_auth()
        if mode == "gh":
            self._run_gh(["issue", "edit", str(issue_num), "--add-label", label])
        else:
            self._rest("POST", f"/issues/{issue_num}/labels", {"labels": [label]})
        print(f"Issue #{issue_num} label added: {label}")

    def _run_gh(self, args: list[str]) -> str:
        cmd = [self.gh_bin or "gh", *args]
        if self.repo and not self.repo.startswith("<owner>"):
            cmd.extend(["--repo", self.repo])
        return self._check_output(cmd)

    def sync_labels(self, labels: list[dict[str, str]]) -> None:
        if self.dry_run:
            print(f"[DRY-RUN] Would sync {len(labels)} labels to {self.repo}")
            return
        mode = self._ensure_live_auth()
        for lb in labels:
            if mode == "gh":
                self._run_gh([
                    "label", "create", lb["name"],
                    "--color", lb["color"],
                    "--description", lb["description"],
                    "--force",
                ])
            else:
                encoded = urllib.parse.quote(lb["name"], safe="")
                try:
                    self._rest("PATCH", f"/labels/{encoded}", {
                        "new_name": lb["name"],
                        "color": lb["color"],
                        "description": lb["description"],
                    })
                except RuntimeError:
                    self._rest("POST", "/labels", lb)
        print(f"Synced {len(labels)} labels to {self.repo}.")

    def create_issue(self, title: str, body: str, labels: list[str]) -> dict[str, Any]:
        if self.dry_run:
            out = {"repo": self.repo, "action": "create-issue", "title": title, "labels": labels}
            print("[DRY-RUN]", json.dumps(out, ensure_ascii=False))
            return out
        mode = self._ensure_live_auth()
        if mode == "gh":
            cmd = ["issue", "create", "--title", title, "--body", body]
            for lb in labels:
                cmd.extend(["--label", lb])
            url = self._run_gh(cmd)
            print(url)
            return {"url": url}
        res = self._rest("POST", "/issues", {"title": title, "body": body, "labels": labels})
        print(f"Created Issue #{res.get('number')}: {res.get('html_url')}")
        return res

    def list_issues(self, label: str | None = None, state: str = "open") -> list[dict[str, Any]]:
        if self.dry_run:
            print(f"[DRY-RUN] Would list {state} issues in {self.repo} (label={label or '*'})")
            return []
        mode = self._ensure_live_auth()
        if mode == "gh":
            cmd = ["issue", "list", "--state", state, "--json", "number,title,labels,url"]
            if label:
                cmd.extend(["--label", label])
            items = json.loads(self._run_gh(cmd) or "[]")
        else:
            params = {"state": state, "per_page": "100"}
            if label:
                params["labels"] = label
            q = urllib.parse.urlencode(params)
            raw_items = self._rest("GET", f"/issues?{q}")
            items = [i for i in raw_items if "pull_request" not in i]
        for it in items:
            lbs = [x["name"] if isinstance(x, dict) else str(x) for x in it.get("labels", [])]
            print(f"#{it['number']}  {it['title']}  [{', '.join(lbs)}]")
        return items

    def transition_issue(
        self,
        issue_num: int,
        new_status: str,
        comment: str,
        extra_labels: list[str] | None = None,
    ) -> None:
        add_labels = [new_status, *(extra_labels or [])]
        remove_labels = [s for s in STATUS_LABELS if s != new_status]
        if self.dry_run:
            print(
                "[DRY-RUN]",
                json.dumps(
                    {
                        "repo": self.repo,
                        "issue": issue_num,
                        "add_labels": add_labels,
                        "remove_labels": remove_labels,
                        "comment_preview": comment[:120],
                    },
                    ensure_ascii=False,
                ),
            )
            return
        mode = self._ensure_live_auth()
        if mode == "gh":
            self._run_gh(["issue", "comment", str(issue_num), "--body", comment])
            cmd = ["issue", "edit", str(issue_num)]
            for lb in add_labels:
                cmd.extend(["--add-label", lb])
            for lb in remove_labels:
                cmd.extend(["--remove-label", lb])
            self._run_gh(cmd)
        else:
            self._rest("POST", f"/issues/{issue_num}/comments", {"body": comment})
            issue_data = self._rest("GET", f"/issues/{issue_num}")
            cur = {lb["name"] for lb in issue_data.get("labels", [])}
            updated = sorted((cur - set(remove_labels)) | set(add_labels))
            self._rest("PATCH", f"/issues/{issue_num}", {"labels": updated})
        print(f"Issue #{issue_num} transitioned -> {new_status}")

    def open_pr(
        self,
        issue_num: int,
        head: str,
        base: str,
        title: str,
        body: str,
        *,
        wait_ci: float = 0.0,
        poll_s: float = 30.0,
        require_pr_run: bool = True,
    ) -> dict[str, Any]:
        """Open the linked PR, then set ``status:verified`` only once CI is green.

        If CI is still pending (or failed) the PR stays open and the Issue keeps
        its current status; the result carries ``verified=False``.

        Idempotent: when an open PR from ``head`` into ``base`` already exists
        (e.g. re-running after a ``ci-pending`` exit) it is reused as-is — its
        title/body are not rewritten — and only the CI gate is re-checked.
        """
        if f"Closes #{issue_num}" not in body:
            body = f"Closes #{issue_num}\n\n" + body
        if self.dry_run:
            out = {
                "repo": self.repo,
                "action": "open-pr",
                "issue": issue_num,
                "head": head,
                "base": base,
                "title": title,
                "ci_gate": f"status:verified only after CI is green (wait {wait_ci:g}s)",
            }
            print("[DRY-RUN]", json.dumps(out, ensure_ascii=False))
            return out
        mode = self._ensure_live_auth()
        sha: str | None = None
        existing = self.find_open_pr(head, base)
        if existing:
            pr_url = existing.get("url") or existing.get("html_url") or ""
            sha = existing.get("headRefOid") or (existing.get("head") or {}).get("sha")
            res: dict[str, Any] = {**existing, "url": pr_url, "reused": True}
            print(f"Reusing open PR #{existing.get('number')}: {pr_url} (re-checking CI)")
        elif mode == "gh":
            pr_url = self._run_gh([
                "pr", "create",
                "--head", head,
                "--base", base,
                "--title", title,
                "--body", body,
            ])
            res = {"url": pr_url}
            print(pr_url)
        else:
            res = self._rest("POST", "/pulls", {"title": title, "head": head, "base": base, "body": body})
            pr_url = res.get("html_url", "")
            sha = (res.get("head") or {}).get("sha")
            print(f"Opened PR #{res.get('number')}: {pr_url}")
        gate = self.mark_verified(
            issue_num,
            head,
            sha=sha,
            pr_url=pr_url,
            wait_ci=wait_ci,
            poll_s=poll_s,
            require_pr_run=require_pr_run,
        )
        return {**res, **gate}


def _read_text(inline: str | None, file_path: str | None, default: str = "") -> str:
    if file_path:
        return Path(file_path).read_text(encoding="utf-8")
    return inline if inline is not None else default


def _add_ci_wait_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--wait-ci",
        type=float,
        default=0.0,
        metavar="SECONDS",
        help="Poll the head SHA's workflow runs up to SECONDS before deciding (default 0 = check once)",
    )
    parser.add_argument("--poll-interval", type=float, default=30.0, help="Seconds between CI polls (default 30)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RoofSim 4-Agent GitHub operations helper")
    p.add_argument("--repo", help="GitHub repo slug <owner>/<repo> (defaults to ROOFSIM_GH_REPO or git origin)")
    p.add_argument("--dry-run", action="store_true", help="Print intended GitHub actions without network calls")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("sync-labels", help="[Agent A] Sync .github/labels.json to GitHub")

    p_list = sub.add_parser("list-issues", help="List open GitHub issues optionally filtered by label")
    p_list.add_argument("--label", default=None)
    p_list.add_argument("--state", default="open")

    p_new = sub.add_parser("create-issue", help="[Agent A / Agent B] Create a structured Issue")
    p_new.add_argument("--type", choices=["bug", "test-gap", "feature", "architecture"], required=True)
    p_new.add_argument("--area", required=True, help="Area suffix, e.g. ir, fx-frontend, cost-model, qa")
    p_new.add_argument("--priority", choices=["p0", "p1", "p2"], default="p1")
    p_new.add_argument("--ready", action="store_true", help="Mark immediately as status:ready-for-dev")
    p_new.add_argument("--title", required=True)
    p_new.add_argument("--body", default=None)
    p_new.add_argument("--body-file", default=None)

    p_claim = sub.add_parser("claim-issue", help="[Agent C] Claim an issue and move to status:in-progress")
    p_claim.add_argument("--issue", type=int, required=True)
    p_claim.add_argument("--agent", default="agent-c")
    p_claim.add_argument("--branch", required=True)
    p_claim.add_argument("--plan", default="Diagnosing root cause and preparing isolated fix + unit tests.")

    p_rev = sub.add_parser("mark-review", help="[Agent C] Hand off pushed branch to Agent D for verification")
    p_rev.add_argument("--issue", type=int, required=True)
    p_rev.add_argument("--branch", required=True)
    p_rev.add_argument("--summary", required=True)

    p_chg = sub.add_parser("request-changes", help="[Agent D] Reject verification and return Issue to Agent C")
    p_chg.add_argument("--issue", type=int, required=True)
    p_chg.add_argument("--reason", default=None)
    p_chg.add_argument("--reason-file", default=None)
    p_chg.add_argument("--escalate", action="store_true", help="Add needs:manager-arbitration (>2 loops)")

    p_pr = sub.add_parser("open-pr", help="[Agent D] Open linked PR (Closes #N) after independent verification")
    p_pr.add_argument("--issue", type=int, required=True)
    p_pr.add_argument("--head", required=True)
    p_pr.add_argument("--base", default="main")
    p_pr.add_argument("--title", required=True)
    p_pr.add_argument("--body", default=None)
    p_pr.add_argument("--body-file", default=None)
    _add_ci_wait_args(p_pr)

    p_ver = sub.add_parser(
        "mark-verified",
        help="[Agent D] Set status:verified only if every workflow run for the head SHA is completed/success",
    )
    p_ver.add_argument("--issue", type=int, required=True)
    p_ver.add_argument("--head", required=True, help="Verified branch (its remote head SHA is gated)")
    p_ver.add_argument("--sha", default=None, help="Explicit head SHA (default: PR head or remote branch tip)")
    _add_ci_wait_args(p_ver)

    p_main = sub.add_parser("main-ci", help="[Agent A/B] Print the CI conclusion of the main run for a merge commit")
    p_main.add_argument("--sha", required=True, help="Merge commit SHA on main")
    p_main.add_argument("--branch", default="main")
    p_main.add_argument("--wait", action="store_true", help="Poll until the run completes (see --timeout)")
    p_main.add_argument("--timeout", type=float, default=1800.0, help="Max seconds for --wait (default 1800)")
    p_main.add_argument("--poll-interval", type=float, default=30.0)

    sub.add_parser("status", help="[Agent A] Show board status summary across status:* labels")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    client = GitHubClient(repo=detect_repo_slug(args.repo), dry_run=args.dry_run)

    if args.cmd == "sync-labels":
        labels = json.loads(LABELS_FILE.read_text(encoding="utf-8"))
        client.sync_labels(labels)
    elif args.cmd == "list-issues":
        client.list_issues(label=args.label, state=args.state)
    elif args.cmd == "create-issue":
        role_label = "role:qa" if args.type in ("bug", "test-gap") else "role:manager"
        status_label = "status:ready-for-dev" if args.ready else "status:todo"
        labels = [f"type:{args.type}", f"area:{args.area}", f"priority:{args.priority}", status_label, role_label]
        body = _read_text(args.body, args.body_file)
        client.create_issue(args.title, body, labels)
    elif args.cmd == "claim-issue":
        comment = f"[{args.agent}] Claimed Issue #{args.issue}.\n- Working branch: `{args.branch}`\n- Plan: {args.plan}"
        client.transition_issue(args.issue, "status:in-progress", comment, extra_labels=["role:dev"])
    elif args.cmd == "mark-review":
        comment = (
            f"[Agent C] Implementation pushed on branch `{args.branch}` and ready for independent verification by Agent D.\n\n"
            f"Summary:\n{args.summary}"
        )
        client.transition_issue(args.issue, "status:ready-for-review", comment, extra_labels=["role:verifier"])
    elif args.cmd == "request-changes":
        reason = _read_text(args.reason, args.reason_file, default="Verification failed; see review notes.")
        extra = ["needs:manager-arbitration"] if args.escalate else []
        comment = f"[Agent D] Verification FAILED — returning to Agent C.\n\n{reason}"
        client.transition_issue(args.issue, "status:changes-requested", comment, extra_labels=extra)
    elif args.cmd == "open-pr":
        body = _read_text(args.body, args.body_file, default=f"Closes #{args.issue}\n\nVerified by Agent D.")
        res = client.open_pr(
            args.issue, args.head, args.base, args.title, body,
            wait_ci=args.wait_ci, poll_s=args.poll_interval,
        )
        if not args.dry_run and not res.get("verified"):
            return CI_EXIT_CODES.get(str((res.get("ci") or {}).get("state")), 1)
    elif args.cmd == "mark-verified":
        res = client.mark_verified(
            args.issue, args.head, sha=args.sha, wait_ci=args.wait_ci, poll_s=args.poll_interval,
        )
        if not args.dry_run and not res.get("verified"):
            return CI_EXIT_CODES.get(str((res.get("ci") or {}).get("state")), 1)
    elif args.cmd == "main-ci":
        if args.dry_run:
            print(f"[DRY-RUN] Would report the {args.branch} CI conclusion for {args.sha}")
            return 0
        res = client.ci_status(
            args.sha,
            wait_s=args.timeout if args.wait else 0.0,
            poll_s=args.poll_interval,
            branch=args.branch,
            event="push",
        )
        print(format_ci_report(args.sha, res))
        print(f"conclusion: {res['state']}")
        return CI_EXIT_CODES.get(res["state"], 1)
    elif args.cmd == "status":
        for st in STATUS_LABELS:
            print(f"\n=== {st} ===")
            client.list_issues(label=st)
    return 0


if __name__ == "__main__":
    sys.exit(main())
