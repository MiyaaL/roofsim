#!/usr/bin/env python3
"""RoofSim Multi-Agent Configuration Resolver & Claude Code Launcher.

Loads tracked defaults from `configs/agents/agents.default.json` and merges
gitignored local overrides from `configs/agents/agents.local.json` (plus optional
environment variables). Secrets are strictly redacted in all diagnostics and never
written to git-tracked files.

Defaults:
  - Agent A: User's current active session (`backend = current_session`)
  - Agent B (QA) & Agent C (Dev): Local Claude Code -> MaaS DeepSeek (`deepseek-v4.1-flash-1017`)
  - Agent D (Verifier/PR): Local Claude Code -> MaaS Kimi (`kimi-k3.1-pro`)
  - MaaS Base URL: `https://maas-api.x2robot.com/`
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "agents" / "agents.default.json"
LOCAL_CONFIG_PATH = REPO_ROOT / "configs" / "agents" / "agents.local.json"
#: Env var that redirects the gitignored local config (used by hermetic tests / CI).
LOCAL_CONFIG_ENV = "ROOFSIM_AGENTS_LOCAL_CONFIG"
SCRIPTS_DIR = Path(__file__).resolve().parent
SECRET_KEY_HINTS = ("token", "key", "secret", "password", "auth")
DEFAULT_LOG_DIR = "/tmp/roofsim-agent-logs"

#: Fallbacks when ``runtime.agent_timeout_s`` / ``runtime.done_grace_s`` /
#: ``runtime.status_poll_s`` are absent from the config (Issue #70).
DEFAULT_AGENT_TIMEOUT_S = 5400.0
DEFAULT_DONE_GRACE_S = 120.0
DEFAULT_STATUS_POLL_S = 60.0
#: Per-request timeout of the done-status watcher's GitHub calls.
STATUS_PROBE_TIMEOUT_S = 20.0
#: Seconds between SIGTERM and SIGKILL when tearing down an agent's process group.
KILL_GRACE_S = 10.0
#: Exit code reported when the wall-clock limit fires (same as coreutils ``timeout``).
TIMEOUT_EXIT_CODE = 124

#: Receipt statuses for a forced termination.
TIMEOUT_STATUS = "timeout"
OUTCOME_EXITED = "exited"
OUTCOME_TIMEOUT = "timeout"
OUTCOME_DONE_GRACE = "done-grace"

#: Issue status labels that mean "this agent's work is done" per role.
DONE_STATUSES_BY_ROLE = {
    "dev": ("status:ready-for-review", "status:verified"),
    "qa": ("status:ready-for-review", "status:verified"),
    "verifier": ("status:verified", "status:changes-requested"),
}

#: Top-level keys of the compact receipt emitted by ``--receipt``.
RECEIPT_FIELDS = (
    "issue",
    "agent",
    "status",
    "branch",
    "commit_sha",
    "files_changed",
    "tests_passed",
    "pr_url",
    "log_path",
    "blockers",
)

_SECRET_PATTERNS = re.compile(
    r"(ghp_[A-Za-z0-9_]{8,}|github_pat_[A-Za-z0-9_]{8,}|"
    r"sk-[A-Za-z0-9_\-]{8,}|Bearer\s+[A-Za-z0-9._\-]+)"
)
_PR_URL_RE = re.compile(r"https://github\.com/[\w./\-]+/pull/\d+")


def redact_text(text: Any) -> str:
    """Redact well-known secret shapes and any live env token values from a string."""
    if text is None:
        return ""
    out = str(text)
    out = _SECRET_PATTERNS.sub("<REDACTED>", out)
    for env_name in ("GITHUB_TOKEN", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if len(val) >= 8:
            out = out.replace(val, "<REDACTED>")
    return out


def _clean_receipt_value(value: Any) -> Any:
    """Make each receipt value single-line and secret-free."""
    if isinstance(value, list):
        return [_clean_receipt_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _clean_receipt_value(v) for k, v in value.items()}
    if isinstance(value, str):
        return redact_text(" ".join(value.split()))
    return value


def format_receipt(receipt: dict[str, Any]) -> str:
    """Format the compact receipt as ``< 15`` lines of indented JSON (10 keys -> 12 lines)."""
    ordered = {key: _clean_receipt_value(receipt.get(key)) for key in RECEIPT_FIELDS}
    for key, value in receipt.items():
        if key not in ordered:
            ordered[key] = _clean_receipt_value(value)
    text = json.dumps(ordered, indent=2, ensure_ascii=False)
    # Safety valve: the contract is strictly fewer than 15 lines.
    if len(text.splitlines()) >= 15:
        text = json.dumps(ordered, ensure_ascii=False)
    return text


def _git_output(cwd: str, args: list[str]) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", cwd, *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
    except Exception:
        return ""
    return res.stdout.strip() if res.returncode == 0 else ""


def _infer_status(output: str) -> str:
    for label in (
        "status:verified",
        "status:ready-for-review",
        "status:changes-requested",
        "status:in-progress",
        "status:ready-for-dev",
    ):
        if label in output:
            return label
    if re.search(r"changes requested|changes-requested", output, re.IGNORECASE):
        return "status:changes-requested"
    if re.search(r"\bverified\b", output, re.IGNORECASE):
        return "status:verified"
    return "unknown"


def _infer_tests_passed(output: str) -> str | None:
    m = re.search(r"Ran (\d+) tests?", output)
    if m and re.search(r"\bOK\b", output):
        return f"{m.group(1)} passed"
    m = re.search(r"(\d+) passed", output)
    if m:
        return f"{m.group(1)} passed"
    return None


def build_receipt(
    *,
    issue: int | None,
    agent: str,
    cwd: str,
    output: str = "",
    log_path: str = "",
    status: str | None = None,
    branch: str | None = None,
    commit_sha: str | None = None,
    files_changed: list[str] | None = None,
    pr_url: str | None = None,
    blockers: list[str] | None = None,
) -> dict[str, Any]:
    """Derive the compact receipt payload from git state and the captured transcript."""
    output = output or ""
    branch = branch if branch is not None else _git_output(cwd, ["rev-parse", "--abbrev-ref", "HEAD"])
    commit_sha = commit_sha if commit_sha is not None else _git_output(cwd, ["rev-parse", "HEAD"])
    if files_changed is None:
        diff = _git_output(cwd, ["diff", "--name-only", "origin/main...HEAD"])
        if not diff:
            porcelain = _git_output(cwd, ["status", "--porcelain"])
            diff = "\n".join(line[3:] for line in porcelain.splitlines() if len(line) > 3)
        files_changed = [f for f in diff.splitlines() if f.strip()]
    if pr_url is None:
        match = _PR_URL_RE.search(output)
        pr_url = match.group(0) if match else ""
    if status is None:
        status = _infer_status(output)
    if blockers is None:
        blockers = [
            line.strip()
            for line in output.splitlines()
            if re.search(r"\bBLOCKER\b|^blockers?\s*:", line.strip(), re.IGNORECASE)
        ]
    return {
        "issue": issue,
        "agent": agent,
        "status": status,
        "branch": branch,
        "commit_sha": commit_sha,
        "files_changed": files_changed,
        "tests_passed": _infer_tests_passed(output),
        "pr_url": pr_url,
        "log_path": log_path,
        "blockers": blockers,
    }


def _format_issue_labels(labels: list[Any]) -> str:
    names = [lb["name"] if isinstance(lb, dict) else str(lb) for lb in labels]
    return ", ".join(names) if names else "(none)"


def resolve_ruff_command(python_bin: str | None = None) -> str:
    """Prefer the ``ruff`` executable installed beside the configured Python binary."""
    candidates: list[Path] = []
    if python_bin and (os.sep in python_bin or "/" in python_bin):
        candidates.append(Path(python_bin).with_name("ruff"))
    exe = Path(sys.executable)
    if exe.name:
        candidates.append(exe.with_name("ruff"))
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return "ruff"


def hydrate_issue_task(
    issue_num: int,
    agent_id: str,
    comment_limit: int = 5,
    client: Any = None,
    python_bin: str | None = None,
) -> str:
    """Build a role-appropriate prompt from live GitHub Issue state.

    The ``client`` argument is injectable so unit tests can run fully offline.
    """
    if client is None:
        if str(SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPTS_DIR))
        import gh_ops  # local import keeps agent_runner importable in isolation

        client = gh_ops.GitHubClient(repo=gh_ops.detect_repo_slug())

    issue = client.get_issue(issue_num) or {}
    comments = client.list_issue_comments(issue_num, limit=comment_limit) or []

    title = str(issue.get("title", "") or "").strip()
    body = str(issue.get("body", "") or "").strip()
    labels = _format_issue_labels(issue.get("labels", []) or [])

    comment_lines = []
    for c in comments:
        author = c.get("author") or c.get("user", {}).get("login", "") if isinstance(c, dict) else ""
        body_text = str(c.get("body", "") or "").strip() if isinstance(c, dict) else ""
        if body_text:
            comment_lines.append(f"- @{author or 'unknown'}: {body_text}")
    comment_block = "\n".join(comment_lines) if comment_lines else "- (no review comments yet)"

    header = (
        f"GitHub Issue #{issue_num}: {title}\n"
        f"Labels: {labels}\n\n"
        f"Issue body:\n{body or '(empty)'}\n\n"
        f"Recent review comments (oldest first, last {comment_limit}):\n{comment_block}\n"
    )

    ruff_cmd = resolve_ruff_command(python_bin)

    if agent_id != "agent_d":
        role = (
            "You are the DEV/FIX agent for this Issue. Work ONLY in your isolated branch/worktree.\n"
            f"1. Claim the issue if needed:\n"
            f"   python3 scripts/gh_ops.py claim-issue --issue {issue_num} --agent {agent_id} --branch <branch> --plan \"...\"\n"
            "2. Diagnose the root cause (zero model hardcoding, no hard PyTorch dependency in core packages).\n"
            "3. Implement the fix/feature and add thorough unit tests.\n"
            "4. Run the full test suites and record exact command output.\n"
            f"   Lint gate (MUST report 0 errors before you commit/push): {ruff_cmd} check src tests scripts\n"
            "5. Commit, push your branch to origin, and hand off to Agent D:\n"
            f"   python3 scripts/gh_ops.py mark-review --issue {issue_num} --branch <branch> --summary \"...\"\n"
            "Do NOT open the final PR and do NOT merge to main — that is Agent D's gate."
        )
    else:
        role = (
            "You are the INDEPENDENT VERIFIER (Agent D, cross-model audit) for this Issue.\n"
            f"1. Fetch origin and check out the dev branch in a clean detached worktree (verify-issue-{issue_num}).\n"
            "2. Reproduce the Issue / acceptance criteria independent of the dev agent.\n"
            "3. Run the full unittest + pytest suites, the ruff lint gate "
            f"(`{ruff_cmd} check src tests scripts`), schema/config validation, and architecture audit.\n"
            "4. If defects remain, reject with a concrete checklist:\n"
            f"   python3 scripts/gh_ops.py request-changes --issue {issue_num} --reason-file <file>\n"
            "5. If everything passes (ruff MUST report 0 errors), open the linked PR; it is marked "
            "status:verified ONLY once every CI run for the head SHA is completed/success:\n"
            f"   python3 scripts/gh_ops.py open-pr --issue {issue_num} --head <branch> --base main "
            f"--title \"... (#{issue_num})\" --body-file <file> --wait-ci 1800\n"
            "   If CI is still pending when the wait ends, re-check later with\n"
            f"   python3 scripts/gh_ops.py mark-verified --issue {issue_num} --head <branch> --wait-ci 1800\n"
            "   If CI failed, do NOT mark verified: request changes instead.\n"
            f"The PR body MUST include `Closes #{issue_num}` plus exact command outputs."
        )

    return f"{header}\nInstructions:\n{role}\n"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def redact_dict(obj: Any, key_name: str = "") -> Any:
    if isinstance(obj, dict):
        return {k: redact_dict(v, k) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact_dict(x, key_name) for x in obj]
    if isinstance(obj, str) and obj and any(h in key_name.lower() for h in SECRET_KEY_HINTS):
        if key_name.lower().endswith("_env"):
            return obj
        return f"<REDACTED len={len(obj)}>"
    return obj


def resolve_local_config_path(explicit: str | Path | None = None) -> Path:
    """Return the local-override config path.

    Priority: explicit argument (``--local-config``) > ``$ROOFSIM_AGENTS_LOCAL_CONFIG``
    > ``configs/agents/agents.local.json``. A non-existent path simply means
    "no local overrides" (pinned team defaults only).
    """
    if explicit:
        return Path(explicit).expanduser()
    env_val = os.environ.get(LOCAL_CONFIG_ENV, "").strip()
    if env_val:
        return Path(env_val).expanduser()
    return LOCAL_CONFIG_PATH


def load_effective_config(
    default_path: Path = DEFAULT_CONFIG_PATH,
    local_path: Path | None = None,
) -> dict[str, Any]:
    local_path = resolve_local_config_path(local_path)
    cfg = json.loads(default_path.read_text(encoding="utf-8"))
    cfg.setdefault("secrets", {})
    cfg.setdefault("github", {})
    local_loaded = False
    if local_path.exists():
        local_raw = json.loads(local_path.read_text(encoding="utf-8"))
        local_loaded = True
        if "maas_base_url" in local_raw and local_raw["maas_base_url"]:
            cfg["maas_base_url"] = local_raw["maas_base_url"]
        for section in ("runtime", "secrets", "github"):
            if isinstance(local_raw.get(section), dict):
                cfg[section] = _deep_merge(cfg.get(section, {}), local_raw[section])
        for agent_id, overrides in local_raw.get("agent_overrides", {}).items():
            if agent_id in cfg["agents"] and isinstance(overrides, dict):
                cfg["agents"][agent_id] = _deep_merge(cfg["agents"][agent_id], overrides)
    cfg["_meta"] = {
        "default_config": str(default_path),
        "local_config": str(local_path),
        "local_config_loaded": local_loaded,
    }
    return cfg


def _resolve_maas_auth_token(cfg: dict[str, Any]) -> tuple[str, str]:
    """Resolve MaaS auth token without ever logging its value.

    Priority:
      1. `secrets.maas_auth_token` in gitignored `agents.local.json`
      2. Env var named by `secrets.maas_auth_token_env` (default `ANTHROPIC_AUTH_TOKEN`)
      3. Inherited `env.ANTHROPIC_AUTH_TOKEN` inside `~/.claude/settings.json`
    """
    secrets = cfg.get("secrets", {})
    direct = str(secrets.get("maas_auth_token", "") or "").strip()
    if direct:
        return direct, "agents.local.json"
    env_name = str(secrets.get("maas_auth_token_env", "ANTHROPIC_AUTH_TOKEN") or "ANTHROPIC_AUTH_TOKEN")
    from_env = os.environ.get(env_name, "").strip()
    if from_env:
        return from_env, f"env:{env_name}"
    settings_path_raw = cfg.get("runtime", {}).get("inherit_claude_settings", "~/.claude/settings.json")
    settings_path = Path(os.path.expanduser(settings_path_raw))
    if settings_path.exists():
        try:
            sdata = json.loads(settings_path.read_text(encoding="utf-8"))
            tok = str(sdata.get("env", {}).get("ANTHROPIC_AUTH_TOKEN", "") or "").strip()
            if tok:
                return tok, str(settings_path)
        except Exception:
            pass
    return "", "missing"


def _resolve_github_token(cfg: dict[str, Any]) -> tuple[str, str]:
    secrets = cfg.get("secrets", {})
    direct = str(secrets.get("github_token", "") or "").strip()
    if direct:
        return direct, "agents.local.json"
    env_name = str(secrets.get("github_token_env", "GITHUB_TOKEN") or "GITHUB_TOKEN")
    from_env = os.environ.get(env_name, "").strip()
    if from_env:
        return from_env, f"env:{env_name}"
    return "", "missing"


def build_agent_launch_spec(
    agent_id: str,
    cfg: dict[str, Any],
    *,
    task: str | None = None,
    worktree: str | None = None,
    print_mode: bool = False,
    extra_claude_args: list[str] | None = None,
) -> tuple[list[str], dict[str, str], str]:
    agents = cfg.get("agents", {})
    if agent_id not in agents:
        raise ValueError(f"Unknown agent '{agent_id}'. Expected one of: {', '.join(sorted(agents))}")
    agent = agents[agent_id]
    if agent.get("backend") == "current_session":
        raise ValueError(
            f"'{agent_id}' ({agent.get('display_name')}) uses backend='current_session' "
            "and runs directly in the user's current active session rather than spawning a subprocess."
        )

    runtime = cfg["runtime"]
    claude_bin = str(runtime.get("claude_bin", "claude"))
    base_url = str(cfg["maas_base_url"]).strip().rstrip("/")
    model = str(agent["model"])
    small_fast = str(runtime.get("small_fast_model", "GLM-5.3"))

    prompt_path = REPO_ROOT / str(agent["prompt_file"])
    role_prompt = prompt_path.read_text(encoding="utf-8").strip() if prompt_path.exists() else ""

    cmd = [claude_bin, "--model", model]
    perm_mode = agent.get("permission_mode")
    if perm_mode:
        cmd.extend(["--permission-mode", str(perm_mode)])
    if role_prompt:
        cmd.extend(["--append-system-prompt", role_prompt])
    if print_mode:
        cmd.append("-p")
    if extra_claude_args:
        cmd.extend(extra_claude_args)
    if task:
        cmd.append(task)

    env = os.environ.copy()
    env["ANTHROPIC_BASE_URL"] = base_url
    env["ANTHROPIC_MODEL"] = model
    env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = model
    env["ANTHROPIC_DEFAULT_OPUS_MODEL"] = model
    env["ANTHROPIC_SMALL_FAST_MODEL"] = small_fast
    env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = small_fast
    env["ANTHROPIC_CUSTOM_HEADERS"] = str(runtime.get("anthropic_custom_headers", "anthropic-version: 2023-06-01"))
    env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] = str(runtime.get("auto_compact_window", 900000))
    env["API_TIMEOUT_MS"] = str(runtime.get("api_timeout_ms", 600000))
    env["BASH_DEFAULT_TIMEOUT_MS"] = str(runtime.get("bash_timeout_ms", 600000))
    env["BASH_MAX_TIMEOUT_MS"] = str(runtime.get("bash_timeout_ms", 600000))
    if runtime.get("disable_nonessential_traffic", True):
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    env["ROOFSIM_AGENT_ID"] = agent_id
    env["ROOFSIM_AGENT_ROLE"] = str(agent["role"])

    maas_token, _ = _resolve_maas_auth_token(cfg)
    if maas_token:
        env["ANTHROPIC_AUTH_TOKEN"] = maas_token
        env.setdefault("ANTHROPIC_API_KEY", "")

    gh_token, _ = _resolve_github_token(cfg)
    if gh_token:
        env["GITHUB_TOKEN"] = gh_token
    gh_repo = str(cfg.get("github", {}).get("repo", "") or "").strip()
    if gh_repo:
        env["ROOFSIM_GH_REPO"] = gh_repo

    cwd = str(Path(worktree).resolve()) if worktree else str(REPO_ROOT)
    return cmd, env, cwd


# --------------------------------------------------------------------------- #
# Supervised launch: wall-clock timeout + "work done but still alive" grace.
# --------------------------------------------------------------------------- #
def _kill_process_group(proc: Any, sig: int, *, own_group: bool = True) -> None:
    """Signal the agent's whole process group (``own_group``), else just the process.

    Headless runs are started with ``start_new_session=True``, so the group id is
    the agent's pid and ``killpg`` also reaches its tool subprocesses even after
    the leader itself has exited.
    """
    if own_group and hasattr(os, "killpg"):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        return
    try:
        if proc.poll() is None:
            proc.send_signal(sig)
    except Exception:
        pass


def terminate_process_tree(
    proc: Any,
    *,
    kill_grace_s: float = KILL_GRACE_S,
    killer: Callable[[Any, int], None] = _kill_process_group,
) -> None:
    """SIGTERM the process group, then SIGKILL whatever is left after ``kill_grace_s``."""
    killer(proc, signal.SIGTERM)
    try:
        proc.wait(timeout=max(0.0, kill_grace_s))
        # The leader is gone; still reap stragglers that ignored SIGTERM.
        killer(proc, getattr(signal, "SIGKILL", signal.SIGTERM))
        return
    except subprocess.TimeoutExpired:
        pass
    killer(proc, getattr(signal, "SIGKILL", signal.SIGTERM))
    try:
        proc.wait(timeout=max(1.0, kill_grace_s))
    except subprocess.TimeoutExpired:
        pass


def _drain(stream: Any, sink: list[str]) -> threading.Thread | None:
    if stream is None:
        return None

    def _pump() -> None:
        try:
            for chunk in iter(lambda: stream.read(8192), ""):
                sink.append(chunk)
        except Exception:
            pass

    t = threading.Thread(target=_pump, daemon=True)
    t.start()
    return t


class _AsyncCheck:
    """Run a boolean probe on a daemon thread; the caller never blocks on it.

    ``start()`` launches one probe (ignored while one is in flight); ``result()``
    is sticky-``True`` once any probe returned ``True``. Probe exceptions count
    as ``False``.
    """

    def __init__(self, check: Callable[[], bool]) -> None:
        self._check = check
        self._thread: threading.Thread | None = None
        self._done = threading.Event()

    def idle(self) -> bool:
        return self._thread is None or not self._thread.is_alive()

    def start(self) -> None:
        if not self.idle():
            return

        def _probe() -> None:
            try:
                if self._check():
                    self._done.set()
            except Exception:
                pass

        self._thread = threading.Thread(target=_probe, daemon=True)
        self._thread.start()

    def wait(self, timeout_s: float) -> bool:
        """Join the in-flight probe for at most ``timeout_s`` seconds; return ``result()``."""
        if self._thread is not None:
            self._thread.join(timeout=timeout_s)
        return self.result()

    def result(self) -> bool:
        return self._done.is_set()


def supervise_agent(
    cmd: list[str],
    *,
    cwd: str,
    env: dict[str, str],
    capture: bool,
    stdin: Any = None,
    timeout_s: float | None = None,
    done_check: Callable[[], bool] | None = None,
    done_grace_s: float = DEFAULT_DONE_GRACE_S,
    poll_s: float = DEFAULT_STATUS_POLL_S,
    tick_s: float = 1.0,
    kill_grace_s: float = KILL_GRACE_S,
    popen: Callable[..., Any] | None = None,
    killer: Callable[[Any, int], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run the agent and enforce the wall-clock limit and the done-grace rule.

    - ``timeout_s`` (``None``/``<= 0`` = unlimited): on expiry the agent's
      process group is terminated -> ``outcome="timeout"``, exit code 124.
    - ``done_check``: polled every ``poll_s``; once it returns ``True`` (the Issue
      reached the agent's target status) the agent gets ``done_grace_s`` more
      seconds to exit on its own, then it is terminated -> ``outcome="done-grace"``
      (the run counts as successful: the work is done).

    ``popen`` / ``killer`` / ``clock`` / ``sleep`` are injectable for offline tests.
    """
    popen = popen or subprocess.Popen
    kwargs: dict[str, Any] = {"cwd": cwd, "env": env}
    if capture:
        kwargs.update({"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True})
        # A headless agent gets its own session/process group so the whole tree
        # (claude + tool subprocesses) can be torn down together. Interactive runs
        # keep the terminal's foreground group (a new session would lose the TTY).
        if os.name == "posix":
            kwargs["start_new_session"] = True
    own_group = bool(kwargs.get("start_new_session"))
    if killer is None:
        def killer(p: Any, sig: int) -> None:
            _kill_process_group(p, sig, own_group=own_group)
    if stdin is not None:
        kwargs["stdin"] = stdin
    proc = popen(cmd, **kwargs)
    out_chunks: list[str] = []
    err_chunks: list[str] = []
    readers = [
        _drain(getattr(proc, "stdout", None), out_chunks) if capture else None,
        _drain(getattr(proc, "stderr", None), err_chunks) if capture else None,
    ]

    start = clock()
    deadline = start + float(timeout_s) if timeout_s and timeout_s > 0 else None
    next_poll = start + max(0.0, float(poll_s)) if done_check else None
    poller = _AsyncCheck(done_check) if done_check else None
    done_at: float | None = None
    outcome = OUTCOME_EXITED

    while proc.poll() is None:
        now = clock()
        if deadline is not None and now >= deadline:
            outcome = OUTCOME_TIMEOUT
            break
        if done_at is not None and now >= done_at + max(0.0, float(done_grace_s)):
            outcome = OUTCOME_DONE_GRACE
            break
        if poller is not None and done_at is None:
            if poller.result():
                done_at = now
            elif next_poll is not None and now >= next_poll and poller.idle():
                # The status probe runs off-thread: a hung GitHub call can only
                # delay done-detection, never the wall-clock deadline above.
                poller.start()
                # Fast probes resolve within this tick; a hung one is abandoned
                # after ``tick_s`` real seconds and re-checked on later ticks.
                if poller.wait(max(0.0, float(tick_s))):
                    done_at = now
                next_poll = now + max(0.1, float(poll_s))
        sleep(tick_s)

    if outcome != OUTCOME_EXITED:
        terminate_process_tree(proc, kill_grace_s=kill_grace_s, killer=killer)
    for t in readers:
        if t is not None:
            t.join(timeout=5.0)
    if capture:
        for stream in (getattr(proc, "stdout", None), getattr(proc, "stderr", None)):
            with contextlib.suppress(Exception):
                if stream is not None:
                    stream.close()

    rc = proc.poll()
    if outcome == OUTCOME_TIMEOUT:
        rc = TIMEOUT_EXIT_CODE
    elif outcome == OUTCOME_DONE_GRACE:
        rc = 0
    return {
        "returncode": int(rc if rc is not None else TIMEOUT_EXIT_CODE),
        "stdout": "".join(out_chunks),
        "stderr": "".join(err_chunks),
        "outcome": outcome,
        "elapsed_s": round(clock() - start, 3),
    }


def resolve_supervision(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, float | None]:
    """CLI flags override ``runtime.agent_timeout_s`` / ``done_grace_s`` / ``status_poll_s``."""
    runtime = cfg.get("runtime", {}) or {}

    def pick(flag: str, key: str, fallback: float) -> float:
        val = getattr(args, flag, None)
        if val is None:
            val = runtime.get(key, fallback)
        try:
            return float(val)
        except (TypeError, ValueError):
            return fallback

    timeout = pick("timeout", "agent_timeout_s", DEFAULT_AGENT_TIMEOUT_S)
    return {
        "timeout_s": timeout if timeout > 0 else None,
        "done_grace_s": max(0.0, pick("done_grace", "done_grace_s", DEFAULT_DONE_GRACE_S)),
        "poll_s": max(1.0, pick("status_poll", "status_poll_s", DEFAULT_STATUS_POLL_S)),
    }


def done_statuses_for(agent_id: str, cfg: dict[str, Any]) -> tuple[str, ...]:
    role = str((cfg.get("agents", {}).get(agent_id) or {}).get("role", "dev"))
    return DONE_STATUSES_BY_ROLE.get(role, DONE_STATUSES_BY_ROLE["dev"])


def make_issue_done_check(
    issue_num: int,
    targets: tuple[str, ...] | list[str],
    client: Any = None,
) -> Callable[[], bool]:
    """Return a poller that is ``True`` once the Issue *moves into* one of ``targets``.

    The status at launch is snapshotted: an Issue that already sits in a target
    status (e.g. a manual re-run) only counts as done after it changes status
    and lands in a target again, so a fresh run is never killed prematurely.
    """
    if client is None:
        if str(SCRIPTS_DIR) not in sys.path:
            sys.path.insert(0, str(SCRIPTS_DIR))
        import gh_ops

        # Bounded transport: every status probe times out (gh subprocess + REST).
        client = gh_ops.GitHubClient(repo=gh_ops.detect_repo_slug(), retries=1, timeout=STATUS_PROBE_TIMEOUT_S)

    def current() -> str:
        issue = client.get_issue(issue_num) or {}
        for lb in issue.get("labels", []) or []:
            name = lb["name"] if isinstance(lb, dict) else str(lb)
            if name.startswith("status:"):
                return name
        return ""

    try:
        initial = current()
    except Exception:
        initial = ""
    state = {"left_initial": initial not in targets}

    def check() -> bool:
        status = current()
        if status != initial:
            state["left_initial"] = True
        return state["left_initial"] and status in targets

    return check


def _cmd_show(args: argparse.Namespace) -> int:
    cfg = load_effective_config(local_path=getattr(args, "local_config", None))
    if args.json:
        print(json.dumps(redact_dict(cfg), indent=2, ensure_ascii=False))
        return 0
    _, maas_src = _resolve_maas_auth_token(cfg)
    _, gh_src = _resolve_github_token(cfg)
    print(f"MaaS Base URL : {cfg['maas_base_url']}")
    print(f"Local Config  : {cfg['_meta']['local_config']} (loaded={cfg['_meta']['local_config_loaded']})")
    print(f"Claude Bin    : {cfg['runtime'].get('claude_bin')}")
    print(f"Python Bin    : {cfg['runtime'].get('python_bin')}")
    print(f"MaaS Auth     : {maas_src}")
    print(f"GitHub Token  : {gh_src} (repo={cfg.get('github', {}).get('repo', 'auto')})")
    print("\nAgents:")
    for aid, info in cfg["agents"].items():
        print(
            f"  {aid:8s} | role={info['role']:8s} | backend={info['backend']:15s} "
            f"| model={info['model']:26s} ({info['model_family']})"
        )
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg = load_effective_config(local_path=getattr(args, "local_config", None))
    ok = True
    claude_bin = str(cfg["runtime"].get("claude_bin", "claude"))
    claude_found = Path(claude_bin).exists() or shutil.which(claude_bin) is not None
    print(f"[{'OK' if claude_found else 'FAIL'}] claude binary: {claude_bin}")
    ok &= claude_found

    py_bin = str(cfg["runtime"].get("python_bin", "python3"))
    py_found = Path(py_bin).exists() or shutil.which(py_bin) is not None
    print(f"[{'OK' if py_found else 'FAIL'}] python binary: {py_bin}")
    ok &= py_found

    maas_tok, maas_src = _resolve_maas_auth_token(cfg)
    has_maas = bool(maas_tok)
    print(f"[{'OK' if has_maas else 'WARN'}] MaaS auth token: source={maas_src} (present={has_maas})")

    gh_tok, gh_src = _resolve_github_token(cfg)
    has_gh_cli = shutil.which("gh") is not None
    print(f"[{'OK' if (gh_tok or has_gh_cli) else 'WARN'}] GitHub API auth: token_source={gh_src}, gh_cli={has_gh_cli}")

    # Verify local private file is gitignored
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", "configs/agents/agents.local.json"],
        check=False,
    )
    ignored = res.returncode == 0
    print(f"[{'OK' if ignored else 'FAIL'}] gitignore protects configs/agents/agents.local.json: {ignored}")
    ok &= ignored
    return 0 if ok else 1


def _write_transcript(
    log_dir: str,
    agent: str,
    issue: int | None,
    cmd: list[str],
    stdout: str,
    stderr: str,
) -> str:
    """Persist the full (redacted) transcript to the log dir; return the log path."""
    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    tag = f"issue{issue}" if issue else "noissue"
    log_path = out_dir / f"{agent}-{tag}-{stamp}.log"
    try:
        cmd_tail = [redact_text(part) for part in cmd]
    except Exception:
        cmd_tail = cmd
    log_path.write_text(
        "\n".join(
            [
                f"# agent: {agent}",
                f"# issue: {issue}",
                f"# cwd: {os.getcwd()}",
                f"# cmd: {' '.join(cmd_tail)}",
                "",
                "===== STDOUT =====",
                redact_text(stdout or ""),
                "===== STDERR =====",
                redact_text(stderr or ""),
                "",
            ]
        ),
        encoding="utf-8",
    )
    return str(log_path)


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_effective_config(local_path=getattr(args, "local_config", None))

    task = args.task
    if getattr(args, "issue", None):
        if args.dry_run:
            # Dry-run must stay fully offline: never fetch the Issue over the network.
            hydrated = f"[dry-run] Issue #{args.issue} context not fetched."
        else:
            hydrated = hydrate_issue_task(
                args.issue,
                args.agent,
                comment_limit=getattr(args, "comment_limit", 5),
                python_bin=str(cfg.get("runtime", {}).get("python_bin", "python3")),
            )
        task = f"{task}\n\n--- Auto-hydrated Issue #{args.issue} context ---\n{hydrated}" if task else hydrated

    try:
        cmd, env, cwd = build_agent_launch_spec(
            args.agent,
            cfg,
            task=task,
            worktree=args.worktree,
            print_mode=args.print_mode,
            extra_claude_args=args.claude_arg,
        )
    except ValueError as exc:
        print(f"[INFO] {exc}", file=sys.stderr)
        return 2

    supervision = resolve_supervision(cfg, args)

    if args.dry_run:
        preview = {
            "agent": args.agent,
            "issue": getattr(args, "issue", None),
            "cwd": cwd,
            "cmd_head": cmd[:5],
            "model": env["ANTHROPIC_MODEL"],
            "anthropic_base_url": env["ANTHROPIC_BASE_URL"],
            "small_fast_model": env["ANTHROPIC_SMALL_FAST_MODEL"],
            "auth_token_present": bool(env.get("ANTHROPIC_AUTH_TOKEN")),
            "github_token_present": bool(env.get("GITHUB_TOKEN")),
            "print_mode": args.print_mode,
            "receipt": args.receipt,
            "stdin": "DEVNULL" if args.print_mode else "inherit",
            "task_preview": redact_text((task or "")[:160]),
            "timeout_s": supervision["timeout_s"],
            "done_grace_s": supervision["done_grace_s"],
        }
        print("[DRY-RUN]", json.dumps(preview, indent=2, ensure_ascii=False))
        return 0

    log_dir = getattr(args, "log_dir", DEFAULT_LOG_DIR)
    capture = bool(args.print_mode or args.receipt)
    # In print mode we must never steal a parent process's piped stdin.
    stdin = subprocess.DEVNULL if args.print_mode else None
    done_check = None
    issue_num = getattr(args, "issue", None)
    if issue_num and capture and supervision["done_grace_s"] is not None:
        try:
            done_check = make_issue_done_check(issue_num, done_statuses_for(args.agent, cfg))
        except Exception as exc:  # no GitHub transport: only the wall-clock limit applies
            print(f"[WARN] done-status watcher disabled: {exc}", file=sys.stderr)

    result = supervise_agent(
        cmd,
        cwd=cwd,
        env=env,
        capture=capture,
        stdin=stdin,
        timeout_s=supervision["timeout_s"],
        done_check=done_check,
        done_grace_s=float(supervision["done_grace_s"] or 0.0),
        poll_s=float(supervision["poll_s"] or DEFAULT_STATUS_POLL_S),
    )
    stdout = result["stdout"]
    stderr = result["stderr"]
    outcome = result["outcome"]
    if outcome == OUTCOME_TIMEOUT:
        note = (
            f"[agent_runner] wall-clock limit of {supervision['timeout_s']:g}s exceeded; "
            "agent process group terminated."
        )
        stderr = f"{stderr}\n{note}" if stderr else note
        print(note, file=sys.stderr)
    elif outcome == OUTCOME_DONE_GRACE:
        note = (
            f"[agent_runner] Issue reached its target status but the agent was still alive "
            f"{supervision['done_grace_s']:g}s later; process group terminated."
        )
        stderr = f"{stderr}\n{note}" if stderr else note
        print(note, file=sys.stderr)
    log_path = _write_transcript(log_dir, args.agent, getattr(args, "issue", None), cmd, stdout, stderr)

    if args.receipt:
        receipt = build_receipt(
            issue=getattr(args, "issue", None),
            agent=args.agent,
            cwd=cwd,
            output=f"{stdout}\n{stderr}",
            log_path=log_path,
            status=TIMEOUT_STATUS if outcome == OUTCOME_TIMEOUT else None,
        )
        if outcome == OUTCOME_TIMEOUT:
            receipt["blockers"] = [
                *receipt["blockers"],
                f"agent exceeded --timeout {supervision['timeout_s']:g}s and was terminated",
            ]
        if outcome != OUTCOME_EXITED:
            receipt["termination"] = outcome
        print(format_receipt(receipt))
    elif capture:
        # Preserve legacy print-mode streaming while still keeping the transcript on disk.
        if stdout:
            sys.stdout.write(stdout)
        if stderr:
            sys.stderr.write(stderr)

    return int(result["returncode"])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RoofSim Multi-Agent Config & Claude Code Launcher")
    p.add_argument(
        "--local-config",
        default=None,
        help=(
            "Path to the private local-override config "
            f"(default: ${LOCAL_CONFIG_ENV} or configs/agents/agents.local.json)"
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    p_show = sub.add_parser("show", help="Display effective merged agent configuration (secrets redacted)")
    p_show.add_argument("--json", action="store_true", help="Emit redacted merged JSON")
    p_show.set_defaults(func=_cmd_show)

    p_doc = sub.add_parser("doctor", help="Verify Claude Code binary, MaaS token resolution, Python, and gitignore safety")
    p_doc.set_defaults(func=_cmd_doctor)

    p_run = sub.add_parser("run", help="Launch Agent B / C / D via local Claude Code with pinned MaaS URL & model")
    p_run.add_argument("agent", choices=["agent_a", "agent_b", "agent_c", "agent_d"])
    p_run.add_argument("--task", default=None, help="Initial task prompt to pass to the agent")
    p_run.add_argument(
        "--issue",
        type=int,
        default=None,
        help="Auto-hydrate the task prompt from GitHub Issue #N (title, body, labels, recent comments)",
    )
    p_run.add_argument(
        "--comment-limit",
        type=int,
        default=5,
        help="Number of most-recent Issue comments to hydrate into the prompt (default: 5)",
    )
    p_run.add_argument(
        "--log-dir",
        default=DEFAULT_LOG_DIR,
        help=f"Directory for full agent transcripts (default: {DEFAULT_LOG_DIR})",
    )
    p_run.add_argument(
        "--receipt",
        action="store_true",
        help="Emit a compact <15-line structured receipt instead of the full transcript",
    )
    p_run.add_argument("--worktree", default=None, help="Isolated git worktree path for execution")
    p_run.add_argument("-p", "--print", dest="print_mode", action="store_true", help="Run Claude Code in non-interactive --print mode")
    p_run.add_argument("--dry-run", action="store_true", help="Preview resolved launch environment without executing")
    p_run.add_argument(
        "--timeout",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "Wall-clock limit for the agent run; on expiry its process group is terminated and the "
            f"receipt says status: timeout (default: runtime.agent_timeout_s, else {DEFAULT_AGENT_TIMEOUT_S:g}; 0 = unlimited)"
        ),
    )
    p_run.add_argument(
        "--done-grace",
        type=float,
        default=None,
        metavar="SECONDS",
        help=(
            "With --issue in -p/--receipt mode: once the Issue reaches the agent's target status, "
            f"terminate the agent if it is still alive after SECONDS (default: runtime.done_grace_s, else {DEFAULT_DONE_GRACE_S:g})"
        ),
    )
    p_run.add_argument(
        "--status-poll",
        type=float,
        default=None,
        metavar="SECONDS",
        help=f"Issue-status poll interval for --done-grace (default: runtime.status_poll_s, else {DEFAULT_STATUS_POLL_S:g})",
    )
    p_run.add_argument("--claude-arg", action="append", default=[], help="Extra flag forwarded to claude CLI (repeatable)")
    p_run.set_defaults(func=_cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
