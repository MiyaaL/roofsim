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
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "agents" / "agents.default.json"
LOCAL_CONFIG_PATH = REPO_ROOT / "configs" / "agents" / "agents.local.json"
SECRET_KEY_HINTS = ("token", "key", "secret", "password", "auth")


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


def load_effective_config(
    default_path: Path = DEFAULT_CONFIG_PATH,
    local_path: Path = LOCAL_CONFIG_PATH,
) -> dict[str, Any]:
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


def _cmd_show(args: argparse.Namespace) -> int:
    cfg = load_effective_config()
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


def _cmd_doctor(_args: argparse.Namespace) -> int:
    cfg = load_effective_config()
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


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = load_effective_config()
    try:
        cmd, env, cwd = build_agent_launch_spec(
            args.agent,
            cfg,
            task=args.task,
            worktree=args.worktree,
            print_mode=args.print_mode,
            extra_claude_args=args.claude_arg,
        )
    except ValueError as exc:
        print(f"[INFO] {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        preview = {
            "agent": args.agent,
            "cwd": cwd,
            "cmd_head": cmd[:5],
            "model": env["ANTHROPIC_MODEL"],
            "anthropic_base_url": env["ANTHROPIC_BASE_URL"],
            "small_fast_model": env["ANTHROPIC_SMALL_FAST_MODEL"],
            "auth_token_present": bool(env.get("ANTHROPIC_AUTH_TOKEN")),
            "github_token_present": bool(env.get("GITHUB_TOKEN")),
            "print_mode": args.print_mode,
        }
        print("[DRY-RUN]", json.dumps(preview, indent=2, ensure_ascii=False))
        return 0

    proc = subprocess.run(cmd, cwd=cwd, env=env, check=False)
    return int(proc.returncode)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RoofSim Multi-Agent Config & Claude Code Launcher")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_show = sub.add_parser("show", help="Display effective merged agent configuration (secrets redacted)")
    p_show.add_argument("--json", action="store_true", help="Emit redacted merged JSON")
    p_show.set_defaults(func=_cmd_show)

    p_doc = sub.add_parser("doctor", help="Verify Claude Code binary, MaaS token resolution, Python, and gitignore safety")
    p_doc.set_defaults(func=_cmd_doctor)

    p_run = sub.add_parser("run", help="Launch Agent B / C / D via local Claude Code with pinned MaaS URL & model")
    p_run.add_argument("agent", choices=["agent_a", "agent_b", "agent_c", "agent_d"])
    p_run.add_argument("--task", default=None, help="Initial task prompt to pass to the agent")
    p_run.add_argument("--worktree", default=None, help="Isolated git worktree path for execution")
    p_run.add_argument("-p", "--print", dest="print_mode", action="store_true", help="Run Claude Code in non-interactive --print mode")
    p_run.add_argument("--dry-run", action="store_true", help="Preview resolved launch environment without executing")
    p_run.add_argument("--claude-arg", action="append", default=[], help="Extra flag forwarded to claude CLI (repeatable)")
    p_run.set_defaults(func=_cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
