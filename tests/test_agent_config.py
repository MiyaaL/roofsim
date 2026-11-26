"""Unit tests for pinned multi-agent default/local config and Claude Code runner."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import agent_runner  # noqa: E402

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import _hermetic  # noqa: E402

RUNNER = str(ROOT / "scripts" / "agent_runner.py")


def setUpModule() -> None:  # noqa: N802 - unittest hook
    _hermetic.start()


def tearDownModule() -> None:  # noqa: N802 - unittest hook
    _hermetic.stop()


def _run_cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, RUNNER, *args],
        capture_output=True,
        text=True,
        check=False,
        env=env if env is not None else _hermetic.hermetic_env(),
    )


class TestAgentConfig(unittest.TestCase):
    def test_default_config_and_schema_integrity(self) -> None:
        schema_path = ROOT / "schemas" / "agents_config.schema.json"
        default_path = ROOT / "configs" / "agents" / "agents.default.json"
        example_path = ROOT / "configs" / "agents" / "agents.local.example.json"

        self.assertTrue(schema_path.exists())
        self.assertTrue(default_path.exists())
        self.assertTrue(example_path.exists())

        json.loads(schema_path.read_text(encoding="utf-8"))
        cfg = json.loads(default_path.read_text(encoding="utf-8"))

        self.assertEqual(cfg["maas_base_url"], "https://maas-api.x2robot.com/")
        self.assertEqual(cfg["agents"]["agent_a"]["backend"], "current_session")
        self.assertEqual(cfg["agents"]["agent_b"]["backend"], "claude_code")
        self.assertEqual(cfg["agents"]["agent_c"]["backend"], "claude_code")
        self.assertEqual(cfg["agents"]["agent_d"]["backend"], "claude_code")
        self.assertIn("deepseek", cfg["agents"]["agent_b"]["model"].lower())
        self.assertIn("deepseek", cfg["agents"]["agent_c"]["model"].lower())
        self.assertIn("kimi", cfg["agents"]["agent_d"]["model"].lower())

        for aid, info in cfg["agents"].items():
            prompt_file = ROOT / info["prompt_file"]
            self.assertTrue(prompt_file.exists(), f"Missing prompt file for {aid}: {prompt_file}")
            self.assertTrue(prompt_file.read_text(encoding="utf-8").strip())

    def test_local_override_merge_and_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_local = Path(tmp) / "agents.local.json"
            fake_local.write_text(
                json.dumps(
                    {
                        "maas_base_url": "https://maas-api.x2robot.com/",
                        "secrets": {
                            "maas_auth_token": "sk-super-secret-value-12345",
                            "github_token": "ghp_super_secret_token_999",
                        },
                        "agent_overrides": {
                            "agent_d": {"model": "kimi-k3.1-pro"},
                        },
                    }
                ),
                encoding="utf-8",
            )
            merged = agent_runner.load_effective_config(
                default_path=agent_runner.DEFAULT_CONFIG_PATH,
                local_path=fake_local,
            )
            self.assertTrue(merged["_meta"]["local_config_loaded"])
            redacted_str = json.dumps(agent_runner.redact_dict(merged))
            self.assertNotIn("sk-super-secret-value-12345", redacted_str)
            self.assertNotIn("ghp_super_secret_token_999", redacted_str)
            self.assertIn("<REDACTED", redacted_str)

            cmd_b, env_b, _ = agent_runner.build_agent_launch_spec("agent_b", merged, task="ping", print_mode=True)
            self.assertEqual(env_b["ANTHROPIC_BASE_URL"], "https://maas-api.x2robot.com")
            self.assertIn("deepseek", env_b["ANTHROPIC_MODEL"].lower())
            self.assertEqual(env_b["ANTHROPIC_AUTH_TOKEN"], "sk-super-secret-value-12345")
            self.assertIn("-p", cmd_b)

            cmd_d, env_d, _ = agent_runner.build_agent_launch_spec("agent_d", merged, task="verify")
            self.assertIn("kimi", env_d["ANTHROPIC_MODEL"].lower())
            self.assertIn("--model", cmd_d)

            with self.assertRaises(ValueError):
                agent_runner.build_agent_launch_spec("agent_a", merged)

    def test_local_private_config_is_gitignored(self) -> None:
        res = subprocess.run(
            ["git", "-C", str(ROOT), "check-ignore", "-q", "configs/agents/agents.local.json"],
            check=False,
        )
        self.assertEqual(res.returncode, 0, "configs/agents/agents.local.json MUST be gitignored!")

    def test_agent_runner_cli_dry_run_and_show(self) -> None:
        """Pinned team defaults only: the local config is redirected to a missing path."""
        missing = _hermetic.missing_local_config_path()
        env = _hermetic.hermetic_env(local_config=missing)

        r_show = _run_cli("show", env=env)
        self.assertEqual(r_show.returncode, 0, r_show.stderr)
        self.assertIn("https://maas-api.x2robot.com/", r_show.stdout)
        self.assertIn("loaded=False", r_show.stdout)
        self.assertNotIn(str(agent_runner.LOCAL_CONFIG_PATH), r_show.stdout)

        defaults = json.loads(agent_runner.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        for aid, expect in [("agent_b", "deepseek"), ("agent_c", "deepseek"), ("agent_d", "kimi")]:
            r = _run_cli("run", aid, "--dry-run", "--task", "test", env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("[DRY-RUN]", r.stdout)
            preview = json.loads(r.stdout.split("[DRY-RUN]", 1)[1])
            self.assertEqual(preview["model"], defaults["agents"][aid]["model"])
            self.assertIn(expect, preview["model"].lower())

        r_a = _run_cli("run", "agent_a", "--dry-run", env=env)
        self.assertEqual(r_a.returncode, 2)

    def test_load_effective_config_ignores_missing_local(self) -> None:
        cfg = agent_runner.load_effective_config(local_path=_hermetic.missing_local_config_path())
        self.assertFalse(cfg["_meta"]["local_config_loaded"])
        defaults = json.loads(agent_runner.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        for aid, info in defaults["agents"].items():
            self.assertEqual(cfg["agents"][aid]["model"], info["model"])

    def _write_override(self, tmp: str, model: str) -> Path:
        path = Path(tmp) / "agents.local.json"
        path.write_text(
            json.dumps({"agent_overrides": {"agent_b": {"model": model}}}),
            encoding="utf-8",
        )
        return path

    def test_cli_local_override_via_env_changes_dry_run_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local = self._write_override(tmp, "override-model-env-xyz")
            env = _hermetic.hermetic_env(local_config=local)
            r_b = _run_cli("run", "agent_b", "--dry-run", "--task", "t", env=env)
            self.assertEqual(r_b.returncode, 0, r_b.stderr)
            self.assertEqual(json.loads(r_b.stdout.split("[DRY-RUN]", 1)[1])["model"], "override-model-env-xyz")

            # Agents without overrides keep the pinned defaults.
            r_c = _run_cli("run", "agent_c", "--dry-run", "--task", "t", env=env)
            self.assertEqual(r_c.returncode, 0, r_c.stderr)
            self.assertIn("deepseek", json.loads(r_c.stdout.split("[DRY-RUN]", 1)[1])["model"].lower())

            r_show = _run_cli("show", env=env)
            self.assertIn("loaded=True", r_show.stdout)
            self.assertIn("override-model-env-xyz", r_show.stdout)

    def test_cli_local_config_flag_takes_precedence_over_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local = self._write_override(tmp, "override-model-flag-abc")
            env = _hermetic.hermetic_env()  # env points at a missing file
            r = _run_cli("--local-config", str(local), "run", "agent_b", "--dry-run", "--task", "t", env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(json.loads(r.stdout.split("[DRY-RUN]", 1)[1])["model"], "override-model-flag-abc")

    def test_resolve_local_config_path_priority(self) -> None:
        self.assertEqual(agent_runner.resolve_local_config_path("/x/explicit.json"), Path("/x/explicit.json"))
        with mock.patch.dict(os.environ, {agent_runner.LOCAL_CONFIG_ENV: "/y/env.json"}):
            self.assertEqual(agent_runner.resolve_local_config_path(), Path("/y/env.json"))
            self.assertEqual(agent_runner.resolve_local_config_path("/x/e.json"), Path("/x/e.json"))
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(agent_runner.resolve_local_config_path(), agent_runner.LOCAL_CONFIG_PATH)

    def test_gh_ops_local_config_respects_env_redirect(self) -> None:
        import gh_ops

        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "agents.local.json"
            local.write_text(
                json.dumps({"github": {"repo": "fake-owner/fake-repo"}, "secrets": {"github_token": "ghp_fake"}}),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {_hermetic.LOCAL_CONFIG_ENV: str(local)}):
                self.assertEqual(gh_ops.detect_repo_slug(), "fake-owner/fake-repo")
                self.assertEqual(gh_ops.GitHubClient(repo="o/r", dry_run=True).token, "ghp_fake")
        # Module-level hermetic env: missing local file, no tokens.
        self.assertEqual(gh_ops._load_local_agent_cfg(), {})
        self.assertEqual(gh_ops.GitHubClient(repo="o/r", dry_run=True).token, "")

if __name__ == "__main__":
    unittest.main()
