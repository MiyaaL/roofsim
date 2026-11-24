"""Unit tests for pinned multi-agent default/local config and Claude Code runner."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import agent_runner  # noqa: E402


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
        r_show = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "agent_runner.py"), "show"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_show.returncode, 0, r_show.stderr)
        self.assertIn("https://maas-api.x2robot.com/", r_show.stdout)

        for aid, expect in [("agent_b", "deepseek"), ("agent_c", "deepseek"), ("agent_d", "kimi")]:
            r = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "agent_runner.py"), "run", aid, "--dry-run", "--task", "test"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("[DRY-RUN]", r.stdout)
            self.assertIn(expect, r.stdout.lower())

        r_a = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "agent_runner.py"), "run", "agent_a", "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r_a.returncode, 2)


if __name__ == "__main__":
    unittest.main()
