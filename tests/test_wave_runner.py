"""Offline unit tests for agent_runner --issue hydration / receipts and wave_runner.

All GitHub and subprocess interactions are mocked: these tests never touch the
network and never launch a real Claude Code process.
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
SRC = ROOT / "src"
for _p in (str(SCRIPTS), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import agent_runner  # noqa: E402
import gh_ops  # noqa: E402
import wave_runner  # noqa: E402

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import _hermetic  # noqa: E402


def setUpModule() -> None:  # noqa: N802 - unittest hook
    # Never depend on the developer's gitignored agents.local.json or live tokens.
    _hermetic.start()


def tearDownModule() -> None:  # noqa: N802 - unittest hook
    _hermetic.stop()


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
def _labels(*names: str) -> list[dict[str, str]]:
    return [{"name": n} for n in names]


class FakeReadClient:
    """Minimal gh_ops.GitHubClient surface used by hydrate_issue_task."""

    def __init__(self, issue: dict, comments: list[dict] | None = None) -> None:
        self.issue = issue
        self.comments = comments or []

    def get_issue(self, issue_num: int) -> dict:
        return copy.deepcopy(self.issue)

    def list_issue_comments(self, issue_num: int, limit: int = 10) -> list[dict]:
        return copy.deepcopy(self.comments[-limit:]) if limit else []


class FakeGitHub:
    """Mutable in-memory GitHub state for the wave state machine."""

    def __init__(
        self,
        issue: dict,
        pr: dict | None = None,
        pr_files: list[str] | None = None,
        *,
        ci_state: str = gh_ops.CI_SUCCESS,
        ci_reason: str = "1 run(s) completed/success",
        head_sha: str = "a" * 40,
    ) -> None:
        self.issue = copy.deepcopy(issue)
        self.pr = pr
        self.pr_files = pr_files or []
        self.added_labels: list[tuple[int, str]] = []
        # Issue #70: wave_runner re-checks CI before reporting ``verified``.
        self.ci_state = ci_state
        self.ci_reason = ci_reason
        self.head_sha = head_sha
        self.ci_calls: list[dict] = []

    # -- reads --------------------------------------------------------------- #
    def get_issue(self, issue_num: int) -> dict:
        return copy.deepcopy(self.issue)

    def list_issue_comments(self, issue_num: int, limit: int = 10) -> list[dict]:
        return []

    def find_pr_for_branch(self, head_branch: str) -> dict | None:
        return dict(self.pr) if self.pr else None

    def list_pr_files(self, pr_num: int) -> list[str]:
        return list(self.pr_files)

    def list_issues(self, label: str | None = None, state: str = "open") -> list[dict]:
        return [copy.deepcopy(self.issue)]

    def get_branch_sha(self, branch: str) -> str:
        return self.head_sha

    def ci_status(self, head_sha: str, **kwargs) -> dict:
        self.ci_calls.append({"head_sha": head_sha, **kwargs})
        return {"state": self.ci_state, "reason": self.ci_reason, "runs": []}

    # -- writes -------------------------------------------------------------- #
    def add_label(self, issue_num: int, label: str) -> None:
        self.added_labels.append((issue_num, label))
        self.issue["labels"].append({"name": label})

    def set_status(self, status: str) -> None:
        self.issue["labels"] = [
            lb for lb in self.issue["labels"] if not lb["name"].startswith("status:")
        ]
        self.issue["labels"].append({"name": status})


def _fake_completed(stdout: str = "", stderr: str = "", returncode: int = 0):
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr=stderr)


# --------------------------------------------------------------------------- #
# 1. --issue hydration
# --------------------------------------------------------------------------- #
class TestIssueHydration(unittest.TestCase):
    def _client(self) -> FakeReadClient:
        return FakeReadClient(
            issue={
                "number": 8,
                "title": "Add wave runner",
                "body": "Implement deterministic orchestration.",
                "labels": _labels("type:feature", "area:qa", "status:ready-for-dev"),
            },
            comments=[
                {"author": "agent-d", "body": f"Review note {i}"} for i in range(1, 7)
            ],
        )

    def test_dev_prompt_contains_issue_and_handoff(self) -> None:
        prompt = agent_runner.hydrate_issue_task(8, "agent_c", comment_limit=3, client=self._client())
        self.assertIn("GitHub Issue #8", prompt)
        self.assertIn("Add wave runner", prompt)
        self.assertIn("Implement deterministic orchestration.", prompt)
        self.assertIn("type:feature", prompt)
        self.assertIn("mark-review", prompt)
        self.assertIn("Do NOT open the final PR", prompt)
        # Only the last 3 comments are hydrated.
        self.assertIn("Review note 4", prompt)
        self.assertIn("Review note 6", prompt)
        self.assertNotIn("Review note 3", prompt)

    def test_verifier_prompt_is_independent_and_opens_closing_pr(self) -> None:
        prompt = agent_runner.hydrate_issue_task(8, "agent_d", comment_limit=2, client=self._client())
        self.assertIn("INDEPENDENT VERIFIER", prompt)
        self.assertIn("Closes #8", prompt)
        self.assertIn("open-pr", prompt)
        self.assertIn("request-changes", prompt)
        self.assertNotIn("mark-review", prompt)
        self.assertNotIn("Review note 4", prompt)  # limit=2 keeps 5,6

    def test_agent_b_is_treated_as_dev_role(self) -> None:
        prompt = agent_runner.hydrate_issue_task(8, "agent_b", client=self._client())
        self.assertIn("DEV/FIX agent", prompt)
        self.assertNotIn("INDEPENDENT VERIFIER", prompt)

    def test_dev_and_verifier_prompts_enforce_ruff_lint_gate(self) -> None:
        dev = agent_runner.hydrate_issue_task(
            8, "agent_c", client=self._client(), python_bin="/opt/env/bin/python3"
        )
        self.assertIn("ruff", dev)
        self.assertIn("check src tests scripts", dev)
        verifier = agent_runner.hydrate_issue_task(
            8, "agent_d", client=self._client(), python_bin="/opt/env/bin/python3"
        )
        self.assertIn("check src tests scripts", verifier)

    def test_resolve_ruff_command_prefers_sibling_of_python_bin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            py = Path(tmp) / "python3"
            ruff = Path(tmp) / "ruff"
            py.write_text("", encoding="utf-8")
            ruff.write_text("", encoding="utf-8")
            self.assertEqual(agent_runner.resolve_ruff_command(str(py)), str(ruff))
        # Unknown path with no sibling executable falls back to PATH lookup.
        with mock.patch.object(agent_runner.sys, "executable", "/no/such/python3"):
            self.assertEqual(agent_runner.resolve_ruff_command("/no/such/env/bin/python3"), "ruff")


# --------------------------------------------------------------------------- #
# 2. -p mode uses DEVNULL stdin + --task/--issue combine
# --------------------------------------------------------------------------- #
class TestRunCommandWiring(unittest.TestCase):
    def test_print_mode_stdin_is_devnull(self) -> None:
        observed: dict = {}

        def fake_supervise(cmd, **kwargs):
            observed.update(kwargs)
            observed["cmd"] = cmd
            return {"returncode": 0, "stdout": "", "stderr": "", "outcome": "exited", "elapsed_s": 0.0}

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(agent_runner, "hydrate_issue_task", return_value="HYDRATED"), \
                 mock.patch.object(agent_runner, "supervise_agent", side_effect=fake_supervise):
                rc = agent_runner.main(
                    ["run", "agent_c", "--issue", "8", "--task", "EXTRA TASK", "-p", "--log-dir", tmp]
                )
        self.assertEqual(rc, 0)
        self.assertIs(observed["stdin"], subprocess.DEVNULL)
        self.assertTrue(observed["capture"])
        # --task and hydrated issue context are combined into the prompt.
        prompt = observed["cmd"][-1]
        self.assertIn("EXTRA TASK", prompt)
        self.assertIn("HYDRATED", prompt)

    def test_interactive_mode_does_not_force_devnull(self) -> None:
        observed: dict = {}

        def fake_supervise(cmd, **kwargs):
            observed.update(kwargs)
            return {"returncode": 0, "stdout": "", "stderr": "", "outcome": "exited", "elapsed_s": 0.0}

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(agent_runner, "supervise_agent", side_effect=fake_supervise):
                rc = agent_runner.main(["run", "agent_c", "--task", "x", "--log-dir", tmp])
        self.assertEqual(rc, 0)
        self.assertIsNone(observed["stdin"])


# --------------------------------------------------------------------------- #
# 3. Compact receipt formatting + redaction + transcript logging
# --------------------------------------------------------------------------- #
class TestReceiptAndLogging(unittest.TestCase):
    def test_receipt_is_compact_and_redacts_secrets(self) -> None:
        secret = "ghp_abcdefghijklmnop1234567890"
        output = f"https://github.com/o/r/pull/12\n{secret}\nRan 42 tests in 1.0s\nOK\n"
        receipt = agent_runner.build_receipt(
            issue=8,
            agent="agent_c",
            cwd=str(ROOT),
            output=output,
            log_path="/tmp/roofsim-agent-logs/x.log",
            branch="feat/issue-8-wave",
            commit_sha="deadbeef",
            files_changed=["scripts/wave_runner.py"],
            blockers=[f"token leaked: {secret}"],
        )
        text = agent_runner.format_receipt(receipt)
        lines = text.splitlines()
        self.assertLess(len(lines), 15, f"Receipt must be < 15 lines, got {len(lines)}")
        self.assertNotIn(secret, text)
        self.assertIn("<REDACTED>", text)
        self.assertEqual(receipt["tests_passed"], "42 passed")
        self.assertTrue(receipt["pr_url"].endswith("/pull/12"))

        parsed = json.loads(text)
        for key in agent_runner.RECEIPT_FIELDS:
            self.assertIn(key, parsed)
        self.assertEqual(parsed["issue"], 8)

    def test_cli_receipt_writes_full_transcript_to_log_dir(self) -> None:
        transcript = "https://github.com/o/r/pull/7\nghp_abcdefghijklmnop1234567890\nRan 3 tests\nOK\n"

        def fake_supervise(cmd, **kwargs):
            return {
                "returncode": 0,
                "stdout": transcript,
                "stderr": "",
                "outcome": "exited",
                "elapsed_s": 0.0,
            }

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(agent_runner, "hydrate_issue_task", return_value="HYDRATED"), \
                 mock.patch.object(agent_runner, "supervise_agent", side_effect=fake_supervise), \
                 contextlib.redirect_stdout(buf):
                rc = agent_runner.main(
                    ["run", "agent_c", "--issue", "8", "-p", "--receipt", "--log-dir", tmp]
                )
            logs = list(Path(tmp).glob("*.log"))
            self.assertEqual(len(logs), 1)
            log_text = logs[0].read_text(encoding="utf-8")
        self.assertEqual(rc, 0)
        stdout_text = buf.getvalue().strip()
        self.assertLess(len(stdout_text.splitlines()), 15)
        self.assertNotIn("ghp_abcdefghijklmnop1234567890", stdout_text)
        self.assertIn("STDOUT", log_text)
        self.assertNotIn("ghp_abcdefghijklmnop1234567890", log_text)


# --------------------------------------------------------------------------- #
# 4. gh_ops transient retry
# --------------------------------------------------------------------------- #
class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *exc) -> bool:
        return False


class TestGitHubRetries(unittest.TestCase):
    def _client(self) -> gh_ops.GitHubClient:
        return gh_ops.GitHubClient(
            repo="o/r", retries=3, timeout=1, backoff=0.0, sleep_func=lambda _s: None
        )

    def test_retries_on_timeout_then_succeeds(self) -> None:
        side_effect = [TimeoutError("slow"), TimeoutError("slow"), _FakeResponse({"number": 1})]
        with mock.patch.object(gh_ops.urllib.request, "urlopen", side_effect=side_effect) as m:
            result = self._client()._rest("GET", "/issues/1")
        self.assertEqual(result, {"number": 1})
        self.assertEqual(m.call_count, 3)

    def test_retries_on_url_error(self) -> None:
        side_effect = [urllib.error.URLError("dns"), _FakeResponse({"ok": True})]
        with mock.patch.object(gh_ops.urllib.request, "urlopen", side_effect=side_effect) as m:
            result = self._client()._rest("GET", "/x")
        self.assertEqual(result, {"ok": True})
        self.assertEqual(m.call_count, 2)

    def test_retries_on_5xx_http_error(self) -> None:
        err = urllib.error.HTTPError("http://x", 502, "Bad Gateway", {}, io.BytesIO(b"oops"))
        with mock.patch.object(
            gh_ops.urllib.request, "urlopen", side_effect=[err, _FakeResponse({"ok": 2})]
        ) as m:
            result = self._client()._rest("GET", "/y")
        self.assertEqual(result, {"ok": 2})
        self.assertEqual(m.call_count, 2)

    def test_4xx_is_not_retried(self) -> None:
        err = urllib.error.HTTPError("http://x", 404, "Not Found", {}, io.BytesIO(b"nope"))
        with mock.patch.object(gh_ops.urllib.request, "urlopen", side_effect=err) as m:
            with self.assertRaises(RuntimeError):
                self._client()._rest("GET", "/z")
        self.assertEqual(m.call_count, 1)

    def test_exhausted_retries_raise(self) -> None:
        with mock.patch.object(
            gh_ops.urllib.request, "urlopen", side_effect=TimeoutError("always")
        ) as m:
            with self.assertRaises(RuntimeError):
                self._client()._rest("GET", "/w")
        self.assertEqual(m.call_count, 3)


# --------------------------------------------------------------------------- #
# 5. wave_runner helpers + state machine
# --------------------------------------------------------------------------- #
def _issue(title: str = "Add wave runner", labels: list[dict] | None = None) -> dict:
    return {
        "number": 8,
        "title": title,
        "body": "body",
        "labels": labels if labels is not None else _labels("status:ready-for-dev", "role:dev"),
    }


class TestWaveHelpers(unittest.TestCase):
    def test_pick_dev_agent(self) -> None:
        self.assertEqual(wave_runner.pick_dev_agent(_labels("type:test-gap", "area:qa")), "agent_b")
        self.assertEqual(wave_runner.pick_dev_agent(_labels("area:qa", "role:qa")), "agent_b")
        self.assertEqual(
            wave_runner.pick_dev_agent(_labels("area:qa", "role:manager", "type:feature")),
            "agent_c",
        )
        self.assertEqual(wave_runner.pick_dev_agent(_labels("area:ir", "type:feature")), "agent_c")

    def test_branch_naming(self) -> None:
        self.assertTrue(
            wave_runner.branch_for_issue(8, "wave", _labels("type:test-gap")).startswith("test/issue-8")
        )
        self.assertTrue(
            wave_runner.branch_for_issue(8, "wave", _labels("type:bug")).startswith("fix/issue-8")
        )
        self.assertEqual(
            wave_runner.branch_for_issue(8, "wave-runner", _labels("type:feature")),
            "feat/issue-8-wave-runner",
        )

    def test_high_risk_detection(self) -> None:
        self.assertTrue(wave_runner.is_high_risk(["schemas/simgraph.schema.json"]))
        self.assertTrue(wave_runner.is_high_risk(["docs/ARCHITECTURE.md"]))
        self.assertTrue(
            wave_runner.is_high_risk(["scripts/wave_runner.py", "docs/ARCHITECTURE.md"])
        )
        self.assertFalse(wave_runner.is_high_risk(["src/roofsim/ir/simgraph.py", "tests/t.py"]))
        self.assertFalse(wave_runner.is_high_risk([]))
        self.assertFalse(wave_runner.is_high_risk(None))


class TestWaveStateMachine(unittest.TestCase):
    def test_happy_path_dev_ready_then_verifier_opens_pr(self) -> None:
        gh = FakeGitHub(
            _issue(),
            pr={"number": 12, "url": "https://github.com/o/r/pull/12"},
            pr_files=["scripts/wave_runner.py"],
        )
        calls: list[str] = []

        def runner(agent_id, issue_num, **kwargs):
            calls.append(agent_id)
            gh.set_status("status:ready-for-review" if agent_id == "agent_c" else "status:verified")
            return {"returncode": 0, "log_path": f"/tmp/{agent_id}.log"}

        orch = wave_runner.WaveOrchestrator(
            [8], github=gh, runner=runner, prepare_worktrees=False, parallel=1
        )
        recs = orch.run()
        self.assertEqual(len(recs), 1)
        rec = recs[0]
        self.assertEqual(calls, ["agent_c", "agent_d"])
        self.assertEqual(rec["status"], "verified")
        self.assertEqual(rec["bounces"], 0)
        self.assertEqual(rec["agent"], "agent_c")
        self.assertTrue(rec["branch"].startswith("feat/issue-8-"))
        self.assertEqual(rec["pr_url"], "https://github.com/o/r/pull/12")
        self.assertFalse(rec["high_risk"])

    def test_one_bounce_then_fix_succeeds(self) -> None:
        gh = FakeGitHub(
            _issue(), pr={"number": 3, "url": "https://github.com/o/r/pull/3"}, pr_files=["x.py"]
        )
        calls: list[str] = []
        verifier_rounds = 0

        def runner(agent_id, issue_num, **kwargs):
            nonlocal verifier_rounds
            calls.append(agent_id)
            if agent_id == "agent_c":
                gh.set_status("status:ready-for-review")
            else:
                verifier_rounds += 1
                gh.set_status(
                    "status:changes-requested" if verifier_rounds == 1 else "status:verified"
                )
            return {"returncode": 0}

        rec = wave_runner.WaveOrchestrator(
            [8], github=gh, runner=runner, prepare_worktrees=False, parallel=1
        ).run()[0]
        self.assertEqual(calls, ["agent_c", "agent_d", "agent_c", "agent_d"])
        self.assertEqual(rec["bounces"], 1)
        self.assertEqual(rec["status"], "verified")
        self.assertEqual(gh.added_labels, [])

    def test_max_two_bounces_escalates(self) -> None:
        gh = FakeGitHub(_issue())
        calls: list[str] = []

        def runner(agent_id, issue_num, **kwargs):
            calls.append(agent_id)
            gh.set_status("status:ready-for-review" if agent_id == "agent_c" else "status:changes-requested")
            return {"returncode": 0}

        rec = wave_runner.WaveOrchestrator(
            [8], github=gh, runner=runner, prepare_worktrees=False, max_bounces=2, parallel=1
        ).run()[0]
        self.assertEqual(rec["status"], "escalated")
        self.assertEqual(rec["bounces"], 2)
        self.assertEqual(calls, ["agent_c", "agent_d", "agent_c", "agent_d"])
        self.assertIn((8, "needs:manager-arbitration"), gh.added_labels)
        self.assertTrue(rec["blockers"])

    def test_dev_failure_escalates(self) -> None:
        gh = FakeGitHub(_issue())

        def runner(agent_id, issue_num, **kwargs):
            # Dev never transitions the issue.
            return {"returncode": 1}

        rec = wave_runner.WaveOrchestrator(
            [8], github=gh, runner=runner, prepare_worktrees=False, parallel=1
        ).run()[0]
        self.assertEqual(rec["status"], "escalated")
        self.assertIn((8, "needs:manager-arbitration"), gh.added_labels)

    def test_high_risk_schema_pr_is_flagged_but_not_merged(self) -> None:
        gh = FakeGitHub(
            _issue(),
            pr={"number": 9, "url": "https://github.com/o/r/pull/9"},
            pr_files=["schemas/simgraph.schema.json", "scripts/wave_runner.py"],
        )

        def runner(agent_id, issue_num, **kwargs):
            gh.set_status("status:ready-for-review" if agent_id == "agent_c" else "status:verified")
            return {"returncode": 0}

        rec = wave_runner.WaveOrchestrator(
            [8], github=gh, runner=runner, prepare_worktrees=False, parallel=1
        ).run()[0]
        self.assertTrue(rec["high_risk"])
        # Auto-merge is out of scope: no merge action exists / is called.
        self.assertFalse(hasattr(wave_runner.WaveOrchestrator, "merge_pr"))
        self.assertEqual(rec["status"], "verified")

    def test_summary_table_lists_all_columns(self) -> None:
        records = [
            {
                "issue": 8,
                "agent": "agent_c",
                "branch": "feat/issue-8-wave",
                "bounces": 0,
                "status": "verified",
                "high_risk": True,
                "pr_url": "https://github.com/o/r/pull/9",
                "log_path": "/tmp/x.log",
            }
        ]
        table = wave_runner.format_summary(records)
        for header in ("issue", "agent", "branch", "bounces", "status", "high_risk", "pr_url", "log_path"):
            self.assertIn(header, table)
        self.assertIn("#8", table)
        self.assertIn("YES", table)


# --------------------------------------------------------------------------- #
# 6. Real-git regression: bounce retries must preserve Agent C's commits
# --------------------------------------------------------------------------- #
class TestWaveWorktreeBouncePreservesCommits(unittest.TestCase):
    """End-to-end check against a throwaway git repo.

    Reproduces the Issue #8 defect: round 1 commits/pushes a fix, Agent D asks
    for changes, and the retry must NOT reset the dev worktree to ``origin/main``.
    """

    @staticmethod
    def _git(args: list[str], cwd: Path, *, check: bool = True) -> subprocess.CompletedProcess:
        res = subprocess.run(
            ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False
        )
        if check and res.returncode != 0:
            raise AssertionError(f"git {' '.join(args)} failed:\n{res.stdout}\n{res.stderr}")
        return res

    def _seed_repo(self, root: Path) -> tuple[Path, Path]:
        origin = root / "origin.git"
        seed = root / "seed"
        subprocess.run(
            ["git", "init", "--bare", "-b", "main", str(origin)],
            capture_output=True,
            text=True,
            check=True,
        )
        subprocess.run(
            ["git", "init", "-b", "main", str(seed)], capture_output=True, text=True, check=True
        )
        self._git(["config", "user.email", "test@example.com"], seed)
        self._git(["config", "user.name", "Test Agent"], seed)
        (seed / "README.md").write_text("seed\n", encoding="utf-8")
        self._git(["add", "README.md"], seed)
        self._git(["commit", "-m", "seed"], seed)
        self._git(["remote", "add", "origin", str(origin)], seed)
        self._git(["push", "-u", "origin", "main"], seed)
        return origin, seed

    def test_changes_requested_retry_preserves_round_one_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _origin, seed = self._seed_repo(root)
            worktree_base = root / "wts"
            branch = "feat/issue-8-wave-runner"

            gh = FakeGitHub(
                _issue(title="Wave runner"),
                pr={"number": 5, "url": "https://github.com/o/r/pull/5"},
            )
            dev_rounds = 0
            observed: dict[str, object] = {}

            def runner(agent_id, issue_num, **kwargs):
                nonlocal dev_rounds
                wt = Path(kwargs["worktree"])
                self.assertEqual(kwargs["branch"], branch)
                if agent_id == "agent_c":
                    dev_rounds += 1
                    if dev_rounds == 1:
                        (wt / "fix.txt").write_text("agent-c-round-1\n", encoding="utf-8")
                        self._git(["add", "fix.txt"], wt)
                        self._git(["commit", "-m", "fix: round1"], wt)
                        self._git(["push", "origin", f"HEAD:{branch}"], wt)
                        observed["round1_sha"] = self._git(
                            ["rev-parse", "HEAD"], wt
                        ).stdout.strip()
                    else:
                        # The prior fix MUST still exist in the resumed worktree.
                        observed["fix_file_survives"] = (wt / "fix.txt").exists()
                        observed["head_has_round1"] = self._git(
                            ["log", "--format=%s"], wt
                        ).stdout.find("fix: round1") >= 0
                    gh.set_status("status:ready-for-review")
                elif dev_rounds == 1:
                    gh.set_status("status:changes-requested")
                else:
                    gh.set_status("status:verified")
                return {"returncode": 0}

            with mock.patch.object(wave_runner, "REPO_ROOT", seed):
                rec = wave_runner.WaveOrchestrator(
                    [8],
                    github=gh,
                    runner=runner,
                    worktree_base=worktree_base,
                    prepare_worktrees=True,
                    parallel=1,
                    max_bounces=2,
                ).run()[0]

            self.assertEqual(rec["status"], "verified")
            self.assertEqual(rec["bounces"], 1)
            self.assertTrue(observed["fix_file_survives"])
            self.assertTrue(observed["head_has_round1"])

            dev_wt = worktree_base / "wt-issue-8"
            # Local dev branch still carries the round-1 commit (not reset to main).
            ahead = self._git(["rev-list", "--count", "origin/main..HEAD"], dev_wt)
            self.assertGreater(int(ahead.stdout.strip()), 0)
            ancestor = self._git(
                ["merge-base", "--is-ancestor", str(observed["round1_sha"]), "HEAD"],
                dev_wt,
                check=False,
            )
            self.assertEqual(ancestor.returncode, 0)

            # The pushed remote branch was not reverted either.
            remote_log = self._git(["log", "--format=%s", f"origin/{branch}"], dev_wt)
            self.assertIn("fix: round1", remote_log.stdout)

            # Verification worktree stays clean + detached on origin/<branch>.
            verify_wt = worktree_base / "verify-issue-8"
            self.assertNotEqual(
                self._git(["rev-parse", "--abbrev-ref", "HEAD"], verify_wt).stdout.strip(),
                branch,
            )


# --------------------------------------------------------------------------- #
# 7. CLI --dry-run wave execution
# --------------------------------------------------------------------------- #
class TestWaveCliDryRun(unittest.TestCase):
    def test_dry_run_lists_issues_without_executing_agents(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "wave.json"
            res = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS / "wave_runner.py"),
                    "--issues",
                    "3,4",
                    "--dry-run",
                    "--summary-json",
                    str(summary),
                ],
                capture_output=True,
                text=True,
                check=False,
                cwd=str(ROOT),
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("Wave Summary", res.stdout)
            self.assertIn("#3", res.stdout)
            self.assertIn("#4", res.stdout)
            self.assertIn("dry-run", res.stdout)
            payload = json.loads(summary.read_text(encoding="utf-8"))
        self.assertEqual([r["issue"] for r in payload], [3, 4])

    def test_requires_issues_or_label(self) -> None:
        res = subprocess.run(
            [sys.executable, str(SCRIPTS / "wave_runner.py"), "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
            cwd=str(ROOT),
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("--issues", res.stderr)


if __name__ == "__main__":
    unittest.main()
