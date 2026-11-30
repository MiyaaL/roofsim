"""Offline tests for Issue #70 agent-workflow reliability.

Covers the three defects from the Issue:

1. ``status:verified`` is only set when every workflow run for the head SHA is
   ``completed/success`` (``gh_ops.py`` CI gate + ``open-pr`` / ``mark-verified``
   / ``main-ci``);
2. ``agent_runner.py run`` enforces a wall-clock limit and a "work done but
   process still alive" grace period at the process-group level;
3. ``wave_runner.py`` re-checks the same CI before reporting ``verified`` and
   escalates a timed-out agent.

Everything here is offline: GitHub is a fake, and agent processes are fake
``Popen`` objects driven by an injected clock.
"""

from __future__ import annotations

import contextlib
import io
import json
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
TESTS_DIR = Path(__file__).resolve().parent
for _p in (str(SCRIPTS), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _hermetic  # noqa: E402
import agent_runner  # noqa: E402
import gh_ops  # noqa: E402
import wave_runner  # noqa: E402


def setUpModule() -> None:  # noqa: N802 - unittest hook
    _hermetic.start()


def tearDownModule() -> None:  # noqa: N802 - unittest hook
    _hermetic.stop()


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
def _labels(*names: str) -> list[dict[str, str]]:
    return [{"name": n} for n in names]


def _issue() -> dict:
    return {
        "number": 70,
        "title": "Agent workflow reliability",
        "body": "body",
        "labels": _labels("status:ready-for-dev", "role:dev"),
    }


def _run(
    *,
    run_id: int = 1,
    workflow_id: int = 100,
    name: str = "RoofSim CI",
    status: str = "completed",
    conclusion: str | None = "success",
    event: str = "push",
) -> dict:
    return {
        "id": run_id,
        "workflow_id": workflow_id,
        "name": name,
        "status": status,
        "conclusion": conclusion,
        "event": event,
        "html_url": f"https://example.test/runs/{run_id}",
        "created_at": f"2026-01-01T00:00:{run_id:02d}Z",
    }


class FakeGitHub:
    """In-memory GitHub surface used by ``wave_runner`` (CI gate included)."""

    def __init__(
        self,
        issue: dict,
        pr: dict | None = None,
        pr_files: list[str] | None = None,
        *,
        ci_state: str = gh_ops.CI_SUCCESS,
        ci_reason: str = "1 run(s) completed/success",
    ) -> None:
        self.issue = issue
        self.pr = pr
        self.pr_files = pr_files or []
        self.ci_state = ci_state
        self.ci_reason = ci_reason
        self.added_labels: list[tuple[int, str]] = []
        self.ci_calls: list[dict] = []
        self.mark_verified_calls: list[dict] = []

    def get_issue(self, issue_num: int) -> dict:
        return json.loads(json.dumps(self.issue))

    def list_issue_comments(self, issue_num: int, limit: int = 10) -> list[dict]:
        return []

    def find_pr_for_branch(self, head_branch: str) -> dict | None:
        return dict(self.pr) if self.pr else None

    def list_pr_files(self, pr_num: int) -> list[str]:
        return list(self.pr_files)

    def get_branch_sha(self, branch: str) -> str:
        return "a" * 40

    def ci_status(self, head_sha: str, **kwargs) -> dict:
        self.ci_calls.append({"head_sha": head_sha, **kwargs})
        return {"state": self.ci_state, "reason": self.ci_reason, "runs": []}

    def mark_verified(self, issue_num: int, head: str, **kwargs) -> dict:
        self.mark_verified_calls.append({"issue": issue_num, "head": head, **kwargs})
        ci = {"state": self.ci_state, "reason": self.ci_reason, "runs": []}
        if self.ci_state != gh_ops.CI_SUCCESS:
            return {"verified": False, "ci": ci}
        self.set_status("status:verified")
        return {"verified": True, "ci": ci}

    def add_label(self, issue_num: int, label: str) -> None:
        self.added_labels.append((issue_num, label))
        self.issue["labels"].append({"name": label})

    def set_status(self, status: str) -> None:
        self.issue["labels"] = [
            lb for lb in self.issue["labels"] if not lb["name"].startswith("status:")
        ]
        self.issue["labels"].append({"name": status})


class _StatusClient:
    """Minimal ``get_issue`` fake for the Issue-status done watcher."""

    def __init__(self, status: str) -> None:
        self.status = status

    def get_issue(self, issue_num: int) -> dict:
        return {"labels": [{"name": self.status}]}


class _FakeProc:
    """Fake Popen whose liveness is driven by the injected fake clock."""

    def __init__(
        self,
        now: list[float],
        *,
        exit_at: float | None = None,
        returncode: int = 0,
        stdout: str = "",
        stderr: str = "",
    ) -> None:
        self._now = now
        self._exit_at = exit_at
        self._returncode = returncode
        self.stdout = io.StringIO(stdout)
        self.stderr = io.StringIO(stderr)
        self.pid = 424242
        self._alive = True

    def poll(self) -> int | None:
        if self._exit_at is not None and self._now[0] >= self._exit_at:
            return self._returncode
        if not self._alive:
            return -signal.SIGTERM
        return None

    def wait(self, timeout: float | None = None) -> int:
        self._alive = False
        return -signal.SIGTERM


class _Clock:
    def __init__(self) -> None:
        self.now = [0.0]

    def __call__(self) -> float:
        return self.now[0]

    def sleep(self, seconds: float) -> None:
        self.now[0] += seconds


def _popen(proc: _FakeProc, recorded: list[tuple[list[str], dict]]):
    def popen(cmd, **kwargs):
        recorded.append((cmd, kwargs))
        return proc

    return popen


# --------------------------------------------------------------------------- #
# 1. gh_ops CI summary / waiting
# --------------------------------------------------------------------------- #
class TestCiSummary(unittest.TestCase):
    def test_no_runs_is_pending(self) -> None:
        result = gh_ops.summarize_ci([])
        self.assertEqual(result["state"], gh_ops.CI_PENDING)
        self.assertIn("no workflow runs", result["reason"])

    def test_all_completed_success(self) -> None:
        runs = [_run(run_id=1), _run(run_id=2, workflow_id=200, event="pull_request")]
        self.assertEqual(gh_ops.summarize_ci(runs)["state"], gh_ops.CI_SUCCESS)

    def test_in_progress_run_is_pending(self) -> None:
        runs = [_run(run_id=1, status="in_progress", conclusion=None)]
        result = gh_ops.summarize_ci(runs)
        self.assertEqual(result["state"], gh_ops.CI_PENDING)
        self.assertIn("still in progress", result["reason"])

    def test_failed_run_is_failure(self) -> None:
        runs = [_run(run_id=1, conclusion="failure")]
        result = gh_ops.summarize_ci(runs)
        self.assertEqual(result["state"], gh_ops.CI_FAILURE)
        self.assertIn("failed run", result["reason"])

    def test_cancelled_run_superseded_by_newer_run_is_ignored(self) -> None:
        # ci.yml's per-SHA concurrency cancels the push run when the PR run starts.
        runs = [
            _run(run_id=1, conclusion="cancelled", event="push"),
            _run(run_id=2, conclusion="success", event="pull_request"),
        ]
        self.assertEqual(gh_ops.summarize_ci(runs)["state"], gh_ops.CI_SUCCESS)

    def test_cancelled_latest_run_is_failure(self) -> None:
        runs = [
            _run(run_id=2, conclusion="success", event="push"),
            _run(run_id=3, conclusion="cancelled", event="pull_request"),
        ]
        self.assertEqual(gh_ops.summarize_ci(runs)["state"], gh_ops.CI_FAILURE)

    def test_required_event_missing_is_pending(self) -> None:
        runs = [_run(run_id=1, conclusion="success", event="push")]
        result = gh_ops.summarize_ci(runs, require_events=(gh_ops.PR_EVENT,))
        self.assertEqual(result["state"], gh_ops.CI_PENDING)
        self.assertIn("pull_request", result["reason"])

    def test_required_event_present_is_success(self) -> None:
        runs = [
            _run(run_id=1, conclusion="success", event="push"),
            _run(run_id=2, conclusion="success", event="pull_request"),
        ]
        result = gh_ops.summarize_ci(runs, require_events=(gh_ops.PR_EVENT,))
        self.assertEqual(result["state"], gh_ops.CI_SUCCESS)

    def test_one_workflow_failure_fails_the_gate(self) -> None:
        runs = [
            _run(run_id=1, workflow_id=100, conclusion="success"),
            _run(run_id=2, workflow_id=200, name="web", conclusion="failure"),
        ]
        self.assertEqual(gh_ops.summarize_ci(runs)["state"], gh_ops.CI_FAILURE)

    def test_format_ci_report_lists_runs(self) -> None:
        report = gh_ops.format_ci_report("a" * 40, gh_ops.summarize_ci([_run()]))
        self.assertIn("success", report)
        self.assertIn("RoofSim CI", report)


class TestWaitForCi(unittest.TestCase):
    def test_returns_immediately_on_success(self) -> None:
        clock = _Clock()
        calls: list[int] = []

        def fetch() -> list[dict]:
            calls.append(1)
            return [_run()]

        result = gh_ops.wait_for_ci(fetch, timeout_s=30, poll_s=5, sleep=clock.sleep, clock=clock)
        self.assertEqual(result["state"], gh_ops.CI_SUCCESS)
        self.assertEqual(len(calls), 1)
        self.assertEqual(clock.now[0], 0.0)

    def test_polls_until_success(self) -> None:
        clock = _Clock()
        responses = iter(
            [
                [_run(status="in_progress", conclusion=None)],
                [_run(status="queued", conclusion=None)],
                [_run()],
            ]
        )
        result = gh_ops.wait_for_ci(
            lambda: next(responses), timeout_s=30, poll_s=5, sleep=clock.sleep, clock=clock
        )
        self.assertEqual(result["state"], gh_ops.CI_SUCCESS)
        self.assertAlmostEqual(clock.now[0], 10.0)

    def test_timeout_keeps_pending(self) -> None:
        clock = _Clock()
        result = gh_ops.wait_for_ci(
            lambda: [_run(status="in_progress", conclusion=None)],
            timeout_s=5,
            poll_s=3,
            sleep=clock.sleep,
            clock=clock,
        )
        self.assertEqual(result["state"], gh_ops.CI_PENDING)
        self.assertGreaterEqual(clock.now[0], 5.0)

    def test_fetch_error_is_never_success(self) -> None:
        def boom() -> list[dict]:
            raise RuntimeError("network down")

        result = gh_ops.wait_for_ci(boom, timeout_s=0)
        self.assertEqual(result["state"], gh_ops.CI_PENDING)
        self.assertIn("network down", result["reason"])


# --------------------------------------------------------------------------- #
# 2. gh_ops verification gate / CLI exit codes
# --------------------------------------------------------------------------- #
class TestMarkVerified(unittest.TestCase):
    def _client(self) -> gh_ops.GitHubClient:
        return gh_ops.GitHubClient(repo="o/r", dry_run=False)

    def test_success_sets_verified_and_requires_pr_run(self) -> None:
        client = self._client()
        ci = {"state": gh_ops.CI_SUCCESS, "reason": "ok", "runs": []}
        with mock.patch.object(client, "ci_status", return_value=ci) as ci_mock, \
             mock.patch.object(client, "transition_issue") as transition:
            out = client.mark_verified(70, "feat/issue-70-x", sha="abc123", pr_url="https://pr/1")
        self.assertTrue(out["verified"])
        ci_mock.assert_called_once()
        self.assertEqual(ci_mock.call_args.kwargs["require_events"], (gh_ops.PR_EVENT,))
        transition.assert_called_once()
        self.assertEqual(transition.call_args.args[:2], (70, "status:verified"))
        self.assertEqual(transition.call_args.kwargs["extra_labels"], ["role:verifier"])

    def test_pending_or_failed_never_sets_verified(self) -> None:
        for state in (gh_ops.CI_PENDING, gh_ops.CI_FAILURE):
            client = self._client()
            ci = {"state": state, "reason": "not green", "runs": []}
            with mock.patch.object(client, "ci_status", return_value=ci), \
                 mock.patch.object(client, "transition_issue") as transition:
                out = client.mark_verified(70, "feat/x", sha="abc", pr_url="https://pr/1")
            self.assertFalse(out["verified"], state)
            transition.assert_not_called()

    def test_no_pr_uses_branch_tip_and_does_not_require_pr_run(self) -> None:
        client = self._client()
        ci = {"state": gh_ops.CI_SUCCESS, "reason": "ok", "runs": []}
        with mock.patch.object(client, "find_pr_for_branch", return_value=None), \
             mock.patch.object(client, "get_branch_sha", return_value="deadbeef"), \
             mock.patch.object(client, "ci_status", return_value=ci) as ci_mock, \
             mock.patch.object(client, "transition_issue"):
            out = client.mark_verified(70, "feat/x")
        self.assertTrue(out["verified"])
        self.assertEqual(ci_mock.call_args.args[0], "deadbeef")
        self.assertEqual(ci_mock.call_args.kwargs["require_events"], ())


class TestOpenPrGate(unittest.TestCase):
    def _client(self) -> gh_ops.GitHubClient:
        return gh_ops.GitHubClient(repo="o/r", dry_run=False)

    def test_open_pr_delegates_to_ci_gated_mark_verified(self) -> None:
        client = self._client()
        pr_payload = {"html_url": "https://pr/3", "number": 3, "head": {"sha": "abc"}}
        gate = {"verified": True, "ci": {"state": gh_ops.CI_SUCCESS}}
        with mock.patch.object(client, "_ensure_live_auth", return_value="rest"), \
             mock.patch.object(client, "find_open_pr", return_value=None), \
             mock.patch.object(client, "_rest", return_value=pr_payload) as rest, \
             mock.patch.object(client, "mark_verified", return_value=gate) as gate_mock:
            out = client.open_pr(70, "feat/x", "main", "title", "body", wait_ci=1800)
        self.assertTrue(out["verified"])
        self.assertIn("Closes #70", rest.call_args.args[2]["body"])
        self.assertEqual(gate_mock.call_args.args[:2], (70, "feat/x"))
        self.assertEqual(gate_mock.call_args.kwargs["sha"], "abc")
        self.assertEqual(gate_mock.call_args.kwargs["pr_url"], "https://pr/3")
        self.assertEqual(gate_mock.call_args.kwargs["wait_ci"], 1800)

    def test_open_pr_reports_unverified_when_gate_is_pending(self) -> None:
        client = self._client()
        with mock.patch.object(client, "_ensure_live_auth", return_value="rest"), \
             mock.patch.object(client, "find_open_pr", return_value=None), \
             mock.patch.object(client, "_rest", return_value={"html_url": "u", "number": 1}), \
             mock.patch.object(
                 client, "mark_verified", return_value={"verified": False, "ci": {"state": gh_ops.CI_PENDING}}
             ):
            out = client.open_pr(70, "feat/x", "main", "t", "b")
        self.assertFalse(out["verified"])


class TestCiCliExitCodes(unittest.TestCase):
    def test_open_pr_pending_returns_3_and_failure_returns_1(self) -> None:
        for state, expected in ((gh_ops.CI_PENDING, 3), (gh_ops.CI_FAILURE, 1)):
            with mock.patch.object(
                gh_ops.GitHubClient,
                "open_pr",
                return_value={"verified": False, "ci": {"state": state}},
            ):
                rc = gh_ops.main(
                    ["open-pr", "--issue", "70", "--head", "feat/x", "--title", "t"]
                )
            self.assertEqual(rc, expected, state)

    def test_open_pr_success_returns_0(self) -> None:
        with mock.patch.object(
            gh_ops.GitHubClient, "open_pr", return_value={"verified": True, "ci": {"state": gh_ops.CI_SUCCESS}}
        ):
            rc = gh_ops.main(["open-pr", "--issue", "70", "--head", "feat/x", "--title", "t"])
        self.assertEqual(rc, 0)

    def test_mark_verified_pending_returns_3(self) -> None:
        with mock.patch.object(
            gh_ops.GitHubClient,
            "mark_verified",
            return_value={"verified": False, "ci": {"state": gh_ops.CI_PENDING}},
        ):
            rc = gh_ops.main(["mark-verified", "--issue", "70", "--head", "feat/x"])
        self.assertEqual(rc, 3)

    def test_main_ci_reports_conclusion_and_maps_exit_code(self) -> None:
        for state, expected in (
            (gh_ops.CI_SUCCESS, 0),
            (gh_ops.CI_FAILURE, 1),
            (gh_ops.CI_PENDING, 3),
        ):
            ci = {"state": state, "reason": "x", "runs": []}
            with mock.patch.object(gh_ops.GitHubClient, "ci_status", return_value=ci) as ci_mock, \
                 contextlib.redirect_stdout(io.StringIO()) as buf:
                rc = gh_ops.main(["main-ci", "--sha", "deadbeef"])
            self.assertEqual(rc, expected, state)
            self.assertIn(f"conclusion: {state}", buf.getvalue())
            self.assertEqual(ci_mock.call_args.kwargs["event"], "push")
            self.assertEqual(ci_mock.call_args.kwargs["branch"], "main")
            self.assertEqual(ci_mock.call_args.kwargs["wait_s"], 0.0)


# --------------------------------------------------------------------------- #
# 3. agent_runner supervision
# --------------------------------------------------------------------------- #
class TestResolveSupervision(unittest.TestCase):
    def test_config_defaults_are_used(self) -> None:
        cfg = {"runtime": {"agent_timeout_s": 90, "done_grace_s": 5, "status_poll_s": 2}}
        ns = SimpleNamespace(timeout=None, done_grace=None, status_poll=None)
        resolution = agent_runner.resolve_supervision(cfg, ns)
        self.assertEqual(resolution["timeout_s"], 90.0)
        self.assertEqual(resolution["done_grace_s"], 5.0)
        self.assertEqual(resolution["poll_s"], 2.0)

    def test_cli_flags_override_and_zero_means_unlimited(self) -> None:
        cfg = {"runtime": {"agent_timeout_s": 90, "done_grace_s": 5, "status_poll_s": 2}}
        ns = SimpleNamespace(timeout=0.0, done_grace=0.0, status_poll=0.0)
        resolution = agent_runner.resolve_supervision(cfg, ns)
        self.assertIsNone(resolution["timeout_s"])
        self.assertEqual(resolution["done_grace_s"], 0.0)
        # A poll interval is clamped so the watcher cannot spin.
        self.assertEqual(resolution["poll_s"], 1.0)

    def test_missing_runtime_keys_fall_back_to_module_defaults(self) -> None:
        resolution = agent_runner.resolve_supervision(
            {}, SimpleNamespace(timeout=None, done_grace=None, status_poll=None)
        )
        self.assertEqual(resolution["timeout_s"], agent_runner.DEFAULT_AGENT_TIMEOUT_S)
        self.assertEqual(resolution["done_grace_s"], agent_runner.DEFAULT_DONE_GRACE_S)
        self.assertEqual(resolution["poll_s"], agent_runner.DEFAULT_STATUS_POLL_S)

    def test_default_config_is_about_ninety_minutes(self) -> None:
        cfg = json.loads(agent_runner.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(cfg["runtime"]["agent_timeout_s"], 5400)
        self.assertGreater(cfg["runtime"]["done_grace_s"], 0)

    def test_done_statuses_by_role(self) -> None:
        cfg = {
            "agents": {
                "dev": {"role": "dev"},
                "qa": {"role": "qa"},
                "verifier": {"role": "verifier"},
            }
        }
        self.assertIn("status:ready-for-review", agent_runner.done_statuses_for("dev", cfg))
        self.assertIn("status:ready-for-review", agent_runner.done_statuses_for("qa", cfg))
        self.assertEqual(
            set(agent_runner.done_statuses_for("verifier", cfg)),
            {"status:verified", "status:changes-requested"},
        )


class TestSuperviseAgent(unittest.TestCase):
    def _run(self, proc, *, recorded, **kwargs):
        clock = _Clock()
        proc._now = clock.now  # drive the fake process's liveness by the same clock
        return agent_runner.supervise_agent(
            ["fake-agent"],
            cwd="/tmp",
            env={"X": "1"},
            capture=True,
            tick_s=1.0,
            kill_grace_s=0.0,
            popen=_popen(proc, recorded),
            killer=lambda p, sig: None,
            clock=clock,
            sleep=clock.sleep,
            **kwargs,
        )

    def test_capture_wiring_and_clean_exit(self) -> None:
        recorded: list[tuple[list[str], dict]] = []
        proc = _FakeProc([0.0], exit_at=2.0, returncode=7, stdout="hello\n", stderr="warn\n")
        result = self._run(proc, recorded=recorded)
        self.assertEqual(result["outcome"], agent_runner.OUTCOME_EXITED)
        self.assertEqual(result["returncode"], 7)
        self.assertEqual(result["stdout"], "hello\n")
        self.assertEqual(result["stderr"], "warn\n")
        _, kwargs = recorded[0]
        self.assertEqual(kwargs["cwd"], "/tmp")
        self.assertEqual(kwargs["env"], {"X": "1"})
        self.assertTrue(kwargs["stdout"] is subprocess.PIPE)
        self.assertTrue(kwargs["stderr"] is subprocess.PIPE)

    def test_wall_clock_timeout_kills_process_group(self) -> None:
        recorded: list[tuple[list[str], dict]] = []
        proc = _FakeProc([0.0])  # never exits on its own
        signals: list[int] = []
        clock = _Clock()
        result = agent_runner.supervise_agent(
            ["fake-agent"],
            cwd="/tmp",
            env={},
            capture=True,
            timeout_s=5.0,
            tick_s=1.0,
            kill_grace_s=0.0,
            popen=_popen(proc, recorded),
            killer=lambda p, sig: signals.append(sig),
            clock=clock,
            sleep=clock.sleep,
        )
        self.assertEqual(result["outcome"], agent_runner.OUTCOME_TIMEOUT)
        self.assertEqual(result["returncode"], agent_runner.TIMEOUT_EXIT_CODE)
        self.assertEqual(signals, [signal.SIGTERM, getattr(signal, "SIGKILL", signal.SIGTERM)])
        self.assertGreaterEqual(clock.now[0], 5.0)

    def test_no_timeout_waits_for_natural_exit(self) -> None:
        recorded: list[tuple[list[str], dict]] = []
        proc = _FakeProc([0.0], exit_at=8.0, returncode=0)
        result = self._run(proc, recorded=recorded, timeout_s=None)
        self.assertEqual(result["outcome"], agent_runner.OUTCOME_EXITED)
        self.assertEqual(result["returncode"], 0)

    def test_done_grace_terminates_after_issue_reaches_target(self) -> None:
        recorded: list[tuple[list[str], dict]] = []
        proc = _FakeProc([0.0])  # work is done, but the process idles on
        signals: list[int] = []
        clock = _Clock()
        calls: list[float] = []

        def done_check() -> bool:
            calls.append(clock.now[0])
            return True

        result = agent_runner.supervise_agent(
            ["fake-agent"],
            cwd="/tmp",
            env={},
            capture=True,
            done_check=done_check,
            done_grace_s=2.0,
            poll_s=1.0,
            tick_s=1.0,
            kill_grace_s=0.0,
            popen=_popen(proc, recorded),
            killer=lambda p, sig: signals.append(sig),
            clock=clock,
            sleep=clock.sleep,
        )
        self.assertEqual(result["outcome"], agent_runner.OUTCOME_DONE_GRACE)
        # The run counts as successful: the work landed.
        self.assertEqual(result["returncode"], 0)
        self.assertEqual(len(calls), 1)
        self.assertGreaterEqual(clock.now[0], 3.0)
        self.assertIn(signal.SIGTERM, signals)

    def test_done_check_errors_do_not_kill_the_run(self) -> None:
        recorded: list[tuple[list[str], dict]] = []
        proc = _FakeProc([0.0], exit_at=3.0, returncode=0)

        def boom() -> bool:
            raise RuntimeError("github down")

        result = self._run(proc, recorded=recorded, done_check=boom, poll_s=1.0, done_grace_s=1.0)
        self.assertEqual(result["outcome"], agent_runner.OUTCOME_EXITED)


class TestIssueDoneCheck(unittest.TestCase):
    def test_reports_done_when_issue_moves_into_target(self) -> None:
        client = _StatusClient("status:ready-for-dev")
        check = agent_runner.make_issue_done_check(
            70, ("status:ready-for-review",), client=client
        )
        self.assertFalse(check())
        client.status = "status:ready-for-review"
        self.assertTrue(check())

    def test_issue_already_in_target_waits_for_a_real_transition(self) -> None:
        client = _StatusClient("status:verified")
        check = agent_runner.make_issue_done_check(70, ("status:verified",), client=client)
        # A manual re-run on an already-verified Issue must not be killed at once.
        self.assertFalse(check())
        client.status = "status:in-progress"
        self.assertFalse(check())
        client.status = "status:verified"
        self.assertTrue(check())


# --------------------------------------------------------------------------- #
# 4. agent_runner CLI: timeout is forwarded and surfaced in the receipt
# --------------------------------------------------------------------------- #
class TestRunnerCliTimeout(unittest.TestCase):
    def _run_cli(self, extra: list[str], supervise_result: dict) -> tuple[int, dict, dict]:
        observed: dict = {}

        def fake_supervise(cmd, **kwargs):
            observed.update(kwargs)
            return supervise_result

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(agent_runner, "hydrate_issue_task", return_value="HYDRATED"), \
                 mock.patch.object(agent_runner, "make_issue_done_check", return_value=None), \
                 mock.patch.object(agent_runner, "supervise_agent", side_effect=fake_supervise), \
                 contextlib.redirect_stdout(buf):
                rc = agent_runner.main(
                    ["run", "agent_c", "--issue", "70", "-p", "--receipt",
                     "--log-dir", tmp, *extra]
                )
        return rc, observed, json.loads(buf.getvalue().strip())

    def test_timeout_outcome_sets_receipt_status_timeout(self) -> None:
        rc, observed, receipt = self._run_cli(
            [],
            {"returncode": 124, "stdout": "", "stderr": "", "outcome": "timeout", "elapsed_s": 5.0},
        )
        self.assertEqual(rc, 124)
        self.assertEqual(observed["timeout_s"], agent_runner.DEFAULT_AGENT_TIMEOUT_S)
        self.assertEqual(receipt["status"], agent_runner.TIMEOUT_STATUS)
        self.assertEqual(receipt["termination"], "timeout")
        self.assertTrue(any("exceeded" in b for b in receipt["blockers"]))

    def test_cli_timeout_flag_reaches_supervisor(self) -> None:
        rc, observed, receipt = self._run_cli(
            ["--timeout", "42"],
            {"returncode": 0, "stdout": "", "stderr": "", "outcome": "exited", "elapsed_s": 1.0},
        )
        self.assertEqual(rc, 0)
        self.assertEqual(observed["timeout_s"], 42.0)
        self.assertNotIn("termination", receipt)


# --------------------------------------------------------------------------- #
# 5. wave_runner: CI re-check + timeout escalation
# --------------------------------------------------------------------------- #
class TestWaveCiGate(unittest.TestCase):
    def _orch(self, gh, runner, **kwargs):
        return wave_runner.WaveOrchestrator(
            [70], github=gh, runner=runner, prepare_worktrees=False, parallel=1, **kwargs
        )

    def _green_runner(self, gh):
        def runner(agent_id, issue_num, **kwargs):
            gh.set_status("status:ready-for-review" if agent_id == "agent_c" else "status:verified")
            return {"returncode": 0}

        return runner

    def test_verified_requires_green_ci(self) -> None:
        gh = FakeGitHub(
            _issue(), pr={"number": 1, "url": "https://pr/1"}, pr_files=["scripts/x.py"]
        )
        rec = self._orch(gh, self._green_runner(gh)).run()[0]
        self.assertEqual(rec["status"], "verified")
        self.assertEqual(rec["ci"], gh_ops.CI_SUCCESS)
        self.assertEqual(gh.ci_calls[0]["require_events"], (gh_ops.PR_EVENT,))

    def test_pending_ci_reports_ci_pending(self) -> None:
        gh = FakeGitHub(
            _issue(),
            pr={"number": 1, "url": "https://pr/1"},
            pr_files=["scripts/x.py"],
            ci_state=gh_ops.CI_PENDING,
            ci_reason="run(s) still in progress",
        )
        rec = self._orch(gh, self._green_runner(gh)).run()[0]
        self.assertEqual(rec["status"], wave_runner.CI_PENDING_STATUS)
        self.assertEqual(rec["ci"], gh_ops.CI_PENDING)
        self.assertTrue(any("CI not finished" in b for b in rec["blockers"]))

    def test_failed_ci_reports_ci_failed(self) -> None:
        gh = FakeGitHub(
            _issue(),
            pr={"number": 1, "url": "https://pr/1"},
            pr_files=["scripts/x.py"],
            ci_state=gh_ops.CI_FAILURE,
            ci_reason="failed run(s): RoofSim CI",
        )
        rec = self._orch(gh, self._green_runner(gh)).run()[0]
        self.assertEqual(rec["status"], wave_runner.CI_FAILED_STATUS)
        self.assertTrue(any("CI failed" in b for b in rec["blockers"]))

    def test_dev_timeout_escalates_without_verifier(self) -> None:
        gh = FakeGitHub(_issue())
        calls: list[str] = []

        def runner(agent_id, issue_num, **kwargs):
            calls.append(agent_id)
            return {"returncode": 124, "status": "timeout"}

        rec = self._orch(gh, runner).run()[0]
        self.assertEqual(calls, ["agent_c"])
        self.assertEqual(rec["status"], "escalated")
        self.assertIn((70, wave_runner.ESCALATION_LABEL), gh.added_labels)
        self.assertTrue(any("timed out" in b for b in rec["blockers"]))

    def test_verifier_timeout_escalates(self) -> None:
        gh = FakeGitHub(_issue())
        calls: list[str] = []

        def runner(agent_id, issue_num, **kwargs):
            calls.append(agent_id)
            if agent_id == "agent_c":
                gh.set_status("status:ready-for-review")
                return {"returncode": 0}
            return {"returncode": 124, "status": "timeout"}

        rec = self._orch(gh, runner).run()[0]
        self.assertEqual(calls, ["agent_c", "agent_d"])
        self.assertEqual(rec["status"], "escalated")
        self.assertIn((70, wave_runner.ESCALATION_LABEL), gh.added_labels)


class TestDefaultAgentRunner(unittest.TestCase):
    def test_forwards_timeout_and_parses_receipt(self) -> None:
        completed = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=json.dumps({"status": "ready-for-review", "log_path": "/tmp/x.log"}),
            stderr="",
        )
        with mock.patch.object(wave_runner.subprocess, "run", return_value=completed) as run_mock:
            res = wave_runner.default_agent_runner(
                "agent_c", 70, worktree="/tmp/wt", branch="feat/x", role="dev", timeout_s=120
            )
        cmd = run_mock.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--timeout") + 1], "120")
        # The outer subprocess gets a safety margin over the inner limit.
        self.assertEqual(run_mock.call_args.kwargs["timeout"], 420.0)
        self.assertEqual(res["status"], "ready-for-review")
        self.assertEqual(res["log_path"], "/tmp/x.log")

    def test_outer_timeout_maps_to_timeout_status(self) -> None:
        with mock.patch.object(
            wave_runner.subprocess,
            "run",
            side_effect=subprocess.TimeoutExpired(cmd=["x"], timeout=1),
        ):
            res = wave_runner.default_agent_runner(
                "agent_c", 70, worktree="/tmp/wt", branch="feat/x", role="dev", timeout_s=10
            )
        self.assertEqual(res["status"], wave_runner.AGENT_TIMEOUT_STATUS)
        self.assertEqual(res["returncode"], 124)


# --------------------------------------------------------------------------- #
# 5b. Real (tiny, local) process tree: the group kill reaches grandchildren.
# --------------------------------------------------------------------------- #
@unittest.skipUnless(hasattr(__import__("os"), "killpg"), "POSIX process groups only")
class TestRealProcessGroupKill(unittest.TestCase):
    def test_timeout_terminates_child_and_grandchild(self) -> None:
        import os
        import time

        with tempfile.TemporaryDirectory() as tmp:
            pid_file = Path(tmp) / "grandchild.pid"
            # Parent spawns a long-sleeping grandchild, records its pid, then idles.
            script = (
                "import subprocess, sys, time\n"
                "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
                f"open({str(pid_file)!r}, 'w').write(str(g.pid))\n"
                "print('started', flush=True)\n"
                "time.sleep(120)\n"
            )
            started = time.monotonic()
            result = agent_runner.supervise_agent(
                [sys.executable, "-c", script],
                cwd=tmp,
                env=dict(os.environ),
                capture=True,
                timeout_s=3.0,
                tick_s=0.05,
                kill_grace_s=2.0,
            )
            elapsed = time.monotonic() - started
            self.assertEqual(result["outcome"], agent_runner.OUTCOME_TIMEOUT)
            self.assertEqual(result["returncode"], agent_runner.TIMEOUT_EXIT_CODE)
            self.assertIn("started", result["stdout"])
            self.assertLess(elapsed, 30.0)
            gpid = int(pid_file.read_text())
            # The grandchild was in the agent's process group, so it is gone too.
            deadline = time.monotonic() + 5.0
            alive = True
            while alive and time.monotonic() < deadline:
                try:
                    os.kill(gpid, 0)
                    # A zombie reparented to init still answers kill(0); check its state.
                    stat = Path(f"/proc/{gpid}/stat")
                    alive = not (stat.exists() and stat.read_text().split()[2] == "Z")
                except ProcessLookupError:
                    alive = False
                if alive:
                    time.sleep(0.05)
            self.assertFalse(alive, "grandchild survived the process-group kill")


# --------------------------------------------------------------------------- #
# 7. Review round 1 regressions (Agent D blockers on 33efe53)
# --------------------------------------------------------------------------- #
class TestCancelledDuplicateOrdering(unittest.TestCase):
    """Blocker 3: a cancelled push duplicate must never depend on run-id order."""

    def _pr(self, run_id: int, **kw) -> dict:
        return _run(run_id=run_id, event="pull_request", **kw)

    def test_push_newer_than_pr_in_progress_then_cancelled(self) -> None:
        pr_ok = self._pr(10)
        push_running = _run(run_id=11, status="in_progress", conclusion=None)
        self.assertEqual(gh_ops.summarize_ci([pr_ok, push_running])["state"], gh_ops.CI_PENDING)
        push_cancelled = _run(run_id=11, conclusion="cancelled")
        res = gh_ops.summarize_ci([pr_ok, push_cancelled], require_events=(gh_ops.PR_EVENT,))
        self.assertEqual(res["state"], gh_ops.CI_SUCCESS, res)

    def test_push_older_than_pr_cancelled(self) -> None:
        res = gh_ops.summarize_ci(
            [_run(run_id=5, conclusion="cancelled"), self._pr(6)], require_events=(gh_ops.PR_EVENT,)
        )
        self.assertEqual(res["state"], gh_ops.CI_SUCCESS, res)

    def test_cancelled_push_does_not_hide_a_pending_or_failed_pr_run(self) -> None:
        cancelled = _run(run_id=12, conclusion="cancelled")
        pending = gh_ops.summarize_ci([self._pr(10, status="in_progress", conclusion=None), cancelled])
        self.assertEqual(pending["state"], gh_ops.CI_PENDING)
        failed = gh_ops.summarize_ci([self._pr(10, conclusion="failure"), cancelled])
        self.assertEqual(failed["state"], gh_ops.CI_FAILURE)

    def test_lone_cancelled_push_is_failure(self) -> None:
        res = gh_ops.summarize_ci([_run(run_id=3, conclusion="cancelled")])
        self.assertEqual(res["state"], gh_ops.CI_FAILURE)

    def test_cancelled_pr_run_superseded_by_rerun_is_ignored(self) -> None:
        res = gh_ops.summarize_ci([self._pr(20), self._pr(4, conclusion="cancelled")])
        self.assertEqual(res["state"], gh_ops.CI_SUCCESS, res)

    def test_latest_pr_run_cancelled_is_failure(self) -> None:
        res = gh_ops.summarize_ci(
            [_run(run_id=1), self._pr(2, conclusion="cancelled")], require_events=(gh_ops.PR_EVENT,)
        )
        self.assertEqual(res["state"], gh_ops.CI_FAILURE)


class _FakeRepo:
    """Stateful fake GitHub backend shared by the REST and gh transport fakes."""

    SHA = "c" * 40

    def __init__(self) -> None:
        self.prs: list[dict] = []
        self.runs: list[dict] = [_run(run_id=1)]
        self.labels = {"status:ready-for-review"}
        self.comments: list[str] = []
        self.pr_creates = 0
        self.pr_edits = 0

    def open_prs(self) -> list[dict]:
        return [p for p in self.prs if p["state"] == "open"]

    def create_pr(self, body: str) -> dict:
        self.pr_creates += 1
        if self.open_prs():
            raise RuntimeError("A pull request already exists for o:feat/x.")
        pr = {"number": 7, "html_url": "https://pr/7", "state": "open", "body": body,
              "head": {"sha": self.SHA}}
        self.prs.append(pr)
        # GitHub registers the pull_request run shortly after the PR opens.
        self.runs.append(_run(run_id=2, event="pull_request", status="in_progress", conclusion=None))
        return pr

    def finish_pr_run(self) -> None:
        self.runs[-1] = _run(run_id=2, event="pull_request")

    # REST surface -------------------------------------------------------
    def rest(self, method: str, endpoint: str, payload=None):
        if method == "GET" and endpoint.startswith("/pulls?"):
            return [dict(p) for p in self.open_prs()]
        if method == "POST" and endpoint == "/pulls":
            return dict(self.create_pr(payload["body"]))
        if method == "PATCH" and endpoint.startswith("/pulls/"):
            self.pr_edits += 1
            return {}
        if method == "GET" and endpoint.startswith("/actions/runs?"):
            return {"workflow_runs": list(self.runs)}
        if method == "POST" and endpoint.endswith("/comments"):
            self.comments.append(payload["body"])
            return {}
        if method == "GET" and endpoint.startswith("/issues/"):
            return {"labels": [{"name": n} for n in sorted(self.labels)]}
        if method == "PATCH" and endpoint.startswith("/issues/"):
            self.labels = set(payload["labels"])
            return {}
        raise AssertionError(f"unexpected REST call {method} {endpoint}")

    # gh CLI surface -----------------------------------------------------
    def gh(self, cmd: list[str], **kwargs) -> str:
        assert kwargs.get("timeout"), "every gh call must be bounded by a timeout"
        args = cmd[1:]
        if args[:2] == ["pr", "list"]:
            return json.dumps([
                {"number": p["number"], "url": p["html_url"], "state": "OPEN", "headRefOid": self.SHA}
                for p in self.open_prs()
            ])
        if args[:2] == ["pr", "create"]:
            return self.create_pr(args[args.index("--body") + 1])["html_url"]
        if args[:2] == ["pr", "edit"]:
            self.pr_edits += 1
            return ""
        if args[0] == "api" and "/git/ref/heads/" in args[1]:
            return json.dumps({"object": {"sha": self.SHA}})
        if args[0] == "api" and "/actions/runs?" in args[1]:
            return json.dumps({"workflow_runs": list(self.runs)})
        if args[:2] == ["issue", "comment"]:
            self.comments.append(args[args.index("--body") + 1])
            return ""
        if args[:2] == ["issue", "edit"]:
            for i, a in enumerate(args):
                if a == "--remove-label":
                    self.labels.discard(args[i + 1])
            for i, a in enumerate(args):
                if a == "--add-label":
                    self.labels.add(args[i + 1])
            return ""
        raise AssertionError(f"unexpected gh call {args}")


class TestOpenPrIdempotentRetry(unittest.TestCase):
    """Blocker 1: re-running open-pr after a ci-pending exit reuses the open PR."""

    _REAL_CLIENT = gh_ops.GitHubClient

    def _client(self, repo: _FakeRepo, mode: str) -> tuple[gh_ops.GitHubClient, contextlib.ExitStack]:
        client = self._REAL_CLIENT(repo="o/r", dry_run=False, sleep_func=lambda s: None)
        stack = contextlib.ExitStack()
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        if mode == "rest":
            client.gh_bin = None
            client.token = "t"
            stack.enter_context(mock.patch.object(client, "_rest", side_effect=repo.rest))
        else:
            client.gh_bin = "/fake/gh"
            stack.enter_context(
                mock.patch.object(gh_ops.subprocess, "check_output", side_effect=repo.gh)
            )
        return client, stack

    def test_pending_then_retry_verifies_without_recreating_pr(self) -> None:
        for mode in ("rest", "gh"):
            with self.subTest(transport=mode):
                repo = _FakeRepo()
                client, stack = self._client(repo, mode)
                with stack:
                    first = client.open_pr(70, "feat/x", "main", "T", "original body")
                    self.assertFalse(first["verified"])
                    self.assertEqual(first["ci"]["state"], gh_ops.CI_PENDING)
                    self.assertNotIn("status:verified", repo.labels)

                    repo.finish_pr_run()
                    second = client.open_pr(70, "feat/x", "main", "T2", "rewritten body")
                self.assertTrue(second["verified"], second)
                self.assertTrue(second.get("reused"))
                self.assertEqual(repo.pr_creates, 1)
                self.assertEqual(repo.pr_edits, 0)
                self.assertIn("original body", repo.prs[0]["body"])
                self.assertIn("status:verified", repo.labels)
                self.assertNotIn("status:ready-for-review", repo.labels)

    def test_cli_retry_exit_codes_pending_then_success(self) -> None:
        repo = _FakeRepo()
        argv = ["open-pr", "--issue", "70", "--head", "feat/x", "--title", "T"]

        def make_client(*a, **kw):
            client, stack = self._client(repo, "rest")
            self.addCleanup(stack.close)
            stack.__enter__()
            return client

        with mock.patch.object(gh_ops, "GitHubClient", side_effect=make_client), \
             mock.patch.object(gh_ops, "detect_repo_slug", return_value="o/r"):
            self.assertEqual(gh_ops.main(argv), 3)
            repo.finish_pr_run()
            self.assertEqual(gh_ops.main(argv), 0)
        self.assertEqual(repo.pr_creates, 1)


class TestWaveVerifierCiExitCodes(unittest.TestCase):
    """Blocker 2: real open-pr exits (3/1, Issue left at ready-for-review) are CI outcomes."""

    def _run(self, gh, verifier_rc, *, open_pr=True):
        def runner(agent_id, issue_num, **kwargs):
            if agent_id == "agent_c":
                gh.set_status("status:ready-for-review")
                return {"returncode": 0}
            if open_pr:
                gh.pr = {"number": 9, "url": "https://pr/9", "state": "OPEN", "headRefOid": "b" * 40}
            return {"returncode": verifier_rc}  # Issue stays at status:ready-for-review

        return wave_runner.WaveOrchestrator(
            [70], github=gh, runner=runner, prepare_worktrees=False, parallel=1
        ).run()[0]

    def test_exit_3_pending_reports_ci_pending_without_escalation(self) -> None:
        gh = FakeGitHub(_issue(), ci_state=gh_ops.CI_PENDING, ci_reason="in progress")
        rec = self._run(gh, 3)
        self.assertEqual(rec["status"], wave_runner.CI_PENDING_STATUS)
        self.assertEqual(rec["pr_url"], "https://pr/9")
        self.assertEqual(gh.added_labels, [])
        self.assertEqual(gh.ci_calls[0]["head_sha"], "b" * 40)
        self.assertEqual(gh.mark_verified_calls, [])
        self.assertEqual(wave_runner.status_of(gh.issue), "status:ready-for-review")

    def test_exit_1_failed_reports_ci_failed_without_escalation(self) -> None:
        gh = FakeGitHub(_issue(), ci_state=gh_ops.CI_FAILURE, ci_reason="failed run(s)")
        rec = self._run(gh, 1)
        self.assertEqual(rec["status"], wave_runner.CI_FAILED_STATUS)
        self.assertEqual(gh.added_labels, [])
        self.assertTrue(any("CI failed" in b for b in rec["blockers"]))

    def test_ci_green_by_recheck_sets_verified_through_the_gate(self) -> None:
        gh = FakeGitHub(_issue(), ci_state=gh_ops.CI_SUCCESS)
        rec = self._run(gh, 3)
        self.assertEqual(rec["status"], "verified")
        self.assertEqual(len(gh.mark_verified_calls), 1)
        self.assertEqual(gh.mark_verified_calls[0]["sha"], "b" * 40)
        self.assertEqual(wave_runner.status_of(gh.issue), "status:verified")

    def test_nonzero_exit_without_pr_still_escalates(self) -> None:
        gh = FakeGitHub(_issue())
        rec = self._run(gh, 2, open_pr=False)
        self.assertEqual(rec["status"], "escalated")
        self.assertIn((70, wave_runner.ESCALATION_LABEL), gh.added_labels)

    def test_closed_pr_is_not_a_ci_outcome(self) -> None:
        gh = FakeGitHub(_issue(), pr={"number": 1, "url": "u", "state": "CLOSED"})
        rec = self._run(gh, 3, open_pr=False)
        self.assertEqual(rec["status"], "escalated")


class TestOuterSafetyTimeout(unittest.TestCase):
    """Blocker 4: the wave's outer bound is finite with the default configuration."""

    def _outer(self, timeout_s=None):
        completed = subprocess.CompletedProcess(args=[], returncode=0, stdout="{}", stderr="")
        with mock.patch.object(wave_runner.subprocess, "run", return_value=completed) as run_mock:
            wave_runner.default_agent_runner(
                "agent_c", 70, worktree="/tmp/wt", branch="feat/x", role="dev", timeout_s=timeout_s
            )
        return run_mock.call_args

    def test_default_config_gives_finite_margin_above_5400(self) -> None:
        call = self._outer()
        self.assertNotIn("--timeout", call.args[0])
        self.assertEqual(call.kwargs["timeout"], 5400.0 + wave_runner.OUTER_TIMEOUT_MARGIN_S)

    def test_local_config_override_is_honoured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "agents.local.json"
            local.write_text(json.dumps({"runtime": {"agent_timeout_s": 600}}), encoding="utf-8")
            with mock.patch.dict("os.environ", {agent_runner.LOCAL_CONFIG_ENV: str(local)}):
                call = self._outer()
        self.assertEqual(call.kwargs["timeout"], 600.0 + wave_runner.OUTER_TIMEOUT_MARGIN_S)

    def test_explicit_unlimited_is_unbounded(self) -> None:
        call = self._outer(0)
        self.assertEqual(call.args[0][call.args[0].index("--timeout") + 1], "0")
        self.assertIsNone(call.kwargs["timeout"])

    def test_unreadable_config_falls_back_to_module_default(self) -> None:
        with mock.patch.object(agent_runner, "load_effective_config", side_effect=ValueError("bad")):
            self.assertEqual(
                wave_runner.outer_timeout_for(None),
                agent_runner.DEFAULT_AGENT_TIMEOUT_S + wave_runner.OUTER_TIMEOUT_MARGIN_S,
            )


class TestBlockingGitHubCalls(unittest.TestCase):
    """Blocker 5: a hung GitHub call can delay neither agent termination nor CI waits."""

    @unittest.skipUnless(hasattr(__import__("os"), "killpg"), "POSIX process groups only")
    def test_blocking_done_check_cannot_postpone_the_wall_clock_limit(self) -> None:
        import os
        import threading
        import time

        release = threading.Event()
        self.addCleanup(release.set)
        probes: list[float] = []

        def hung_done_check() -> bool:
            probes.append(time.monotonic())
            release.wait(120)  # a GitHub status request that never returns
            return False

        started = time.monotonic()
        result = agent_runner.supervise_agent(
            [sys.executable, "-c", "import time; time.sleep(120)"],
            cwd=tempfile.gettempdir(),
            env=dict(os.environ),
            capture=True,
            timeout_s=1.5,
            done_check=hung_done_check,
            poll_s=0.0,
            tick_s=0.05,
            kill_grace_s=2.0,
        )
        elapsed = time.monotonic() - started
        self.assertEqual(result["outcome"], agent_runner.OUTCOME_TIMEOUT)
        self.assertEqual(result["returncode"], agent_runner.TIMEOUT_EXIT_CODE)
        self.assertLess(elapsed, 15.0)
        self.assertEqual(len(probes), 1, "a hung probe must not be stacked up")

    def test_fake_clock_blocking_probe_still_times_out(self) -> None:
        import threading

        release = threading.Event()
        self.addCleanup(release.set)
        proc = _FakeProc([0.0])
        clock = _Clock()
        proc._now = clock.now
        result = agent_runner.supervise_agent(
            ["fake-agent"], cwd="/tmp", env={}, capture=True,
            timeout_s=5.0, done_check=lambda: release.wait(120), poll_s=1.0,
            tick_s=0.01, kill_grace_s=0.0,
            popen=_popen(proc, []), killer=lambda p, sig: None,
            clock=clock, sleep=lambda s: clock.sleep(1.0),
        )
        self.assertEqual(result["outcome"], agent_runner.OUTCOME_TIMEOUT)

    def test_gh_calls_pass_a_timeout_and_map_expiry_to_error(self) -> None:
        client = gh_ops.GitHubClient(repo="o/r", timeout=7.0)
        client.gh_bin = "/fake/gh"
        seen: list[dict] = []

        def hung(cmd, **kwargs):
            seen.append(kwargs)
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))

        with mock.patch.object(gh_ops.subprocess, "check_output", side_effect=hung):
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                client.get_issue(70)
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                client.list_workflow_runs("abc")
        self.assertTrue(seen and all(k.get("timeout") == 7.0 for k in seen))

    def test_wait_for_ci_respects_its_deadline_across_hung_fetches(self) -> None:
        client = gh_ops.GitHubClient(repo="o/r", timeout=5.0)
        client.gh_bin = "/fake/gh"
        clock = _Clock()
        client._clock = clock
        client._sleep = clock.sleep

        def hung(cmd, **kwargs):
            clock.sleep(kwargs["timeout"])  # the bounded call burns its full timeout
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

        with mock.patch.object(gh_ops.subprocess, "check_output", side_effect=hung):
            res = client.ci_status("abc", wait_s=60.0, poll_s=10.0)
        self.assertEqual(res["state"], gh_ops.CI_PENDING)
        self.assertIn("timed out", res["reason"])
        self.assertLessEqual(clock.now[0], 60.0 + 5.0)

    @unittest.skipUnless(__import__("os").name == "posix", "POSIX shell script")
    def test_real_hung_gh_binary_is_killed_by_timeout(self) -> None:
        import os
        import time

        with tempfile.TemporaryDirectory() as tmp:
            fake_gh = Path(tmp) / "gh"
            fake_gh.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n", encoding="utf-8")
            os.chmod(fake_gh, 0o755)
            client = gh_ops.GitHubClient(repo="o/r", timeout=0.5)
            client.gh_bin = str(fake_gh)
            started = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                client.get_issue(70)
            self.assertLess(time.monotonic() - started, 10.0)


# --------------------------------------------------------------------------- #
# 6. CI workflow triggers (text-level; PyYAML is a dev-only dependency)
# --------------------------------------------------------------------------- #
class TestCiWorkflowConfig(unittest.TestCase):
    def setUp(self) -> None:
        self.text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    def test_pushes_to_issue_branches_and_main(self) -> None:
        for pattern in ("main", "feat/**", "fix/**", "test/**", "chore/**"):
            self.assertIn(pattern, self.text)

    def test_pull_request_trigger_is_kept(self) -> None:
        self.assertIn("pull_request:", self.text)

    def test_per_sha_concurrency_avoids_duplicate_runs(self) -> None:
        self.assertIn("concurrency:", self.text)
        self.assertIn("github.event.pull_request.head.sha || github.sha", self.text)
        self.assertIn("cancel-in-progress:", self.text)


if __name__ == "__main__":
    unittest.main()
