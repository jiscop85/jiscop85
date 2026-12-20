"""Isolated regression tests for the cloud agent: every network call is simulated, production is never touched."""
import importlib.util
import json
import os
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("cloud_agent", Path(__file__).with_name("cloud_agent.py"))


@pytest.fixture
def ca(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "jiscop85/jiscop85")
    monkeypatch.setenv("GITHUB_REPOSITORY_OWNER", "jiscop85")
    monkeypatch.setenv("AGENT_OUT", str(tmp_path / "out"))
    for k in ("FORCE", "REFRESH_ACHIEVEMENTS", "GITHUB_STEP_SUMMARY", "GITHUB_OUTPUT", "GITHUB_RUN_ID"):
        monkeypatch.delenv(k, raising=False)
    mod = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(mod)
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    return mod


class FakeGitHub:
    """In-memory stand-in for the endpoints the agent uses."""

    def __init__(self, ca, body=None, list_error=None):
        self.ca, self.issues, self.comments, self.writes, self.list_error = ca, [], [], [], list_error
        if body is not None:
            self.issues.append({"number": 1, "title": ca.STATE_TITLE, "body": body})

    def api(self, path, auth=True):
        if path.startswith("repos/jiscop85/jiscop85/issues?state=all"):
            if self.list_error:
                raise self.ca.ApiError("GET issues: HTTP %d" % self.list_error, self.list_error)
            return self.issues
        if "actions/artifacts" in path:
            return {"artifacts": []}
        if "Private" in path:
            raise self.ca.ApiError("GET private: HTTP 404", 404)
        if "actions/runs" in path:
            return {"workflow_runs": [
                {"id": 99, "path": ".github/workflows/homonovus-agent.yml", "status": "in_progress", "conclusion": None,
                 "head_sha": "aaaaaaa", "html_url": "u0", "name": "monitor"},
                {"id": 98, "path": ".github/workflows/ci.yml", "status": "completed", "conclusion": "success",
                 "head_sha": "bbbbbbb", "html_url": "u1", "name": "CI"}]}
        if "/pulls?" in path or "/issues?state=open" in path:
            return []
        if path.startswith("search/issues"):
            return {"total_count": 0, "incomplete_results": False}
        if path.startswith("users/"):
            return [{"full_name": "jiscop85/dfa", "stargazers_count": 8, "fork": False}]
        raise AssertionError(path)

    def write(self, method, path, payload, tries=3):
        self.writes.append((method, path))
        if path.endswith("/comments"):
            self.comments.append(payload["body"])
            return {}
        if method == "POST":
            self.issues.append({"number": 7, "title": payload["title"], "body": payload["body"]})
            return {"number": 7}
        self.issues[0]["body"] = payload["body"]
        return {}


def install(ca, monkeypatch, gh, cfg_repos=("jiscop85/A",), work_error=None):
    monkeypatch.setattr(ca, "api", gh.api)
    monkeypatch.setattr(ca, "api_write", gh.write)
    monkeypatch.setattr(ca, "request", lambda url, **kw: (200, '<img alt="Achievement: Pull Shark">'
                                                          '<span class="achievement-tier-label">x3</span>'))
    ca.CFG["repos"] = list(cfg_repos)
    if work_error:
        def boom(*a, **k):
            raise work_error
        monkeypatch.setattr(ca, "work", boom)


def state_of(gh):
    import re
    return json.loads(re.search(r"```json\n(.*?)\n```", gh.issues[0]["body"], re.S).group(1))


def test_pull_shark_contradiction_is_not_reported_as_progress(ca):
    rows = ca.achievement_rows({"Pull Shark": 0}, set(), {"Pull Shark": 3}, {"Pull Shark": [2, 16, 128, 1024]})
    assert rows[0][1] == "confirmed x3"
    assert "inconsistent" in rows[0][2] and rows[0][3] == "unavailable"
    ok = ca.achievement_rows({"Pull Shark": 162}, set(), {"Pull Shark": 3}, {"Pull Shark": [2, 16, 128, 1024]})
    assert "next estimated tier at 1024 (+862)" in ok[0][2] and ok[0][3] == "estimated"
    part = ca.achievement_rows({"Pull Shark": 162}, {"Pull Shark"}, {}, {"Pull Shark": [2, 16, 128, 1024]})
    assert part[0][1] == "profile unavailable" and part[0][3] == "partial"


def test_inaccessible_repository_is_never_ok(ca, monkeypatch):
    gh = FakeGitHub(ca)
    install(ca, monkeypatch, gh, ("jiscop85/Private",))
    assert ca.check_ci()["jiscop85/Private"]["state"] == "inaccessible"
    assert ca.open_items("jiscop85/Private") == {"state": "inaccessible"}


def test_monitor_does_not_grade_its_own_run(ca, monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "99")
    gh = FakeGitHub(ca)
    install(ca, monkeypatch, gh, ("jiscop85/jiscop85",))
    r = ca.check_ci()["jiscop85/jiscop85"]
    assert r["state"] == "success" and r["sha"] == "bbbbbbb"


def test_missed_window_separates_unknown_history(ca):
    now = 200000 * 9000 + 60
    w = ca.missed_window(now, 200000, {199998, 200000}, tracking_since=199997)
    assert w["window_slots"] == 10 and w["unknown_history"] == 6
    assert w["completed"] == 2 and w["missed"] == 2       # 199997 and 199999


def test_schema_validation_drops_unknown_and_old_format(ca):
    st, problems = ca.validate_state({"last_slot": 5, "run": "rm -rf /", "ci": {"r": ["success", "x", "u"]},
                                      "consecutive_failures": True})
    assert st["last_slot"] == 5 and "run" not in st and "ci" not in st and "consecutive_failures" not in st
    assert len(problems) == 3
    assert ca.validate_state([1, 2])[0] == {}


def test_load_states(ca, monkeypatch):
    install(ca, monkeypatch, FakeGitHub(ca))
    assert ca.load_state()[0] == "not_found"
    install(ca, monkeypatch, FakeGitHub(ca, body="```json\n{broken\n```"))
    status, number, st, problems = ca.load_state()
    assert (status, number, st) == ("found", 1, {}) and "corrupted" in problems[0]
    install(ca, monkeypatch, FakeGitHub(ca, list_error=503))
    assert ca.load_state()[0] == "error"
    install(ca, monkeypatch, FakeGitHub(ca, list_error=403))
    assert "permission" in ca.load_state()[3][0]


def test_no_duplicate_checkpoint_when_listing_fails(ca, monkeypatch):
    gh = FakeGitHub(ca, list_error=502)
    install(ca, monkeypatch, gh)
    assert ca.main(now_s=200000 * 9000 + 10) == 1          # failure is reported, not hidden
    assert not any(m == "POST" for m, _ in gh.writes)       # and no second issue is created


def test_consecutive_failures_alert_once_at_three(ca, monkeypatch):
    gh = FakeGitHub(ca, body='```json\n{"version": 3}\n```')
    install(ca, monkeypatch, gh, work_error=RuntimeError("simulated outage"))
    for k in range(4):
        assert ca.main(now_s=(200000 + k) * 9000 + 10) == 1
    assert state_of(gh)["consecutive_failures"] == 4
    assert len(gh.comments) == 1 and "3 times in a row" in gh.comments[0] and "simulated outage" in gh.comments[0]


def test_success_resets_failures_and_dedups_slot(ca, monkeypatch):
    gh = FakeGitHub(ca, body='```json\n{"version": 3, "consecutive_failures": 2}\n```')
    install(ca, monkeypatch, gh)
    assert ca.main(now_s=200000 * 9000 + 10) == 0
    st = state_of(gh)
    assert st["consecutive_failures"] == 0 and st["last_slot"] == 200000
    n = len(gh.writes)
    assert ca.main(now_s=200000 * 9000 + 900) == 0 and len(gh.writes) == n     # same slot: nothing written


def test_achievements_refresh_at_most_every_24h(ca, monkeypatch):
    gh = FakeGitHub(ca, body='```json\n{"version": 3}\n```')
    install(ca, monkeypatch, gh)
    calls = []
    real = ca.achievements
    monkeypatch.setattr(ca, "achievements", lambda: calls.append(1) or real())
    t0 = 200000 * 9000 + 10
    for k in range(5):                                        # 5 slots = 12.5 h
        ca.main(now_s=t0 + k * 9000)
    assert len(calls) == 1
    ca.main(now_s=t0 + 10 * 9000)                             # 25 h later
    assert len(calls) == 2
    monkeypatch.setenv("REFRESH_ACHIEVEMENTS", "true")
    ca.main(now_s=t0 + 11 * 9000)                             # explicit manual refresh
    assert len(calls) == 3


def test_save_failure_is_reported(ca, monkeypatch):
    gh = FakeGitHub(ca, body='```json\n{"version": 3}\n```')
    install(ca, monkeypatch, gh)

    def fail(*a, **k):
        raise ca.ApiError("PATCH issue: HTTP 500", 500)
    monkeypatch.setattr(ca, "api_write", fail)
    assert ca.main(now_s=200000 * 9000 + 10) == 1


def test_identity_guard(ca, monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY_OWNER", "someone-else")
    assert ca.main(now_s=200000 * 9000) == 1


def test_public_config_lists_no_private_repo(ca):
    assert "jiscop85/Humanoid-Locomotion-Core" not in ca.CFG["repos"]
    assert os.path.exists(Path(__file__).with_name("config.json"))
