#!/usr/bin/env python3
"""HOMONOVUS cloud agent (Layer A): deterministic checks in GitHub Actions, no LLM, no commits.

Runs from a cron that fires every 30 minutes, but does work at most once per 150-minute UTC slot:
slot = floor(unix_time / 9000). A slot is "done" when an artifact named report-slot-<slot> exists, so a delayed
or missed cron run is picked up by the next one and two runs never do the same slot (the workflow also uses a
concurrency group). Output goes to the job summary and a 7-day artifact. Nothing is pushed anywhere.
"""
import html
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
TOKEN = os.environ.get("GITHUB_TOKEN", "")
REPO = os.environ.get("GITHUB_REPOSITORY", "jiscop85/jiscop85")
OUT = Path(os.environ.get("AGENT_OUT", "agent-report"))


def request(url, accept="application/vnd.github+json", auth=True, method="GET", tries=3):
    """GET with bounded retries; honours Retry-After / rate-limit reset (max 60 s wait)."""
    headers = {"User-Agent": "homonovus-cloud-agent", "Accept": accept}
    if auth and TOKEN and url.startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {TOKEN}"
    last = None
    for n in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers, method=method)
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            last = (e.code, e.read().decode("utf-8", errors="replace")[:300])
            if e.code in (403, 429) and n < tries - 1:
                wait = e.headers.get("Retry-After")
                reset = e.headers.get("X-RateLimit-Reset")
                delay = int(wait) if wait else (max(0, int(reset) - int(time.time())) if reset else 10)
                time.sleep(min(delay, 60))
                continue
            if e.code >= 500 and n < tries - 1:
                time.sleep(min(5 * 2 ** n, 60))   # exponential backoff
                continue
            return last
        except (urllib.error.URLError, TimeoutError) as e:
            last = (0, str(e))
            time.sleep(min(5 * 2 ** n, 60))
    return last


def api(path):
    code, body = request("https://api.github.com/" + path.lstrip("/"))
    if code != 200:
        raise RuntimeError(f"{path}: HTTP {code}")
    return json.loads(body)


def current_slot(now=None):
    now = time.time() if now is None else now
    return int(now // (CFG["slot_minutes"] * 60))


def slot_artifacts():
    """{slot: artifact} for the non-expired report artifacts (the persistent checkpoint store)."""
    found = {}
    try:
        data = api(f"repos/{REPO}/actions/artifacts?per_page=100")
    except RuntimeError as e:
        print(f"warning: cannot list artifacts ({e})")
        return None
    for a in data.get("artifacts", []):
        m = re.fullmatch(r"report-slot-(\d+)", a.get("name", ""))
        if m and not a.get("expired"):
            found.setdefault(int(m.group(1)), a)
    return found


def previous_state(art):
    """Download the state.json of an earlier slot (zip archive) to compare against."""
    if not art or not TOKEN:
        return None
    try:
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                return None

        req = urllib.request.Request(art["archive_download_url"], headers={
            "Authorization": f"Bearer {TOKEN}", "User-Agent": "homonovus-cloud-agent"})
        try:  # the API answers 302 to a signed storage URL that must be fetched WITHOUT the token
            urllib.request.build_opener(NoRedirect).open(req, timeout=60)
            raise RuntimeError("expected a redirect")
        except urllib.error.HTTPError as e:
            if e.code not in (301, 302, 303, 307):
                raise
            location = e.headers["Location"]
        with urllib.request.urlopen(urllib.request.Request(location), timeout=60) as r:
            with zipfile.ZipFile(io.BytesIO(r.read())) as z:
                return json.loads(z.read("state.json").decode("utf-8"))
    except Exception as e:  # noqa: BLE001 - comparison is optional
        print(f"warning: previous state unavailable ({e})")
        return None


def open_items(full):
    try:
        prs = api(f"repos/{full}/pulls?state=open&per_page=50")
        issues = [i for i in api(f"repos/{full}/issues?state=open&per_page=50") if "pull_request" not in i]
        return {"open_prs": [p["html_url"] for p in prs], "open_issues": [i["html_url"] for i in issues]}
    except RuntimeError as e:
        return {"error": str(e)}


def check_ci():
    rows = []
    for full in CFG["repos"]:
        try:
            runs = api(f"repos/{full}/actions/runs?per_page=1&exclude_pull_requests=true").get("workflow_runs", [])
            if not runs:
                rows.append((full, "no runs", "", ""))
                continue
            r = runs[0]
            rows.append((full, r.get("conclusion") or r.get("status"), r["head_sha"][:7], r["html_url"]))
        except RuntimeError as e:
            note = "no access (private repo; this public workflow's token cannot read it)" if "404" in str(e) else str(e)
            rows.append((full, note, "", ""))
    return rows


def achievements():
    owner, tiers = CFG["owner"], CFG["achievement_tiers"]
    out = {"metrics": {}, "earned": {}, "errors": []}
    try:
        out["metrics"]["Pull Shark"] = api(f"search/issues?q=author:{owner}+type:pr+is:merged&per_page=1")["total_count"]
    except RuntimeError as e:
        out["errors"].append(str(e))
    try:
        repos = api(f"users/{owner}/repos?type=owner&per_page=100")
        own = [r for r in repos if not r.get("fork")]
        top = max(own, key=lambda r: r["stargazers_count"]) if own else None
        out["metrics"]["Starstruck"] = top["stargazers_count"] if top else 0
        out["top_repo"] = top["full_name"] if top else None
    except RuntimeError as e:
        out["errors"].append(str(e))
    code, page = request(f"https://github.com/{owner}?tab=achievements", accept="text/html", auth=False)
    if code == 200:
        for m in re.finditer(r'alt="Achievement: ([^"]+)"', page):
            name = html.unescape(m.group(1)).strip()
            win = page[m.end():m.end() + 1500]
            cut = win.find('alt="Achievement:')
            t = re.search(r"achievement-tier-label[^>]*>\s*x(\d)", win[:cut] if cut > 0 else win)
            out["earned"][name] = max(out["earned"].get(name, 1), int(t.group(1)) if t else 1)
    else:
        out["errors"].append(f"profile page HTTP {code}")
    rows = []
    for name, tl in tiers.items():
        v, e = out["metrics"].get(name), out["earned"].get(name)
        if v is not None:
            reached = sum(v >= t for t in tl)
            nxt = tl[reached] if reached < len(tl) else None
            prog = f"{v}; next tier at {nxt} (+{nxt - v})" if nxt else f"{v}; max tier"
        else:
            prog = "one-time, earned" if e and len(tl) == 1 else "not measurable from public data"
        rows.append((name, f"x{e}" if e else "not on profile", prog))
    out["rows"] = rows
    return out


def portfolio():
    rows = []
    for url in CFG["pages"]:
        code, _ = request(url, accept="text/html", auth=False, tries=2)
        rows.append((url, code))
    return rows


STATE_TITLE = "HOMONOVUS agent state (automated)"


def api_write(method, path, payload, tries=4):
    """POST/PATCH with exponential backoff (5, 10, 20 s); raises after the last attempt."""
    data = json.dumps(payload).encode("utf-8")
    for n in range(tries):
        req = urllib.request.Request("https://api.github.com/" + path.lstrip("/"), data=data, method=method, headers={
            "Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json",
            "User-Agent": "homonovus-cloud-agent", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403) and "rate limit" not in e.read().decode("utf-8", "replace").lower():
                raise RuntimeError(f"{method} {path}: HTTP {e.code} (permission problem - needs a human)")
            if n == tries - 1:
                raise RuntimeError(f"{method} {path}: HTTP {e.code}")
        except (urllib.error.URLError, TimeoutError) as e:
            if n == tries - 1:
                raise RuntimeError(f"{method} {path}: {e}")
        time.sleep(5 * 2 ** n)


def load_state_issue():
    """Durable checkpoint = JSON in the body of one issue (no commits). Returns (number, state)."""
    if not TOKEN:
        return None, {}
    try:
        for it in api(f"repos/{REPO}/issues?state=all&creator=github-actions%5Bbot%5D&per_page=50"):
            if it.get("title") == STATE_TITLE and "pull_request" not in it:
                m = re.search(r"```json\n(.*?)\n```", it.get("body") or "", re.S)
                return it["number"], (json.loads(m.group(1)) if m else {})
    except (RuntimeError, ValueError) as e:
        print(f"warning: state issue unreadable ({e}); continuing from artifacts")
    return None, {}


def save_state_issue(number, state, report):
    if not TOKEN:
        return number
    body = ("Machine-maintained checkpoint of the HOMONOVUS cloud agent (`.github/agent/cloud_agent.py`). "
            "It is updated in place - no commits. Do not edit by hand.\n\n"
            f"```json\n{json.dumps(state, separators=(',', ':'))}\n```\n\n<details><summary>Last report</summary>\n\n"
            f"{report[:50000]}\n</details>\n")
    if number is None:
        return api_write("POST", f"repos/{REPO}/issues", {"title": STATE_TITLE, "body": body})["number"]
    api_write("PATCH", f"repos/{REPO}/issues/{number}", {"body": body})
    return number


def alert(number, text):
    """Notify the owner only for problems that need a human (GitHub e-mails the mention)."""
    if TOKEN and number is not None:
        api_write("POST", f"repos/{REPO}/issues/{number}/comments", {"body": f"@{CFG['owner']} {text}"})


def main():
    force = os.environ.get("FORCE", "false").lower() == "true"
    owner = os.environ.get("GITHUB_REPOSITORY_OWNER", CFG["owner"])
    if owner != CFG["owner"]:                      # identity guard: never act for another account
        print(f"refusing to run: repository owner is {owner!r}, expected {CFG['owner']!r}")
        return 1
    slot = current_slot()
    start = datetime.fromtimestamp(slot * CFG["slot_minutes"] * 60, timezone.utc)
    print(f"slot {slot} (starts {start:%Y-%m-%d %H:%M} UTC), account {owner}")
    number, state = load_state_issue()
    arts = slot_artifacts()
    if not force and (state.get("last_slot") == slot or (arts is not None and slot in arts)):
        print("slot already completed - nothing to do")
        return 0
    healed = []
    if number is None and TOKEN:
        healed.append("checkpoint issue missing - recreated")
    try:
        report, snapshot = work(slot, start, owner, state, arts, force)
    except Exception as e:  # noqa: BLE001 - record, alert after 3 in a row, then fail the run
        state["consecutive_failures"] = state.get("consecutive_failures", 0) + 1
        state["last_error"] = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC: {e}"[:300]
        number = save_state_issue(number, state, f"Run failed: {e}")
        if state["consecutive_failures"] == 3:
            alert(number, f"the cloud agent failed 3 times in a row. Last error: `{state['last_error']}`. "
                          "Open the Actions tab of this repository; if it is a permission problem, re-enable "
                          "Actions or the workflow.")
        raise
    prev_fail = {r for r, c in state.get("ci", {}).items() if c[0] == "failure"}
    new_fail = [r for r, c in snapshot["ci"].items() if c[0] == "failure" and r not in prev_fail]
    slots = sorted({*state.get("slots", []), slot})
    slots = [x for x in slots if x > slot - 10]                     # last 24 h (9.6 slots)
    state.update({"version": 2, "last_slot": slot, "last_success_utc": snapshot["run_at_utc"],
                  "consecutive_failures": 0, "slots": slots, "missed_24h": max(0, min(10, slot - slots[0] + 1)) -
                  len(slots), "ci": snapshot["ci"], "items": snapshot["items"], "healed": healed})
    if snapshot.get("achievements"):
        state["achievements"] = snapshot["achievements"]
        state["achievements_checked_utc"] = snapshot["run_at_utc"]
    number = save_state_issue(number, state, report)
    if new_fail:
        alert(number, "CI started failing: " + ", ".join(f"{r} ({snapshot['ci'][r][2]})" for r in new_fail))
    print(f"checkpoint issue #{number}; missed slots in last 24 h: {state['missed_24h']}; healed: {healed or 'none'}")
    return 0


def work(slot, start, owner, state, arts, force):
    earlier = sorted({*(k for k in (arts or {}) if k < slot), *(k for k in state.get("slots", []) if k < slot)})
    last = earlier[-1] if earlier else None
    missed = (slot - last - 1) if last is not None else 0
    prev_ci = state.get("ci")
    prev_items = state.get("items")
    if prev_ci is None and last is not None and arts and last in arts:   # recover from the artifact checkpoint
        old = previous_state(arts[last]) or {}
        prev_ci = {r[0]: [r[1], r[2], r[3]] for r in old.get("ci", [])}
        prev_items = old.get("items")
    ci_rows = check_ci()
    ci = {r: [c, s, u] for r, c, s, u in ci_rows}
    items = {full: open_items(full) for full in CFG["repos"]}
    fresh = force or not state.get("achievements_checked_utc") or (
        datetime.now(timezone.utc) - datetime.fromisoformat(state["achievements_checked_utc"])).total_seconds() > 20 * 3600
    ach = achievements() if fresh else None                       # adaptive: achievements at most once a day
    pages = portfolio()
    changes = []
    if prev_ci is not None:
        changes += [f"{r}: CI {prev_ci.get(r, ['-', '-'])[0]}@{prev_ci.get(r, ['-', '-'])[1]} -> {v[0]}@{v[1]}"
                    for r, v in ci.items() if (prev_ci.get(r) or [None, None])[:2] != v[:2]]
    if prev_items is not None:
        changes += [f"{r}: open PRs/issues changed" for r, v in items.items() if prev_items.get(r) != v]
    if ach and state.get("achievements") and (state["achievements"].get("metrics") != ach["metrics"] or
                                              state["achievements"].get("earned") != ach["earned"]):
        changes.append(f"achievements: {state['achievements'].get('metrics')} -> {ach['metrics']}")
    baseline = prev_ci is not None
    lines = [f"# HOMONOVUS cloud check - slot {slot} ({start:%Y-%m-%d %H:%M} UTC)", "",
             f"Account: {owner}. Previous completed slot: {last}. Missed slots since then: {missed}"
             f"{' (recovered: this run covers them, checks are snapshots)' if missed else ''}.",
             f"Changes since previous slot: {'; '.join(changes) if changes else ('none' if baseline else 'no baseline')}.",
             ""]
    if baseline and not changes and not force:
        lines.append("Nothing changed - short report.")
    else:
        lines += ["## CI (latest run per repository)", "", "| Repository | Result | Commit | Run |", "|---|---|---|---|"]
        lines += [f"| {r} | {v[0]} | {v[1]} | {v[2]} |" for r, v in ci.items()]
        lines += ["", "## Open pull requests / issues", ""]
        lines += [f"- {r}: {len(v.get('open_prs', []))} PR, {len(v.get('open_issues', []))} issues"
                  f"{' (' + v['error'] + ')' if 'error' in v else ''}" for r, v in items.items()]
        if ach:
            lines += ["", "## GitHub Achievements (public data, thresholds are community estimates)", "",
                      "| Achievement | Profile | Progress |", "|---|---|---|"]
            lines += [f"| {n} | {e} | {p} |" for n, e, p in ach["rows"]]
            if ach.get("top_repo"):
                lines += ["", f"Most-starred own repository: {ach['top_repo']}"]
        lines += ["", "## Portfolio", "", "| URL | HTTP |", "|---|---|"] + [f"| {u} | {c} |" for u, c in pages]
    failing = [r for r, v in ci.items() if v[0] == "failure"]
    lines += ["", f"Failing CI: {', '.join(failing) if failing else 'none'}."
                  f"{' Achievement errors: ' + str(ach['errors']) if ach and ach['errors'] else ''}"]
    report = "\n".join(lines) + "\n"
    snapshot = {"slot": slot, "slot_start_utc": start.isoformat(), "run_at_utc": datetime.now(timezone.utc).isoformat(),
                "previous_slot": last, "missed_slots": missed, "changes": changes, "ci": ci, "items": items,
                "achievements": ach, "pages": pages}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text(report, encoding="utf-8")
    (OUT / "state.json").write_text(json.dumps(dict(snapshot, ci=ci_rows), indent=2), encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"slot={slot}\nworked=true\n")
    print(report)
    return report, snapshot


if __name__ == "__main__":
    sys.exit(main())
