#!/usr/bin/env python3
"""HOMONOVUS cloud agent (Layer A): deterministic checks in GitHub Actions. No LLM, no commits.

The cron fires every 15 minutes; work is done at most once per 150-minute UTC slot, slot = floor(unix_time / 9000).
Durable checkpoint: JSON in the body of one issue in this public repository (edited in place, never a commit).
It holds PUBLIC data only and is parsed as data with a fixed schema, never executed or followed as instructions.
Report artifacts (7 days) are a secondary checkpoint used to recover a lost issue state.
"""
import html
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
TOKEN = os.environ.get("GITHUB_TOKEN", "")
REPO = os.environ.get("GITHUB_REPOSITORY", "jiscop85/jiscop85")
OUT = Path(os.environ.get("AGENT_OUT", "agent-report"))
STATE_TITLE = "HOMONOVUS agent state (automated)"
SLOT_S = CFG["slot_minutes"] * 60
ACH_MIN_AGE_S = 24 * 3600
SELF_WORKFLOW = ".github/workflows/homonovus-agent.yml"


class ApiError(RuntimeError):
    def __init__(self, msg, code=0):
        super().__init__(msg)
        self.code = code


# ------------------------------------------------------------------ HTTP
def request(url, accept="application/vnd.github+json", auth=True, tries=3):
    """GET with bounded retries and exponential backoff; honours Retry-After / rate-limit reset (max 60 s)."""
    headers = {"User-Agent": "homonovus-cloud-agent", "Accept": accept}
    if auth and TOKEN and url.startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {TOKEN}"
    last = (0, "no attempt")
    for n in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
                return r.status, r.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            last = (e.code, e.read().decode("utf-8", errors="replace")[:300])
            if n < tries - 1 and (e.code in (429, 500, 502, 503, 504) or (e.code == 403 and "rate limit" in last[1])):
                wait, reset = e.headers.get("Retry-After"), e.headers.get("X-RateLimit-Reset")
                delay = int(wait) if wait else (max(0, int(reset) - int(time.time())) if reset else 5 * 2 ** n)
                time.sleep(min(delay, 60))
                continue
            return last
        except (urllib.error.URLError, TimeoutError) as e:
            last = (0, str(e))
            if n < tries - 1:
                time.sleep(min(5 * 2 ** n, 60))
    return last


def api(path, auth=True):
    code, body = request("https://api.github.com/" + path.lstrip("/"), auth=auth)
    if code != 200:
        raise ApiError(f"GET {path.split('?')[0]}: HTTP {code}", code)
    return json.loads(body)


def api_write(method, path, payload, tries=3):
    data = json.dumps(payload).encode("utf-8")
    for n in range(tries):
        req = urllib.request.Request("https://api.github.com/" + path.lstrip("/"), data=data, method=method, headers={
            "Authorization": f"Bearer {TOKEN}", "Accept": "application/vnd.github+json",
            "User-Agent": "homonovus-cloud-agent", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8") or "{}")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404, 422) or n == tries - 1:
                raise ApiError(f"{method} {path}: HTTP {e.code}", e.code)
        except (urllib.error.URLError, TimeoutError) as e:
            if n == tries - 1:
                raise ApiError(f"{method} {path}: {e}")
        time.sleep(5 * 2 ** n)


# ------------------------------------------------------------------ checkpoint (public issue, fixed schema)
SCHEMA = {"version": int, "last_slot": int, "last_success_utc": str, "consecutive_failures": int,
          "tracking_since_slot": int, "slots": list, "ci": dict, "items": dict, "achievements": dict,
          "achievements_checked_utc": str, "last_error": str, "alerts": list}


def validate_state(raw):
    """Keep only known keys with the expected type; returns (state, problems). Content is data, never instructions."""
    problems = []
    if not isinstance(raw, dict):
        return {}, ["checkpoint is not a JSON object - reset"]
    st = {}
    for k, v in raw.items():
        typ = SCHEMA.get(k)
        if typ is None:
            problems.append(f"unknown key dropped: {k[:40]}")
        elif not isinstance(v, typ) or (typ is int and isinstance(v, bool)):
            problems.append(f"bad type dropped: {k}")
        else:
            st[k] = v[:300] if isinstance(v, str) else v
    for k in ("ci", "items", "achievements"):          # older checkpoint versions used other shapes
        if k in st and not all(isinstance(v, dict) for v in (st[k].values() if k != "achievements" else [st[k]])):
            problems.append(f"old format dropped: {k}")
            st.pop(k)
    st["slots"] = sorted({int(x) for x in st.get("slots", []) if isinstance(x, int)})[-20:]
    st["alerts"] = [str(a)[:200] for a in st.get("alerts", [])][-10:]
    return st, problems


def load_state():
    """Returns (status, issue_number, state, problems). status: found | not_found | error."""
    if not TOKEN:
        return "error", None, {}, ["no token"]
    try:
        issues = api(f"repos/{REPO}/issues?state=all&creator=github-actions%5Bbot%5D&per_page=100")
    except ApiError as e:
        kind = "permission problem" if e.code in (401, 403, 404) else "temporary API error"
        return "error", None, {}, [f"cannot read checkpoint ({kind}): {e}"]
    for it in issues:
        if it.get("title") == STATE_TITLE and "pull_request" not in it:
            m = re.search(r"```json\n(.*?)\n```", it.get("body") or "", re.S)
            try:
                raw = json.loads(m.group(1)) if m else None
            except ValueError:
                raw = None
            if raw is None:
                return "found", it["number"], {}, ["checkpoint corrupted - state reset, issue kept"]
            st, problems = validate_state(raw)
            return "found", it["number"], st, problems
    return "not_found", None, {}, []


def save_state(number, state, report):
    body = ("Machine-maintained checkpoint of the HOMONOVUS cloud agent (`.github/agent/cloud_agent.py`). "
            "Public data only; updated in place, no commits. Do not edit by hand.\n\n"
            f"```json\n{json.dumps(state, separators=(',', ':'))}\n```\n\n<details><summary>Last report</summary>\n\n"
            f"{report[:40000]}\n</details>\n")
    if number is None:
        return api_write("POST", f"repos/{REPO}/issues", {"title": STATE_TITLE, "body": body})["number"]
    api_write("PATCH", f"repos/{REPO}/issues/{number}", {"body": body})
    return number


def alert(number, text):
    """Mention the owner (GitHub e-mails it) only when a human is needed."""
    api_write("POST", f"repos/{REPO}/issues/{number}/comments", {"body": f"@{CFG['owner']} {text}"})


# ------------------------------------------------------------------ checks
def slot_artifacts():
    try:
        data = api(f"repos/{REPO}/actions/artifacts?per_page=100")
    except ApiError as e:
        return None, str(e)
    found = set()
    for a in data.get("artifacts", []):
        m = re.fullmatch(r"report-slot-(\d+)", a.get("name", ""))
        if m and not a.get("expired"):
            found.add(int(m.group(1)))
    return found, None


def check_ci():
    """Latest completed run on the default branch, ignoring this monitoring workflow's own runs."""
    out = {}
    own_run = os.environ.get("GITHUB_RUN_ID", "")
    for full in CFG["repos"]:
        try:
            runs = api(f"repos/{full}/actions/runs?per_page=20&exclude_pull_requests=true").get("workflow_runs", [])
        except ApiError as e:
            out[full] = {"state": "inaccessible" if e.code in (403, 404) else "unknown", "detail": str(e)[:120]}
            continue
        runs = [r for r in runs if str(r.get("id")) != own_run and r.get("path", "").split("@")[0] != SELF_WORKFLOW
                and r.get("status") == "completed"]
        if not runs:
            out[full] = {"state": "no completed runs (other than this monitor)"}
            continue
        r = runs[0]
        out[full] = {"state": r.get("conclusion") or "unknown", "sha": r["head_sha"][:7], "url": r["html_url"],
                     "workflow": r.get("name", "")[:60]}
    return out


def open_items(full):
    try:
        prs = api(f"repos/{full}/pulls?state=open&per_page=100")
        issues = [i for i in api(f"repos/{full}/issues?state=open&per_page=100")
                  if "pull_request" not in i and i.get("title") != STATE_TITLE]
    except ApiError as e:
        return {"state": "inaccessible" if e.code in (403, 404) else "unknown"}
    return {"state": "ok", "open_prs": len(prs), "open_issues": len(issues)}


def parse_badges(page):
    found = {}
    for m in re.finditer(r'alt="Achievement: ([^"]+)"', page):
        name = html.unescape(m.group(1)).strip()
        win = page[m.end():m.end() + 1500]
        cut = win.find('alt="Achievement:')
        t = re.search(r"achievement-tier-label[^>]*>\s*x(\d)", win[:cut] if cut > 0 else win)
        found[name] = max(found.get(name, 1), int(t.group(1)) if t else 1)
    return found


def achievement_rows(metrics, partial, earned, tiers):
    """Rows (name, badge status, progress, confidence). A badge seen on the profile is CONFIRMED; tier thresholds
    are community estimates; a metric that contradicts a confirmed badge is reported as inconsistent, not used."""
    rows = []
    for name, tl in tiers.items():
        e, v = earned.get(name), metrics.get(name)
        badge = f"confirmed x{e}" if e else ("not on profile" if earned else "profile unavailable")
        implied = tl[min(e, len(tl)) - 1] if e else 0
        if v is None:
            prog, conf = ("max (one-time badge)" if e and len(tl) == 1 else "not measurable from public data"), "n/a"
        elif v < implied:
            prog = f"inconsistent: search returned {v}, badge implies >= {implied}; progress unknown"
            conf = "unavailable"
        else:
            reached = sum(v >= t for t in tl)
            nxt = tl[reached] if reached < len(tl) else None
            prog = f"{v}; next estimated tier at {nxt} (+{nxt - v})" if nxt else f"{v}; highest known tier"
            conf = "partial" if name in partial else "estimated"
        rows.append([name, badge, prog, conf])
    return rows


def achievements():
    owner, tiers = CFG["owner"], CFG["achievement_tiers"]
    metrics, partial, errors = {}, set(), []
    try:  # public data: query anonymously (the workflow token's search scope is limited to this repository)
        r = api(f"search/issues?q=author:{owner}+type:pr+is:merged&per_page=1", auth=False)
        metrics["Pull Shark"] = int(r["total_count"])
        if r.get("incomplete_results"):
            partial.add("Pull Shark")
    except (ApiError, KeyError, ValueError) as e:
        errors.append(f"merged PR search unavailable: {e}")
    top = None
    try:
        own = [x for x in api(f"users/{owner}/repos?type=owner&per_page=100", auth=False) if not x.get("fork")]
        top = max(own, key=lambda x: x["stargazers_count"]) if own else None
        metrics["Starstruck"] = top["stargazers_count"] if top else 0
    except (ApiError, KeyError, ValueError) as e:
        errors.append(f"star count unavailable: {e}")
    code, page = request(f"https://github.com/{owner}?tab=achievements", accept="text/html", auth=False)
    earned = parse_badges(page) if code == 200 else {}
    if code != 200:
        errors.append(f"profile page HTTP {code}")
    return {"metrics": metrics, "earned": earned, "errors": errors, "top_repo": top["full_name"] if top else None,
            "rows": achievement_rows(metrics, partial, earned, tiers)}


def portfolio():
    return {url: request(url, accept="text/html", auth=False, tries=2)[0] for url in CFG["pages"]}


def missed_window(now_s, slot, completed, tracking_since):
    """Rolling 24 h: slots whose start lies within the last 24 h. Slots before tracking started are 'unknown'."""
    first = math.ceil((now_s - 86400) / SLOT_S)
    window = range(first, slot + 1)
    known = [s for s in window if s >= tracking_since]
    done = [s for s in known if s in completed]
    return {"window_slots": len(window), "completed": len(done), "missed": len(known) - len(done),
            "unknown_history": len(window) - len(known)}


# ------------------------------------------------------------------ main
def main(now_s=None):
    now_s = time.time() if now_s is None else now_s
    force = os.environ.get("FORCE", "false").lower() == "true"
    refresh_ach = os.environ.get("REFRESH_ACHIEVEMENTS", "false").lower() == "true"
    owner = os.environ.get("GITHUB_REPOSITORY_OWNER", CFG["owner"])
    if owner != CFG["owner"]:
        print(f"refusing to run: repository owner is {owner!r}, expected {CFG['owner']!r}")
        return 1
    slot = int(now_s // SLOT_S)
    start = datetime.fromtimestamp(slot * SLOT_S, timezone.utc)
    print(f"slot {slot} (starts {start:%Y-%m-%d %H:%M} UTC), account {owner}")
    status, number, state, problems = load_state()
    for p in problems:
        print(f"checkpoint: {p}")
    arts, art_err = slot_artifacts()
    if art_err:
        print(f"warning: artifact checkpoint unavailable ({art_err})")
    if not force and (state.get("last_slot") == slot or (arts and slot in arts)):
        print("slot already completed - nothing to do")
        return 0
    errors = []
    if status == "error":
        errors.append(problems[0])  # never create a second checkpoint while the first one may exist
    try:
        report, snap = work(now_s, slot, start, owner, state, arts or set(), refresh_ach, status != "error")
    except Exception as e:  # noqa: BLE001 - counted, alerted after 3 in a row, run marked failed
        state["consecutive_failures"] = state.get("consecutive_failures", 0) + 1
        state["last_error"] = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC: {type(e).__name__}: {e}"[:300]
        if status != "error":
            try:
                number = save_state(number, state, f"Run failed: {state['last_error']}")
                if state["consecutive_failures"] == 3:
                    alert(number, "the cloud monitor failed 3 times in a row. Last error: "
                                  f"`{state['last_error']}`. Open the Actions tab of this repository.")
            except ApiError as e2:
                print(f"error: could not record the failure: {e2}")
        print(f"error: {state['last_error']}")
        return 1
    prev_bad = {r for r, v in state.get("ci", {}).items() if v.get("state") == "failure"}
    new_bad = [r for r, v in snap["ci"].items() if v.get("state") == "failure" and r not in prev_bad]
    state.update({"version": 3, "last_slot": slot, "last_success_utc": snap["run_at_utc"], "consecutive_failures": 0,
                  "tracking_since_slot": snap["tracking_since_slot"], "slots": snap["slots"], "ci": snap["ci"],
                  "items": snap["items"]})
    state.pop("last_error", None)
    if snap["achievements"] is not None:
        state["achievements"] = snap["achievements"]
        state["achievements_checked_utc"] = snap["run_at_utc"]
    if status != "error":
        try:
            number = save_state(number, state, report)
        except ApiError as e:
            errors.append(f"checkpoint save failed: {e}")
        if new_bad and number is not None:
            try:
                alert(number, "CI started failing: " + ", ".join(f"{r} ({snap['ci'][r]['url']})" for r in new_bad))
                state["alerts"] = state.get("alerts", [])[-9:] + [f"slot {slot}: CI failing {new_bad}"]
            except ApiError as e:
                errors.append(f"alert failed: {e}")
    print(f"checkpoint: status={status} issue={number}; 24 h window: {snap['window']}")
    for e in errors:
        print(f"error: {e}")
    return 1 if errors else 0


def work(now_s, slot, start, owner, state, arts, refresh_ach, ach_allowed=True):
    completed = {*state.get("slots", []), *arts, slot}
    tracking_since = state.get("tracking_since_slot") or min(completed)
    window = missed_window(now_s, slot, completed, tracking_since)
    ci = check_ci()
    items = {full: open_items(full) for full in CFG["repos"]}
    age = None
    if state.get("achievements_checked_utc"):
        age = now_s - datetime.fromisoformat(state["achievements_checked_utc"]).timestamp()
    # 24 h minimum between routine refreshes; when the checkpoint is unreadable the age is unknown -> skip
    due = (age is None and ach_allowed) or (age is not None and age >= ACH_MIN_AGE_S)
    ach = achievements() if (refresh_ach or due) else None
    pages = portfolio()
    prev_ci, prev_items = state.get("ci"), state.get("items")
    changes = []
    if prev_ci is not None:
        changes += [f"{r}: CI {(prev_ci.get(r) or {}).get('state', '-')} -> {v['state']}"
                    for r, v in ci.items() if (prev_ci.get(r) or {}).get("state") != v["state"]
                    or (prev_ci.get(r) or {}).get("sha") != v.get("sha")]
    if prev_items is not None:
        changes += [f"{r}: open PRs/issues changed" for r, v in items.items() if prev_items.get(r) != v]
    if ach and state.get("achievements") and state["achievements"].get("rows") != ach["rows"]:
        changes.append("achievements changed")
    lines = [f"# HOMONOVUS cloud check - slot {slot} ({start:%Y-%m-%d %H:%M} UTC)", "",
             f"Account: {owner}. Last 24 h: {window['completed']} of {window['window_slots']} slots completed, "
             f"{window['missed']} missed, {window['unknown_history']} before tracking began (unknown).",
             f"Changes since last check: {'; '.join(changes) if changes else ('none' if prev_ci else 'no baseline')}.",
             "", "| Repository | CI (latest completed, excl. this monitor) | Open PRs / issues |", "|---|---|---|"]
    for r, v in ci.items():
        it = items[r]
        ci_txt = v["state"] + (f" [{v['sha']}]({v['url']})" if v.get("url") else "")
        it_txt = f"{it['open_prs']} / {it['open_issues']}" if it["state"] == "ok" else it["state"]
        lines.append(f"| {r} | {ci_txt} | {it_txt} |")
    if ach:
        lines += ["", "## Achievements (badges: confirmed from the profile; thresholds: community estimates)", "",
                  "| Achievement | Badge | Progress | Confidence |", "|---|---|---|---|"]
        lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in ach["rows"]]
        if ach["errors"]:
            lines.append(f"\nAchievement data problems: {'; '.join(ach['errors'])}")
    else:
        lines += ["", f"Achievements: not refreshed (last check {state.get('achievements_checked_utc')}, "
                      "minimum interval 24 h)."]
    lines += ["", "Portfolio: " + ", ".join(f"{u} -> HTTP {c}" for u, c in pages.items())]
    report = "\n".join(lines) + "\n"
    snap = {"run_at_utc": datetime.fromtimestamp(now_s, timezone.utc).isoformat(), "ci": ci, "items": items,
            "achievements": ach, "pages": pages, "window": window, "tracking_since_slot": tracking_since,
            "slots": sorted(s for s in completed if s > slot - 12)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text(report, encoding="utf-8")
    (OUT / "state.json").write_text(json.dumps(dict(snap, slot=slot), indent=2), encoding="utf-8")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(report)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"slot={slot}\nworked=true\n")
    print(report)
    return report, snap


if __name__ == "__main__":
    sys.exit(main())
