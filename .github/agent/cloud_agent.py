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
                time.sleep(5 * (n + 1))
                continue
            return last
        except (urllib.error.URLError, TimeoutError) as e:
            last = (0, str(e))
            time.sleep(5 * (n + 1))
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


def main():
    force = os.environ.get("FORCE", "false").lower() == "true"
    owner = os.environ.get("GITHUB_REPOSITORY_OWNER", CFG["owner"])
    if owner != CFG["owner"]:                      # identity guard: never act for another account
        print(f"refusing to run: repository owner is {owner!r}, expected {CFG['owner']!r}")
        return 1
    slot = current_slot()
    start = datetime.fromtimestamp(slot * CFG["slot_minutes"] * 60, timezone.utc)
    print(f"slot {slot} (starts {start:%Y-%m-%d %H:%M} UTC), account {owner}")
    arts = slot_artifacts()
    if arts is not None and slot in arts and not force:
        print("slot already completed - nothing to do")
        return 0
    earlier = sorted(k for k in (arts or {}) if k < slot)
    last = earlier[-1] if earlier else None
    missed = (slot - last - 1) if last is not None else 0
    prev = previous_state(arts.get(last)) if last is not None else None
    ci, ach, pages = check_ci(), achievements(), portfolio()
    items = {full: open_items(full) for full in CFG["repos"]}
    changes = []
    if prev:
        old_ci = {r[0]: (r[1], r[2]) for r in prev.get("ci", [])}
        changes += [f"{r}: CI {old_ci.get(r, ('-', '-'))[0]}@{old_ci.get(r, ('-', '-'))[1]} -> {c}@{s}"
                    for r, c, s, _ in ci if old_ci.get(r) != (c, s)]
        old_items = prev.get("items", {})
        changes += [f"{r}: open PRs/issues changed" for r, v in items.items() if old_items.get(r) != v]
        if prev.get("achievements", {}).get("metrics") != ach["metrics"] or \
                prev.get("achievements", {}).get("earned") != ach["earned"]:
            changes.append(f"achievements: {prev.get('achievements', {}).get('metrics')} -> {ach['metrics']}")
    lines = [f"# HOMONOVUS cloud check - slot {slot} ({start:%Y-%m-%d %H:%M} UTC)", "",
             f"Account: {owner}. Previous completed slot: {last}. Missed slots since then: {missed}"
             f"{' (recovered: this run covers them, checks are snapshots)' if missed else ''}.",
             f"Changes since previous slot: {'; '.join(changes) if changes else ('none' if prev else 'no baseline')}.", ""]
    if prev and not changes and not force:
        lines.append("Nothing changed - short report.")
    else:
        lines += ["## CI (latest run per repository)", "", "| Repository | Result | Commit | Run |", "|---|---|---|---|"]
        lines += [f"| {r} | {c} | {s} | {u} |" for r, c, s, u in ci]
        lines += ["", "## Open pull requests / issues", ""]
        lines += [f"- {r}: {len(v.get('open_prs', []))} PR, {len(v.get('open_issues', []))} issues"
                  f"{' (' + v['error'] + ')' if 'error' in v else ''}" for r, v in items.items()]
        lines += ["", "## GitHub Achievements (public data)", "", "| Achievement | Profile | Progress |", "|---|---|---|"]
        lines += [f"| {n} | {e} | {p} |" for n, e, p in ach["rows"]]
        if ach.get("top_repo"):
            lines += ["", f"Most-starred own repository: {ach['top_repo']}"]
        lines += ["", "## Portfolio", "", "| URL | HTTP |", "|---|---|"] + [f"| {u} | {c} |" for u, c in pages]
    failing = [r for r, c, _, _ in ci if c == "failure"]
    lines += ["", f"Failing CI: {', '.join(failing) if failing else 'none'}. Errors: {ach['errors'] or 'none'}."]
    report = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text(report, encoding="utf-8")
    state = {"slot": slot, "slot_start_utc": start.isoformat(), "run_at_utc": datetime.now(timezone.utc).isoformat(),
             "previous_slot": last, "missed_slots": missed, "changes": changes, "ci": ci, "items": items,
             "achievements": ach, "pages": pages}
    (OUT / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(report)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"slot={slot}\nworked=true\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
