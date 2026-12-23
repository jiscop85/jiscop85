"""Figures for the two featured projects, drawn from results.json (see experiments.py).

    python profile/cards.py         ->  profile/pose.svg, profile/telemetry.svg
"""
import json
from pathlib import Path

import numpy as np

from style import AMBER, BG, CYAN, INK, INK2, LINE, f, font_css

HERE = Path(__file__).resolve().parent
W, H = 640, 400


def wrap(body, title, desc):
    import html
    import re
    text = html.unescape("".join(re.findall(r">([^<]+)<", body)))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">'
            f'<title id="t">{title}</title><desc id="d">{desc}</desc><style>{font_css(text)}</style>'
            f'<defs><clipPath id="c"><rect width="{W}" height="{H}" rx="12"/></clipPath></defs>'
            f'<g clip-path="url(#c)"><rect width="{W}" height="{H}" fill="{BG}"/>{body}</g></svg>')


def poly(pts, **kw):
    attrs = " ".join(f'{k.replace("_", "-")}="{v}"' for k, v in kw.items())
    return f'<path d="M{"L".join(f"{f(x)} {f(y)}" for x, y in pts)}Z" {attrs}/>'


def stats(items, y=380):
    """Row of measured numbers under a figure."""
    out, col = "", (W - 48) / len(items)
    for i, (value, label) in enumerate(items):
        x = 24 + i * col
        out += (f'<text x="{f(x)}" y="{y - 24}" font-size="30" style="font-weight:600" fill="{INK}">{value}</text>'
                f'<text x="{f(x)}" y="{y}" font-size="19" fill="{INK2}">{label}</text>')
    return f'<path d="M0 {y - 62}H{W}" stroke="{LINE}"/>' + out


def pose_card(r):
    fx, (iw, ih), half = 1000.0, r["image"], r["marker_m"] / 2
    scale, cx, cy = 1.0, 320, 176                    # crop of the 1280 x 720 image around its centre

    def proj(rot, t, pts):
        p = (np.array(rot) @ np.array(pts, float).T).T + np.array(t)
        return [(cx + scale * fx * x / z, cy + scale * fx * y / z) for x, y, z in p]

    body = ""
    for m in sorted(r["scene"], key=lambda m: -m["t"][2]):
        b = half * (1 + 2 * 40 / 240)
        body += poly(proj(m["R"], m["t"], [(-b, b, 0), (b, b, 0), (b, -b, 0), (-b, -b, 0)]), fill="#DCE5ED")
        body += poly(proj(m["R"], m["t"], [(-half, half, 0), (half, half, 0), (half, -half, 0), (-half, -half, 0)]),
                     fill="#16202C")
        c = 2 * half / 6
        cells = ""
        for i, row in enumerate(m["bits"]):
            for j, bit in enumerate(row):
                if bit:
                    x0, y0 = -half + j * c, half - i * c
                    q = proj(m["R"], m["t"], [(x0, y0, 0), (x0 + c, y0, 0), (x0 + c, y0 - c, 0), (x0, y0 - c, 0)])
                    cells += "M" + "L".join(f"{f(x)} {f(y)}" for x, y in q) + "Z"
        body += f'<path d="{cells}" fill="#DCE5ED" stroke="#DCE5ED" stroke-width=".6"/>'
        # estimated pose: cube standing on the marker, plus its centre axis
        lo = [(-half, half, 0), (half, half, 0), (half, -half, 0), (-half, -half, 0)]
        hi = [(x, y, 2 * half) for x, y, _ in lo]
        a, z = proj(m["R_est"], m["t_est"], lo), proj(m["R_est"], m["t_est"], hi)
        body += poly(z, fill=CYAN, fill_opacity=".16", stroke="#3CCBEA", stroke_width="2", stroke_linejoin="round")
        body += poly(a, fill="none", stroke="#3CCBEA", stroke_width="2", stroke_linejoin="round")
        body += ('<path d="' + "".join(f"M{f(p[0])} {f(p[1])}L{f(q[0])} {f(q[1])}" for p, q in zip(a, z))
                 + '" stroke="#3CCBEA" stroke-width="2" fill="none" stroke-linecap="round"/>')
    e, d = r["rotation_error_deg"]["median"], r["translation_error_mm"]["median"]
    body += f'<rect y="318" width="{W}" height="82" fill="{BG}"/>'
    body += stats([(f'{r["detected"]} / {r["views"]}', "test views detected"), (f"{e:.2f}°", "median rotation error"),
                   (f"{d:.1f} mm", "median position error")])
    return wrap(body, "6-DoF object pose from one image",
                f'Three square markers seen from different angles with the estimated 3D cube drawn on each. Over '
                f'{r["views"]} synthetic views at 0.3 to 1.0 m, median error is {e:.2f} degrees and {d:.1f} mm.')


def telemetry_card(r):
    tr = r["trace"]
    truth, flag = set(tr["truth"]), set(tr["flag"])
    n = len(tr["temp_c"])
    rows = [("battery_pct", "Battery", "%", 0, 100), ("temp_c", "Temperature", "°C", 20, 100),
            ("ground_speed_mps", "Speed", "m/s", 0, 62), ("wind_speed_mps", "Wind", "m/s", 0, 37)]
    x0, x1, top, rh = 150, W - 24, 26, 66
    body = (f'<rect x="{x0}" y="{top - 8}" width="{f((x1 - x0) * 100 / n)}" height="{4 * rh}" fill="{LINE}" '
            'fill-opacity=".55"/>')
    normal = {}
    for k, *_ in rows:                               # nominal value = neighbours without injected faults
        v = np.array(tr[k], float)
        idx = np.array([i for i in range(n) if i not in truth])
        normal[k] = np.interp(np.arange(n), idx, v[idx])
    marks = ""
    for j, (k, name, unit, lo, hi) in enumerate(rows):
        y0 = top + j * rh + rh - 16

        def y(v):
            return y0 - (v - lo) / (hi - lo) * (rh - 20)
        px = [(x0 + (x1 - x0) * i / (n - 1), y(normal[k][i])) for i in range(0, n, 6)]
        body += f'<path d="M{x0} {y0 + 4}H{x1}" stroke="{LINE}"/>'
        body += (f'<path d="M{"L".join(f"{f(a)} {f(b)}" for a, b in px)}" fill="none" stroke="{CYAN}" '
                 'stroke-width="2" stroke-linejoin="round"/>')
        body += (f'<text x="24" y="{y0 - 14}" font-size="20" fill="{INK}">{name}</text>'
                 f'<text x="24" y="{y0 + 5}" font-size="16" fill="{INK2}">{unit}</text>')
        for i in sorted(truth):
            v = tr[k][i]
            if abs(v - normal[k][i]) > 0.15 * (hi - lo):       # the channel this fault was injected into
                assert i in flag, "a missed fault must be drawn differently"
                X, a, b = x0 + (x1 - x0) * i / (n - 1), y(normal[k][i]), y(v)
                marks += (f'<path d="M{f(X)} {f(a)}V{f(b)}" stroke="{AMBER}" stroke-width="1.5"/>'
                          f'<circle cx="{f(X)}" cy="{f(b)}" r="3.6" fill="{AMBER}" stroke="{BG}" stroke-width="1"/>')
    body += marks
    body += (f'<text x="{x0 + 24}" y="{top + 4 * rh + 8}" font-size="16" fill="{INK2}">take-off</text>'
             f'<text x="{x1}" y="{top + 4 * rh + 8}" font-size="16" fill="{INK2}" text-anchor="end">'
             'one simulated 5-minute flight, caught faults in orange</text>')
    fa = 100 * r["false_alarm_rate"]
    body += stats([(f'{r["caught"]} / {r["faults"]}', "injected faults caught"), (f"{fa:.1f} %", "false alarms"),
                   (f'{100 * r["false_alarm_rate_after_climb"]:.1f} %', "false alarms after climb")])
    return wrap(body, "Drone telemetry fault detection",
                f'Battery, temperature, speed and wind over one simulated flight, with detected faults marked. Over ten '
                f'unseen flights {r["caught"]} of {r["faults"]} injected faults are caught with {fa:.1f} percent false '
                'alarms, most of them during the take-off climb.')


if __name__ == "__main__":
    res = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    for name, svg in (("pose", pose_card(res["pose"])), ("telemetry", telemetry_card(res["telemetry"]))):
        (HERE / f"{name}.svg").write_text(svg, encoding="utf-8")
        print(name, round(len(svg) / 1024), "KB")
