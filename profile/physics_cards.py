"""Figures for the AI-for-physics projects, drawn from ai-for-physics/results/*.json.

    python profile/physics_cards.py         ->  ai-for-physics/figures/*.svg
"""
import base64
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np

from cards import H, W, stats, wrap
from style import AMBER, AMBER_HI, BG, CYAN, CYAN_HI, INK, INK2, LINE, f, font_css

LAB = Path(__file__).resolve().parents[1] / "ai-for-physics"


def load(name):
    return json.loads((LAB / "results" / f"{name}.json").read_text(encoding="utf-8"))


def line(pts, colour, width=2.4, extra=""):
    return (f'<path d="M{"L".join(f"{f(x)} {f(y)}" for x, y in pts)}" fill="none" stroke="{colour}" '
            f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" {extra}/>')


def label(x, y, text, colour=INK2, size=18, anchor="start"):
    return f'<text x="{f(x)}" y="{f(y)}" font-size="{size}" fill="{colour}" text-anchor="{anchor}">{text}</text>'


def cartpole(r):
    """Animated: the planned swing-up, then feedback balancing with a push. Real time."""
    dt, path, force = r["dt"], np.array(r["path"]), np.array(r["force"])
    n_plan = 125
    hold = 50                                        # rest at the end of the loop [frames]
    path = np.vstack([path, np.repeat(path[-1:], hold, 0)])
    force = np.concatenate([force, np.zeros(hold + 1)])
    dur, n = (len(path) - 1) * dt, len(path) - 1
    px, cx, y0, rod = 215.0, W / 2, 178, 0.5 * 215.0
    keys = list(range(0, n + 1, 3)) + ([n] if n % 3 else [])

    def kf(name, fn):
        return f"@keyframes {name}{{" + "".join(f"{f(100 * k / n)}%{{{fn(k)}}}" for k in keys) + "}"
    css = kf("cart", lambda k: f"transform:translateX({f(cx + path[k, 0] * px)}px)")
    css += kf("pole", lambda k: f"transform:rotate({f(-math.degrees(path[k, 1]))}deg)")
    css += kf("push", lambda k: f"transform:scaleX({f(force[k] / 10)})")
    a = f"{f(dur)}s linear infinite"
    css += f".cart{{animation:cart {a}}}.pole{{animation:pole {a}}}.push{{animation:push {a}}}"
    # still pose for reduced motion: moment just before the pole comes up
    css += ("@media (prefers-reduced-motion:reduce){*{animation-play-state:paused!important;"
            f"animation-delay:{f(-1.9)}s!important}}}}")
    tip = [(cx + x * px + rod * math.sin(t), y0 + rod * math.cos(t)) for x, t in path[:n_plan + 1]]
    half = 1.2 * px
    body = f'<style>{css}</style><path d="M{f(cx - half - 30)} {y0 + 17}H{f(cx + half + 30)}" stroke="{INK2}" stroke-width="2"/>'
    body += "".join(f'<path d="M{f(cx + s * (half + 30))} {y0 + 5}v24" stroke="{INK2}" stroke-width="2"/>' for s in (-1, 1))
    body += line(tip, CYAN, 1.8, 'stroke-dasharray="1 6"')
    body += (f'<g class="cart"><g transform="translate(0 {y0 + 40})"><path class="push" d="M0 0H70" stroke="{AMBER_HI}" '
             f'stroke-width="7"/></g>'
             f'<rect x="-34" y="{y0 - 14}" width="68" height="24" rx="6" fill="#C9D6E2"/>'
             f'<circle cx="-20" cy="{y0 + 11}" r="6" fill="#8CA2B8"/><circle cx="20" cy="{y0 + 11}" r="6" fill="#8CA2B8"/>'
             f'<g transform="translate(0 {y0})"><g class="pole"><path d="M0 0V{f(rod)}" stroke="{INK}" stroke-width="6" '
             f'stroke-linecap="round"/><circle cy="{f(rod)}" r="13" fill="{CYAN_HI}" stroke="{BG}" stroke-width="2"/></g>'
             f'<circle r="5" fill="{BG}"/></g></g>')
    body += stats([(f'{r["final_angle_error_deg"]:.1f}°', "from upright after 2.5 s"),
                   (f'{r["peak_force_N"]:.1f} N', "peak motor force"),
                   (f'{r["balance_peak_angle_deg"]:.1f}°', "largest tilt when pushed")])
    return wrap(body, "Cart-pole swing-up planned through a differentiable simulator",
                "A cart swings a hanging pole upright in 2.5 seconds, then balances it and recovers from a push. "
                "The orange bar is the motor force.")


def hamiltonian(r):
    ex, s = r["example"], r["summary"]
    cx, cy = 412, 166

    def pts(name, a=0, b=None):
        return [(cx + q * sx, cy - p * sy) for q, p in ex[name][a:b]]
    span = np.max([np.abs(np.array(ex[k])).max(0) for k in ("plain", "true", "hamiltonian")], 0)
    sx, sy = 196 / span[0], 136 / span[1]
    body = f'<path d="M196 {cy}H{W - 12}M{cx} 14V312" stroke="{LINE}"/>'
    body += line(pts("plain"), AMBER, 1.5, 'stroke-opacity=".9"')
    body += line(pts("true", 0, 90), INK, 6, 'stroke-opacity=".28"')
    body += line(pts("hamiltonian"), CYAN_HI, 1.8)
    body += label(cx + 52, cy - 8, "angle", anchor="middle") + label(cx + 8, cy - 58, "speed")
    body += (f'<path d="M24 34h22" stroke="{AMBER}" stroke-width="3"/>' + label(54, 40, "plain")
             + f'<path d="M24 60h22" stroke="{CYAN_HI}" stroke-width="3"/>' + label(54, 66, "Hamiltonian")
             + f'<path d="M24 86h22" stroke="{INK}" stroke-opacity=".35" stroke-width="7"/>' + label(54, 92, "true orbit"))
    p, h = s["plain"]["median_energy_error"], s["hamiltonian"]["median_energy_error"]
    body += stats([(f"{p:.2f}", "energy error, plain"), (f"{h:.3f}", "with Hamiltonian"),
                   (f"{p / h:.0f}×", "less energy error")])
    return wrap(body, "Hamiltonian neural network on a pendulum",
                f'Phase portrait of a pendulum over about 16 periods. The plain network drifts away from the true orbit; '
                f'the Hamiltonian network stays on it. Median energy error {p:.2f} against {h:.3f}.')


def burgers(r):
    u = np.array(r["field"])                         # [t, x]
    neg, mid, pos = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float) for c in (CYAN_HI, "#1C2B3C", AMBER_HI))
    v = np.clip(u, -1, 1)[..., None]
    rgb = np.where(v > 0, mid + (pos - mid) * v, mid + (neg - mid) * -v)
    img = cv2.resize(rgb.astype(np.uint8)[:, :, ::-1].transpose(1, 0, 2)[::-1], (244, 262), interpolation=cv2.INTER_CUBIC)
    png = base64.b64encode(cv2.imencode(".png", img)[1]).decode()
    x0, y0, w, h = 52, 26, 244, 244
    body = (f'<image x="{x0}" y="{y0}" width="{w}" height="{h}" preserveAspectRatio="none" '
            f'href="data:image/png;base64,{png}"/>')
    body += label(x0, y0 + h + 24, "time 0") + label(x0 + w, y0 + h + 24, "1", anchor="end")
    body += f'<text transform="translate(38 {y0 + h}) rotate(-90)" font-size="18" fill="{INK2}">position</text>'
    pr = r["profiles"]
    X0, X1, cy, amp = 348, W - 24, y0 + h / 2, 104
    px = [X0 + (X1 - X0) * (x + 1) / 2 for x in pr["x"]]
    body += f'<path d="M{X0} {f(cy)}H{X1}" stroke="{LINE}"/>'
    ex, nn = pr["exact"][2], pr["pinn"][2]
    body += line([(a, cy - amp * b) for a, b in zip(px, ex)], INK, 6, 'stroke-opacity=".3"')
    body += line([(a, cy - amp * b) for a, b in zip(px, nn)], CYAN_HI, 2.4)
    body += label(X0, y0 + h + 24, "position, at time 0.99")
    body += (f'<path d="M{X0 + 142} 36h22" stroke="{CYAN_HI}" stroke-width="3"/>' + label(X0 + 172, 42, "network")
             + f'<path d="M{X0 + 142} 62h22" stroke="{INK}" stroke-opacity=".35" stroke-width="7"/>'
             + label(X0 + 172, 68, "exact"))
    inv = next(q for q in r["inverse_summary"] if q["noise"] == 0.01)
    body += stats([(f'{100 * r["pinn"]["relative_l2"]:.2f} %', "network error"),
                   (f'{100 * r["finite_volume_1024"]["relative_l2"]:.2f} %', "classical solver error"),
                   (f'{100 * inv["pinn_error"]:.1f} %', "viscosity error, inverse")])
    return wrap(body, "Physics-informed network for the Burgers equation",
                "Left: the exact solution over time, with a steep front forming in the middle. Right: the network's "
                f'solution on top of the exact one. Relative error {100 * r["pinn"]["relative_l2"]:.2f} percent.')


def operator(r):
    e = r["examples"][0]
    x0, x1, cy = 24, W - 24, 168
    top = max(np.abs(e["start"]).max(), np.abs(e["exact"]).max())
    amp = 128 / top
    n = len(e["start"])

    def pts(k):
        v = e[k] + e[k][:1]
        return [(x0 + (x1 - x0) * i / n, cy - amp * a) for i, a in enumerate(v)]
    body = f'<path d="M{x0} {cy}H{x1}" stroke="{LINE}"/>'
    body += line(pts("start"), INK2, 1.8, 'stroke-dasharray="2 6"')
    body += line(pts("exact"), INK, 6, 'stroke-opacity=".3"') + line(pts("fno"), CYAN_HI, 2.4)
    lx = 24
    for txt, sty in (("given start", f'stroke="{INK2}" stroke-width="2.4" stroke-dasharray="2 6" stroke-linecap="round"'),
                     ("exact, at time 1", f'stroke="{INK}" stroke-opacity=".35" stroke-width="7"'),
                     ("network", f'stroke="{CYAN_HI}" stroke-width="3"')):
        body += f'<path d="M{lx} 304h22" {sty}/>' + label(lx + 30, 310, txt)
        lx += 62 + 9.2 * len(txt)
    a, b = r["models"]["fno"]["relative_error_by_grid"], r["models"]["cnn"]["relative_error_by_grid"]
    body += stats([(f'{100 * a["64"]:.1f} %', "error on training grid"), (f'{100 * a["512"]:.1f} %', "on an 8× finer grid"),
                   (f'{100 * b["512"]:.0f} %', "ordinary CNN, finer grid")])
    return wrap(body, "Fourier neural operator for the Burgers equation",
                "An unseen starting profile, the exact solution at time 1, and the network's answer on top of it.")


def flow_cost(r):
    """Accuracy against computing cost for every method (wide figure for the project README)."""
    w, h, L, R, T, B = 900, 470, 84, 30, 52, 74
    ms = [m for m in r["methods"] if "ms_per_unit" in m]
    lx = [math.log10(m["ms_per_unit"]) for m in ms]
    x0, x1 = math.floor(min(lx) * 5) / 5 - .1, math.ceil(max(lx) * 5) / 5 + .1
    y1 = math.ceil(max(m["valid_time"] for m in ms)) + .5

    def P(m):
        return (L + (w - L - R) * (math.log10(m["ms_per_unit"]) - x0) / (x1 - x0),
                h - B - (h - T - B) * m["valid_time"] / y1)
    body = ""
    for v in range(0, int(y1) + 1, 2):
        y = h - B - (h - T - B) * v / y1
        body += f'<path d="M{L} {f(y)}H{w - R}" stroke="{LINE}"/>' + label(L - 12, y + 6, v, anchor="end")
    for v in (3, 5, 10, 20, 50, 100, 200):
        if x0 <= math.log10(v) <= x1:
            x = L + (w - L - R) * (math.log10(v) - x0) / (x1 - x0)
            body += label(x, h - B + 26, v, anchor="middle")
    body += label((L + w - R) / 2, h - 18, "computing time per unit of flow time, one CPU core [ms]", INK2, 20, "middle")
    body += label(24, 34, "time until the forecast loses the flow", INK2, 20)
    cl = [m for m in ms if m["kind"] == "classical"]
    body += line([P(m) for m in cl], CYAN, 2.4)

    def mark(m, colour):
        x, y = P(m)
        e = (h - T - B) * m["standard_error"] / y1
        return (f'<path d="M{f(x)} {f(y - e)}V{f(y + e)}" stroke="{colour}" stroke-width="2"/>'
                f'<circle cx="{f(x)}" cy="{f(y)}" r="7" fill="{colour}" stroke="{BG}" stroke-width="2"/>')
    for m in cl:
        x, y = P(m)
        body += mark(m, CYAN) + label(x - 10, y - 12, f'{m["grid"]}²', INK2, 18, "end")
    for m in ms:
        x, y = P(m)
        if m["kind"] == "leith":
            body += (f'<circle cx="{f(x)}" cy="{f(y)}" r="6" fill="{BG}" stroke="{CYAN}" stroke-width="2.4"/>'
                     + label(x + 12, y + 22, f'{m["grid"]}² + Leith model', INK2, 18))
        elif m["kind"] == "learned":
            body += mark(m, AMBER_HI) + label(x + 14, y + 22, f'{m["grid"]}² + network', INK, 20)
    text = re.sub(r"<[^>]+>", " ", body)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img"><title>Forecast time against '
            f'computing cost</title><style>{font_css(text)}</style><rect width="{w}" height="{h}" rx="12" '
            f'fill="{BG}"/>{body}</svg>')


def friction(r):
    """The same command, cold and warm: what the real motor did."""
    x = r["examples"]
    q = -np.array(x["measured"])
    n, x0, y0, w, h = 180, 58, 40, W - 88, 232                               # the first 3.6 s [20 ms]
    top, low = q[:, :n].max() + .08, q[:, :n].min() - .08

    def P(k, v):
        return x0 + w * k / (n - 1), y0 + h * (top - v) / (top - low)
    body = ""
    for v in (0, .5, 1):
        y = P(0, v)[1]
        body += f'<path d="M{x0} {f(y)}H{x0 + w}" stroke="{LINE}"/>' + label(x0 - 10, y + 6, f"{v:g}", anchor="end")
    for t in (1, 2, 3):
        body += label(P(t / .02, 0)[0], y0 + h + 24, f"{t} s", anchor="middle")
    for i, colour in enumerate((CYAN_HI, AMBER_HI)):
        body += line([P(k, q[i, k]) for k in range(n)], colour, 3)
        body += f'<path d="M{W - 176} {66 + 28 * i}h22" stroke="{colour}" stroke-width="3"/>'
        body += label(W - 146, 72 + 28 * i, f'motor at {x["temperature"][i]:.0f} °C')
    body += label(24, 24, "measured angle [rad], same command twice", INK2, 18)
    m = r["tests"]["gain"]["methods"]
    old, new = min(v["all"] for k, v in m.items() if k.startswith("published")), m["network friction + torque, temperature"]["all"]
    body += stats([(f"{old:.1f} mrad", "best published model"), (f"{new:.1f} mrad", "learned, temperature"),
                   (f'{r["tests"]["gain"]["recordings"]}', "unseen recordings")])
    high, back = q.max(1), -q.min(1)
    return wrap(body, "Learned friction of a real servo motor",
                f"Measured angle of a pendulum on a servo motor for the same command at two temperatures. The cold motor "
                f"lifts it to {high[0]:.2f} rad and it swings back past zero by {back[0]:.2f} rad; the warm motor lifts it "
                f"to {high[1]:.2f} rad and it swings back by {back[1]:.2f} rad. Mean error on unseen recordings: "
                f"{old:.1f} mrad for the best published model, {new:.1f} for the learned one.")


FRICTION_ROWS = (("network without friction law, temperature", "Network without friction law"),
                 ("published M6", "Published model M6"), ("published M3", "Published model M3"),
                 ("network friction + torque", "Learned friction"), ("M3, temperature", "M3 + temperature"),
                 ("M6, temperature", "M6 + temperature"),
                 ("network friction + torque, temperature", "Learned friction + temperature"))


def friction_methods(r):
    """Error on the unseen gain: mean as a bar, the three motor outputs as points."""
    m = r["tests"]["gain"]["methods"]
    w, L, R, T, step, top = 900, 316, 70, 62, 50, 20
    h = T + step * len(FRICTION_ROWS) + 56

    def X(v):
        return L + (w - L - R) * v / top
    body = label(24, 34, "mean position error on an unseen gain [mrad]; points: the three motor outputs", INK2, 20)
    for v in range(0, top + 1, 5):
        body += f'<path d="M{f(X(v))} {T}V{h - 50}" stroke="{LINE}"/>' + label(X(v), h - 22, v, anchor="middle")
    for i, (key, name) in enumerate(FRICTION_ROWS):
        y, colour = T + step * (i + .5), AMBER if "etwork" in key else CYAN
        body += label(24, y + 7, name, INK, 20)
        body += f'<path d="M{L} {f(y - 12)}H{f(X(m[key]["all"]) - 4)}q4 0 4 4v16q0 4 -4 4H{L}Z" fill="{colour}"/>'
        body += "".join(f'<circle cx="{f(X(v))}" cy="{f(y)}" r="5" fill="{INK}" stroke="{BG}" stroke-width="2"/>'
                        for v in m[key]["by_output"])
        body += label(max(X(v) for v in (m[key]["all"], *m[key]["by_output"])) + 14, y + 7, f'{m[key]["all"]:.1f}',
                      INK, 20)
    text = re.sub(r"<[^>]+>", " ", body)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img"><title>Position error of seven '
            f'friction models</title><style>{font_css(text)}</style><rect width="{w}" height="{h}" rx="12" '
            f'fill="{BG}"/>{body}</svg>')


if __name__ == "__main__":
    (LAB / "figures").mkdir(exist_ok=True)
    for name, fn, src in (("cartpole", cartpole, "cartpole_swingup"), ("hamiltonian", hamiltonian, "hamiltonian_net"),
                          ("burgers", burgers, "burgers_pinn"), ("operator", operator, "neural_operator"),
                          ("flow_cost", flow_cost, "flow_closure"), ("friction", friction, "friction_learning"),
                          ("friction_methods", friction_methods, "friction_learning")):
        if not (LAB / "results" / f"{src}.json").exists():
            print("missing", src)
            continue
        svg = fn(load(src))
        (LAB / "figures" / f"{name}.svg").write_text(svg, encoding="utf-8")
        print(name, round(len(svg) / 1024), "KB")
