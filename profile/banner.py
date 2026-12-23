"""Profile banner: a biped walking on an exact periodic orbit of the linear inverted pendulum (LIPM).

Nothing here is hand-animated. For step length S, step time T, stance half-width D and w = sqrt(g / z):
    forward  x(t) = S/2 * sinh(w (t - T/2)) / sinh(w T/2)           relative to the stance foot
    lateral  y(t) = D   * cosh(w (t - T/2)) / cosh(w T/2)           towards the midline
    capture point  xi = x + x'/w
Both solve c'' = w^2 (c - p) and repeat every step. Two-link inverse kinematics turns hip and ankle positions into
joint angles, which become CSS keyframes. The plan view under the robot shares its horizontal scale.

    python profile/banner.py        ->  profile/banner.svg
"""
import math
from pathlib import Path

import numpy as np

from style import AMBER_HI, BG, CYAN_HI, INK, INK2, LINE, f, font_css

G, ZC, S, T, D = 9.81, 0.80, 0.36, 0.70, 0.13
THIGH = SHANK = 0.40
HIP_DROP, ANKLE_H, LIFT = 0.04, 0.07, 0.07          # hip below CoM, ankle above sole, swing height [m]
W = math.sqrt(G / ZC)
SLOW = 2.0                                          # playback: half real time
N = 28                                              # keyframes per stride (two steps)
PX = 192                                            # pixels per metre, side and plan view
VW, VH = 1280, 500
CX, GROUND, PLAN = 930, 352, 432                    # robot column, ground line, plan-view centre line


def com(t):
    """CoM relative to the stance foot (forward, distance from the foot line, forward velocity), 0 <= t <= T."""
    u = W * (t - T / 2)
    x = S / 2 * math.sinh(u) / math.sinh(W * T / 2)
    v = S / 2 * W * math.cosh(u) / math.sinh(W * T / 2)
    return x, D * math.cosh(u) / math.cosh(W * T / 2), v


def leg_ik(dx, dz):
    """Hip and knee angles [deg, SVG sense] reaching an ankle at (dx forward, dz below) the hip; knee bends forward."""
    r = math.hypot(dx, dz)
    if r > THIGH + SHANK:
        raise ValueError("ankle out of reach")
    inner = math.acos((THIGH ** 2 + r ** 2 - SHANK ** 2) / (2 * THIGH * r))
    knee = math.pi - math.acos((THIGH ** 2 + SHANK ** 2 - r ** 2) / (2 * THIGH * SHANK))
    hip = math.atan2(dx, dz) + inner
    return -math.degrees(hip), math.degrees(knee)


def stride():
    """One stride sampled at N + 1 instants, positions relative to a camera moving at the mean speed S / T."""
    out = []
    for k in range(N + 1):
        t = 2 * T * k / N
        step = min(int(t / T + 1e-9), 1)
        tau = t - step * T
        x, y, v = com(tau)
        foot = S / 2 - S * tau / T                  # stance foot drifts back under the camera
        body = foot + x
        s = tau / T
        swing_x = foot - S + 2 * S * (s - math.sin(2 * math.pi * s) / (2 * math.pi))
        swing_z = LIFT * (1 - math.cos(2 * math.pi * s)) / 2
        feet = {"A": (foot, 0.0), "B": (swing_x, swing_z)}
        if step:
            feet = {"A": feet["B"], "B": feet["A"]}
        hip_z = ZC - HIP_DROP
        ang = {leg: leg_ik(p[0] - body, hip_z - ANKLE_H - p[1]) for leg, p in feet.items()}
        side = -1 if step == 0 else 1               # A = right foot (nearer the viewer), y points left
        out.append({"body": body, "y": side * (D - y), "zmp": foot, "zmp_y": side * D, "xi": foot + x + v / W,
                    "ang": ang, "step": step, "phase": k / N})
    return out


def keyframes(name, values):
    return f"@keyframes {name}{{" + "".join(
        f"{f(100 * k / (len(values) - 1))}%{{transform:{v}}}" for k, v in enumerate(values)) + "}"


def seg(length, r0, r1):
    """Tapered limb from the origin down to (0, length), radii r0 -> r1."""
    a = math.asin((r0 - r1) / length)
    c, s = math.cos(a), math.sin(a)
    return (f"M{f(r0 * c)} {f(r0 * s)}L{f(r1 * c)} {f(length + r1 * s)}A{f(r1)} {f(r1)} 0 0 1 {f(-r1 * c)} "
            f"{f(length + r1 * s)}L{f(-r0 * c)} {f(r0 * s)}A{f(r0)} {f(r0)} 0 0 1 {f(r0 * c)} {f(r0 * s)}Z")


def leg(tag, near):
    fill, edge, joint = ("#C9D6E2", "#F4F8FB", BG) if near else ("#4A6078", "#5F7892", "#22364B")
    lt, ls, ah = THIGH * PX, SHANK * PX, ANKLE_H * PX
    st = f'fill="{fill}" stroke="{edge}" stroke-width="1"'
    foot = f"M-12 -3Q-15 {f(ah)} -15 {f(ah)}L29 {f(ah)}Q30 {f(ah - 7)} 21 {f(ah - 9)}L8 -6Z"
    return (f'<g class="t{tag}"><path d="{seg(lt, 15, 10.5)}" {st}/>'
            f'<g class="k{tag}"><path d="{seg(ls, 11, 7)}" {st}/>'
            f'<g class="f{tag}"><path d="{foot}" {st} stroke-linejoin="round"/></g>'
            f'<circle r="5" cy="{f(ls)}" fill="{joint}"/></g>'
            f'<circle r="6" cy="{f(lt)}" fill="{joint}"/></g>')


def arm(tag, near):
    fill, edge, joint = ("#C9D6E2", "#F4F8FB", BG) if near else ("#4A6078", "#5F7892", "#22364B")
    st = f'fill="{fill}" stroke="{edge}" stroke-width="1"'
    return (f'<g class="a{tag}"><path d="{seg(54, 10.5, 8)}" {st}/><g transform="translate(0 54) rotate(-38)">'
            f'<path d="{seg(46, 8, 6)}" {st}/><path d="M-6 48h12v9a6 6 0 0 1-12 0z" {st}/></g>'
            f'<circle r="4" cy="54" fill="{joint}"/></g>')


def build():
    fr = stride()
    dur = 2 * T * SLOW
    css, lt, ls = [], THIGH * PX, SHANK * PX
    hip_y = GROUND - (ZC - HIP_DROP) * PX
    css.append(keyframes("body", [f"translate({f(CX + r['body'] * PX)}px,{f(hip_y)}px)" for r in fr]))
    for tag in "AB":
        css.append(keyframes(f"t{tag}", [f"rotate({f(r['ang'][tag][0])}deg)" for r in fr]))
        css.append(keyframes(f"k{tag}", [f"translateY({f(lt)}px) rotate({f(r['ang'][tag][1])}deg)" for r in fr]))
        css.append(keyframes(f"f{tag}", [f"translateY({f(ls)}px) rotate({f(-sum(r['ang'][tag]))}deg)" for r in fr]))
        sign = 1 if tag == "A" else -1               # arm swings against the leg of the same side
        css.append(keyframes(f"a{tag}", [
            f"rotate({f(3 + sign * 20 * math.cos(2 * math.pi * r['phase']))}deg)" for r in fr]))
    css.append(keyframes("xi", [f"translate({f(CX + r['xi'] * PX)}px,{GROUND}px)" for r in fr]))
    css.append(keyframes("top", [f"translate({f(CX + r['body'] * PX)}px,{f(PLAN - r['y'] * PX)}px)" for r in fr]))
    # pendulum rod from ZMP to CoM, one element per stance leg
    for i, tag in enumerate("AB"):
        vals = []
        for r in fr:
            p = r["ang"] and (S / 2 - S * ((r["phase"] * 2 - i)))     # foot of this stance phase
            dx, dz = r["body"] - p, ZC
            vals.append(f"translate({f(CX + p * PX)}px,{GROUND}px) rotate({f(math.degrees(math.atan2(dx, dz)))}deg) "
                        f"scaleY({f(math.hypot(dx, dz))})")
        css.append(keyframes(f"r{tag}", vals))
    css.append("@keyframes oA{0%,49.9%{opacity:1}50%,100%{opacity:0}}@keyframes oB{0%,49.9%{opacity:0}50%,100%{opacity:1}}")
    css.append(f"@keyframes go{{to{{transform:translateX({f(-2 * S * PX)}px)}}}}")
    names = ["body", "xi", "top"] + [a + b for a in "tkfa" for b in "AB"]
    q = N // 8                                       # still pose for reduced motion
    anim = f"{f(dur)}s linear infinite"
    css.append("".join(f".{n}{{animation:{n} {anim}}}" for n in names))
    css.append(f".go{{animation:go {anim}}}.rA{{animation:rA {anim},oA {f(dur)}s step-end infinite}}"
               f".rB{{opacity:0;animation:rB {anim},oB {f(dur)}s step-end infinite}}")
    css.append(f"@media (prefers-reduced-motion:reduce){{*{{animation-play-state:paused!important;"
               f"animation-delay:{f(-dur * q / N)}s!important}}}}")

    stride_px, step_px = 2 * S * PX, S * PX
    # ---- world that scrolls: footprints, ZMP targets, CoM path in plan view
    n_rep = int(VW / stride_px) + 4
    x_origin = CX + S / 2 * PX                       # stance foot A at phase 0
    curve = []
    for i in range(2 * n_rep):
        side = -1 if i % 2 == 0 else 1
        for j in range(12):
            x, y, _ = com(T * j / 12)
            curve.append((i * step_px + x * PX, -side * (D - y) * PX))
    left = -math.ceil((x_origin + 40) / stride_px) * stride_px
    d_curve = "M" + "L".join(f"{f(x_origin + left + x)} {f(PLAN + y)}" for x, y in curve)
    prints_solid, prints_open = [], []
    for i in range(2 * n_rep):
        side = -1 if i % 2 == 0 else 1
        x, y = x_origin + left + i * step_px, PLAN - side * D * PX
        rect = f'<rect x="{f(x - 15)}" y="{f(y - 8.5)}" width="44" height="17" rx="7"/>'
        prints_solid.append(rect + f'<circle cx="{f(x)}" cy="{f(y)}" r="3.6" fill="{AMBER_HI}" stroke="none"/>')
        prints_open.append(rect + f'<circle cx="{f(x)}" cy="{f(y)}" r="3.6" fill="{BG}" stroke="{AMBER_HI}" '
                                  'stroke-width="1.4"/>')
    ticks = "".join(f"M{f(x_origin + left + i * PX * 0.09)} {GROUND}v{8 if i % 4 == 0 else 4}"
                    for i in range(int((n_rep * stride_px) / (PX * 0.09))))
    torso = ("M-23 -8Q-27 -70 -17 -112Q-13 -124 0 -125L13 -125Q25 -122 26 -108L20 -58Q18 -30 17 -8Z")
    head = "M-15 -170Q-15 -184 0 -185L6 -185Q21 -183 21 -167L20 -150Q18 -140 7 -139L-4 -139Q-15 -141 -15 -152Z"
    robot = (
        '<g class="body">'
        f'<g transform="translate(0 -108)">{arm("B", False)}</g>{leg("B", False)}'
        f'<path d="M-7 -142h14v20h-14z" fill="#4A6078"/>'
        f'<path d="{head}" fill="#C9D6E2" stroke="#F4F8FB" stroke-width="1"/>'
        f'<path d="M6 -174L20 -173Q22 -165 21 -158L5 -158Q0 -166 6 -174Z" fill="{BG}"/>'
        f'<path d="M10 -166h9" stroke="{CYAN_HI}" stroke-width="3" stroke-linecap="round"/>'
        f'<path d="{torso}" fill="#C9D6E2" stroke="#F4F8FB" stroke-width="1"/>'
        f'<path d="M-20 -46Q0 -38 19 -47" fill="none" stroke="#7D93A9" stroke-width="1.6"/>'
        f'<path d="M4 -96L21 -100M3 -84L20 -87" stroke="#7D93A9" stroke-width="1.6" fill="none"/>'
        f'<path d="M-21 -14Q0 -20 18 -14Q21 8 8 15L-10 15Q-24 8 -21 -14Z" fill="#8CA2B8" stroke="#F4F8FB" '
        f'stroke-width="1"/>{leg("A", True)}'
        f'<g transform="translate(-1 -108)">{arm("A", True)}</g></g>')
    com_mark = (f'<g class="body"><g transform="translate(0 {f(-HIP_DROP * PX)})"><circle r="9" fill="{BG}" '
                f'stroke="{CYAN_HI}" stroke-width="2"/><path d="M0 -9A9 9 0 0 1 9 0H0ZM0 9A9 9 0 0 1 -9 0H0Z" '
                f'fill="{CYAN_HI}"/></g></g>')
    rods = "".join(f'<path class="r{t}" d="M0 0V{-PX}" stroke="{CYAN_HI}" stroke-width="2" '
                   'vector-effect="non-scaling-stroke" stroke-dasharray="1 0" fill="none"/>' for t in "AB")
    name, role = "Arash Javadifar", "Robotics & Physical AI"
    l1, l2 = "AI and machine learning engineer working on", "AI for physics and autonomous systems"
    lab = ["Centre of mass", "ZMP", "Capture point"]
    css_font = font_css(name + role + l1 + l2 + "".join(lab))
    gx = 72
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {VW} {VH}" role="img" aria-labelledby="t d">
<title id="t">Arash Javadifar, Robotics and Physical AI</title>
<desc id="d">A simulated humanoid robot walks to the right. Below it, a plan view shows its footprints, the zero moment point under each foot and the swaying path of its centre of mass.</desc>
<style>{css_font}{"".join(css)}</style>
<defs><clipPath id="c"><rect width="{VW}" height="{VH}" rx="14"/></clipPath>
<clipPath id="p"><rect width="{CX}" height="{VH}"/></clipPath><clipPath id="n"><rect x="{CX}" width="{VW - CX}" height="{VH}"/></clipPath></defs>
<g clip-path="url(#c)"><rect width="{VW}" height="{VH}" fill="{BG}"/>
<path d="M0 {GROUND}H{VW}" stroke="{INK2}" stroke-width="1.5"/>
<g class="go"><path d="{ticks}" stroke="{INK2}" stroke-width="1.2"/></g>
<path d="M0 {PLAN}H{VW}" stroke="{LINE}" stroke-width="1"/>
<g clip-path="url(#p)"><g class="go"><g fill="#2A415A" stroke="#4A6078" stroke-width="1.2">{"".join(prints_solid)}</g><path d="{d_curve}" fill="none" stroke="{CYAN_HI}" stroke-width="2.6"/></g></g>
<g clip-path="url(#n)"><g class="go"><g fill="none" stroke="#4A6078" stroke-width="1.2">{"".join(prints_open)}</g><path d="{d_curve}" fill="none" stroke="{CYAN_HI}" stroke-width="1.6" stroke-dasharray="3 5"/></g></g>
{robot}{rods}
<g class="xi"><path d="M0 -8L8 0L0 8L-8 0Z" fill="{BG}" stroke="{AMBER_HI}" stroke-width="2.4"/></g>
{com_mark}<g class="top"><circle r="6.5" fill="{CYAN_HI}" stroke="{BG}" stroke-width="2"/></g>
<text x="{gx}" y="134" font-size="86" style="font-weight:600" fill="{INK}" letter-spacing="-.8">{name}</text>
<text x="{gx}" y="186" font-size="38" fill="{CYAN_HI}">{role.replace("&", "&amp;")}</text>
<text x="{gx}" y="240" font-size="25" fill="{INK2}">{l1}</text><text x="{gx}" y="272" font-size="25" fill="{INK2}">{l2}</text>
<g font-size="20" fill="{INK2}"><circle cx="1098" cy="66" r="7" fill="{CYAN_HI}"/><text x="1116" y="73">{lab[0]}</text>
<circle cx="1098" cy="96" r="5" fill="{AMBER_HI}"/><text x="1116" y="103">{lab[1]}</text>
<path d="M1098 118l8 8l-8 8l-8 -8z" fill="none" stroke="{AMBER_HI}" stroke-width="2.2"/><text x="1116" y="133">{lab[2]}</text></g>
</g></svg>'''
    return svg, fr


def check(fr):
    """The drawn motion must satisfy the model: finite-difference c'' = w^2 (c - p) and a closed stride."""
    h, worst = 1e-4, 0.0
    for t in np.linspace(h, T - h, 50):
        for i in (0, 1):
            acc = (com(t + h)[i] - 2 * com(t)[i] + com(t - h)[i]) / h ** 2
            worst = max(worst, abs(acc - W ** 2 * com(t)[i]))
    assert worst < 1e-4, worst
    for key in ("body", "y", "xi"):
        assert abs(fr[0][key] - fr[-1][key]) < 1e-9, key
    return worst


if __name__ == "__main__":
    svg, frames = build()
    print("equation residual [m/s^2]:", check(frames))
    out = Path(__file__).with_name("banner.svg")
    out.write_text(svg, encoding="utf-8")
    print(out.name, round(len(svg) / 1024), "KB")
