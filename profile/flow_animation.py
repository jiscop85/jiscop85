"""Animated comparison of the true flow, the coarse solver and the coarse solver with its learned correction.

    python profile/flow_animation.py --folder flow_data      (made by ai-for-physics/flow_closure.py data)

Same start for all three. The coarse solver takes 8 steps per correction interval here instead of 7, so that a frame
falls between two corrections; this does not change when it loses the flow.
"""
import argparse
import io
import sys
from pathlib import Path

import cv2
import jax
import jax.numpy as jnp
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ai-for-physics"))
from flow_closure import N_TRAIN, SPAN, correct, load_net  # noqa: E402
from style import AMBER_HI, BG, CYAN_HI, INK, INK2  # noqa: E402

from aiphys.flow2d import advance, correlation, record, resample  # noqa: E402

SIZE, GAP, TOP, BOTTOM, FRAMES = 312, 12, 46, 50, 101


def font(weight, size):
    t = TTFont(HERE / "fonts" / f"barlow-semi-condensed-latin-{weight}-normal.woff2")
    t.flavor = None
    buf = io.BytesIO()
    t.save(buf)
    buf.seek(0)
    return ImageFont.truetype(buf, size)


def colour(w):
    neg, mid, pos = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float) for c in (CYAN_HI, "#16242F", AMBER_HI))
    v = np.clip(cv2.resize(np.asarray(w), (SIZE, SIZE), interpolation=cv2.INTER_CUBIC) / 11, -1, 1)[..., None]
    return np.where(v > 0, mid + (pos - mid) * v, mid + (neg - mid) * -v).astype(np.uint8).transpose(1, 0, 2)[::-1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, required=True)
    ap.add_argument("--flow", type=int, default=4)
    a = ap.parse_args()
    start = jnp.asarray(np.load(a.folder / f"flow_{N_TRAIN + a.flow:03d}.npz")["start"])
    net = load_net(64)[0]
    half = SPAN / 2
    true = record(start, 256, FRAMES, 16, half / 16, keep_n=64)[1]
    coarse = record(resample(start, 256, 64), 64, FRAMES, 4, half / 4)[1]
    w, learned = resample(start, 256, 64), []
    go, fix = jax.jit(lambda z: advance(z, 64, 4, half / 4)), jax.jit(lambda z: correct(net, z, 64))
    for i in range(FRAMES):
        learned.append(w)
        w = go(w)
        w = fix(w) if i % 2 else w
    learned = jnp.stack(learned)
    match = [None, np.asarray(correlation(true, coarse, 64)), np.asarray(correlation(true, learned, 64))]
    print("first frame below 90 %:", [int(np.argmax(m < 0.9)) * half for m in match[1:]])
    big, small = font(600, 27), font(500, 23)
    W, H = 3 * SIZE + 2 * GAP + 40, TOP + SIZE + BOTTOM
    images = []
    for i in range(FRAMES):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        panels = (true, "True flow"), (coarse, "Coarse solver"), (learned, "Coarse solver + network")
        for j, (z, name) in enumerate(panels):
            x = 20 + j * (SIZE + GAP)
            im.paste(Image.fromarray(colour(jnp.fft.irfft2(z[i], (64, 64)))), (x, TOP))
            d.text((x, 8), name, INK if j != 1 else INK2, small)
            if j:
                d.text((x, TOP + SIZE + 9), f"{100 * max(match[j][i], 0):.0f} %", INK, big)
                d.text((x + 66, TOP + SIZE + 12), "match", INK2, small)
            else:
                d.text((x, TOP + SIZE + 12), f"time {i * half:.1f}", INK2, small)
        images.append(im)
    out = HERE.parent / "ai-for-physics" / "figures" / "flow.webp"
    images[0].save(out, save_all=True, append_images=images[1:], duration=[70] * (FRAMES - 1) + [1500],
                   loop=0, quality=62, method=4)
    print(out.name, round(out.stat().st_size / 1e6, 2), "MB")
