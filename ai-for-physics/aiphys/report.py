"""Command line, timing and result files shared by the experiments."""
import argparse
import json
import time
from pathlib import Path

import jax
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="short smoke run; results are not written")
    return ap.parse_args()


def rel_l2(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def timed(fn):
    t = time.perf_counter()
    out = jax.block_until_ready(fn())
    return out, round(time.perf_counter() - t, 4)


def save(name, data, a):
    if a.quick:
        print("quick run finished, nothing written")
        return
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print("wrote", f"results/{name}.json")
