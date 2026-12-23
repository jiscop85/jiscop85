"""Runs the two public projects and stores the numbers behind the README figures in results.json.

    git clone https://github.com/jiscop85/3D-Object-Pose-Estimation
    git clone https://github.com/jiscop85/Intelligent-Drone-Telemetry-System-v2
    pip install numpy opencv-contrib-python-headless scikit-learn pandas joblib
    python profile/experiments.py --projects <folder that holds both clones>

Both experiments use synthetic data with known ground truth and fixed seeds.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
W, H, F = 1280, 720, 1000.0
MARKER = 0.05
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]])


def look_pose(rng, z, tilt_deg, x=None, y=None):
    """Marker pose in the camera frame: facing the camera, then tilted about a random in-plane axis."""
    axis_angle = rng.uniform(0, 2 * np.pi)
    axis = np.array([np.cos(axis_angle), np.sin(axis_angle), 0.0])
    r_tilt = cv2.Rodrigues(axis * np.radians(tilt_deg))[0]
    r_spin = cv2.Rodrigues(np.array([0, 0, rng.uniform(-np.pi, np.pi)]))[0]
    rot = r_tilt @ np.diag([1.0, -1.0, -1.0]) @ r_spin
    if x is None:
        x, y = rng.uniform(-0.45, 0.45) * z * W / F * 0.8, rng.uniform(-0.45, 0.45) * z * H / F * 0.7
    return rot, np.array([x, y, z])


def render(poses, ids, rng, noise=4.0):
    """Camera image of ArUco tiles at known poses: perspective warp, slight blur, sensor noise."""
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    ss = 2
    img = np.full((H * ss, W * ss), 60, np.uint8)
    px, border = 240, 40
    for (rot, t), i in zip(poses, ids):
        tile = np.full((px + 2 * border,) * 2, 235, np.uint8)
        tile[border:-border, border:-border] = np.where(cv2.aruco.generateImageMarker(dic, i, px) > 0, 235, 20)
        h, m = MARKER / 2, MARKER / 2 * (1 + 2 * border / px)
        obj = np.array([[-m, m, 0], [m, m, 0], [m, -m, 0], [-m, -m, 0]])
        proj = (K @ (rot @ obj.T + t[:, None])).T
        dst = (proj[:, :2] / proj[:, 2:] * ss + (ss - 1) / 2).astype(np.float32)
        s = px + 2 * border
        src = np.array([[-.5, -.5], [s - .5, -.5], [s - .5, s - .5], [-.5, s - .5]], np.float32)
        hom = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(tile, hom, (W * ss, H * ss), flags=cv2.INTER_AREA)
        mask = cv2.warpPerspective(np.full_like(tile, 255), hom, (W * ss, H * ss))
        img = np.where(mask > 127, warped, img)
    img = cv2.GaussianBlur(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), (3, 3), 0.6)
    img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def rot_err_deg(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def pose_experiment(repo):
    sys.path.insert(0, str(repo / "backend"))
    from src.object_pose import ObjectPoseEstimator
    est = ObjectPoseEstimator({"models": {"object_pose": {"marker_length_m": MARKER, "camera": {
        "fx": F, "fy": F, "cx": W / 2, "cy": H / 2}}}})
    rng = np.random.default_rng(7)
    rows, n = [], 500
    for k in range(n):
        z, tilt = rng.uniform(0.3, 1.0), rng.uniform(5, 60)
        rot, t = look_pose(rng, z, tilt)
        res = est.estimate(render([(rot, t)], [k % 50], rng))
        hit = [o for o in res["objects"] if o["id"] == k % 50]
        if hit:
            o = hit[0]
            rows.append((z, tilt, rot_err_deg(rot, np.array(o["rotation_matrix"])),
                         1000 * float(np.linalg.norm(np.array(o["translation"]) - t)), o["reprojection_error_px"]))
    a = np.array(rows)
    # one display scene with several tiles
    rng = np.random.default_rng(3)
    # image offset [px], distance [m], tilt [deg], tilt direction [rad], spin [rad]
    spec = [(-208, 48, 0.50, 50, 3.00, 0.45), (2, 34, 0.42, 38, 3.45, 2.0), (214, 52, 0.52, 56, 2.85, -0.9)]
    poses = []
    for u, v, z, tilt, ax, spin in spec:
        r_tilt = cv2.Rodrigues(np.array([np.cos(ax), np.sin(ax), 0]) * np.radians(tilt))[0]
        poses.append((r_tilt @ np.diag([1.0, -1, -1]) @ cv2.Rodrigues(np.array([0, 0, spin]))[0],
                      np.array([u * z / F, v * z / F, z])))
    ids = [7, 23, 42]
    res = est.estimate(render(poses, ids, rng))
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    scene = []
    for (rot, t), i in zip(poses, ids):
        o = next((o for o in res["objects"] if o["id"] == i), None)
        bits = (cv2.aruco.generateImageMarker(dic, i, 6) > 0).astype(int).tolist()
        scene.append({"id": i, "R": rot.tolist(), "t": t.tolist(), "bits": bits,
                      "R_est": o and o["rotation_matrix"], "t_est": o and o["translation"]})
    q = lambda c, p: round(float(np.percentile(a[:, c], p)), 3)
    return {"views": n, "detected": len(rows), "distance_m": [0.3, 1.0], "tilt_deg": [5, 60], "marker_m": MARKER,
            "image": [W, H], "rotation_error_deg": {"median": q(2, 50), "p95": q(2, 95)},
            "translation_error_mm": {"median": q(3, 50), "p95": q(3, 95)},
            "reprojection_error_px_median": q(4, 50), "scene": scene}


def telemetry_experiment(repo):
    pkg = repo / "drone_telemetry_system"
    for sub in ("simulator", "analytics"):
        sys.path.insert(0, str(pkg / sub))
    from anomaly_detector import AnomalyDetector
    from simulator import FlightSimulator, flatten_features, write_training_csv
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = str(Path(tmp) / "train.csv")
        n_train = write_training_csv(csv_path, 600, 3, 10, seed=1)
        det = AnomalyDetector(str(Path(tmp) / "m.joblib"))
        det.train_from_csv(csv_path)
        tp = fn = fp = tn = fp_cruise = n_cruise = 0
        for seed in range(100, 110):                       # flights the detector has never seen
            sim = FlightSimulator(anomaly_rate=0.02, seed=seed, cruise_alt_m=50, cruise_speed_mps=8)
            msgs, truth = [], []
            for m in sim.stream(300):
                msgs.append(flatten_features(m))
                truth.append(sim.last_was_anomaly)
            for i, (lab, tr) in enumerate(zip(det.score_many(msgs), truth)):
                bad = lab != "normal"
                if i >= 100 and not tr:                    # after the 10 s take-off climb
                    n_cruise += 1
                    fp_cruise += bad
                tp += bad and tr
                fn += (not bad) and tr
                fp += bad and not tr
                tn += (not bad) and not tr
        # the first test flight in full (10 Hz, 300 s) is the one drawn in the README
        sim = FlightSimulator(anomaly_rate=0.02, seed=100, cruise_alt_m=50, cruise_speed_mps=8)
        rows, truth = [], []
        for m in sim.stream(300):
            rows.append(flatten_features(m))
            truth.append(bool(sim.last_was_anomaly))
        flags = [lab != "normal" for lab in det.score_many(rows)]
    keys = ["battery_pct", "ground_speed_mps", "temp_c", "wind_speed_mps"]
    return {"train_samples": n_train, "test_samples": tp + fn + fp + tn, "faults": tp + fn, "caught": tp,
            "recall": tp / (tp + fn), "false_alarm_rate": fp / (fp + tn),
            "false_alarm_rate_after_climb": fp_cruise / n_cruise, "false_alarms": fp, "false_alarms_after_climb": fp_cruise,
            "trace": {"dt": 0.1, **{k: [round(r[k], 2) for r in rows] for k in keys},
                      "truth": [i for i, x in enumerate(truth) if x], "flag": [i for i, x in enumerate(flags) if x]}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--projects", required=True, type=Path)
    a = ap.parse_args()
    out = {"pose": pose_experiment(a.projects / "3D-Object-Pose-Estimation"),
           "telemetry": telemetry_experiment(a.projects / "Intelligent-Drone-Telemetry-System-v2")}
    (HERE / "results.json").write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    for k, v in out.items():
        print(k, {x: y for x, y in v.items() if x not in ("scene", "trace")})
    print("scene detected:", [s["R_est"] is not None for s in out["pose"]["scene"]],
          "trace faults", len(out["telemetry"]["trace"]["truth"]), "flags", len(out["telemetry"]["trace"]["flag"]))
