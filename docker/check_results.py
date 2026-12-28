"""Independent check of the ENM-MCL trajectories against Table I of the paper.

Numpy only (no evo, no upstream code). Ground truth comes from the json files.
Usage: check_results.py <data dir> <results/ipblab/loc_test> [run log]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

PAPER = {1: (1.96, 0.41), 2: (4.18, 0.60), 3: (3.05, 0.74), 4: (5.82, 0.97), 5: (2.40, 0.54)}
START, SUCCESS_CM, RUNS = 20.0, 30.0, 5
CRITERIA = """Criteria (written before the first run), for every sequence:
  success     5 of 5 runs with a location RMSE of at most 30 cm (limit of eval_localization.py)
  location    mean RMSE within max(10 %, 0.3 cm) of Table I
  yaw         mean RMSE within max(10 %, 0.05 deg) of Table I
  evaluators  both means within 0.02 of those of eval_localization.py
Only t >= 20 s and frames in which the robot moved; no alignment."""


def errors(est, stamps, poses):
    """Position (cm) and yaw (deg) error of each estimate at the nearest GT stamp."""
    idx = np.abs(stamps[None, :] - est[:, :1]).argmin(axis=1)
    keep = np.abs(stamps[idx] - est[:, 0]) <= 0.01
    est, truth = est[keep], poses[idx[keep]]
    yaw = 2 * np.arctan2(est[:, 6], est[:, 7])
    diff = yaw - truth[:, 2]
    dyaw = np.degrees(np.abs(np.arctan2(np.sin(diff), np.cos(diff))))
    return est[:, 0], 100 * np.hypot(*(est[:, 1:3] - truth[:, :2]).T), dyaw


def rms(values):
    """Root mean square."""
    return float(np.sqrt(np.mean(np.square(values))))


def main():
    """Print per-run and per-sequence values and one RESULT line."""
    data, results = Path(sys.argv[1]), Path(sys.argv[2])
    print(CRITERIA)
    log = Path(sys.argv[3]).read_text(encoding="utf-8") if len(sys.argv) > 3 else ""
    conv = [float(v) for v in re.findall(r"finished after ([\d.]+)s", log)]
    if len(conv) != RUNS * len(PAPER):
        conv = []
    summary = (results / "average_results.txt").read_text(encoding="utf-8")
    upstream = re.findall(r"ENM_avg\s+([\d.]+) ± [\d.]+ / ([\d.]+) ±", summary)
    passed = len(upstream) == len(PAPER)
    for seq, paper in PAPER.items():
        with open(data / f"ipblab/loc_test/test{seq}/seq_{seq}.json", encoding="utf-8") as handle:
            scans = json.load(handle)["scans"]
        stamps = np.array([s["timestamp"] for s in scans])
        poses = np.array([s["pose_gt"] for s in scans])
        rows = []
        for run in range(1, RUNS + 1):
            path = results / f"test{seq}/ENM{run}.txt"
            if not path.exists():
                print(f"seq {seq} run {run}: MISSING")
                continue
            est = np.loadtxt(path)
            stamp, loc, yaw = errors(est, stamps, poses)
            late = stamp >= START
            row = [rms(loc[late]), rms(yaw[late]), loc[late].max()]
            text = f"seq {seq} run {run}: {row[0]:6.2f} cm {row[1]:5.2f} deg max {row[2]:6.1f} cm" \
                   f" | {late.sum()} of {len(scans)} frames used"
            if conv:
                since = conv[(seq - 1) * RUNS + run - 1] + stamps[0]
                after = stamp >= since
                text += f" | converged {since - stamps[0]:5.2f} s, from there {rms(loc[after]):6.2f} cm" \
                        f" {rms(yaw[after]):5.2f} deg"
            print(text)
            rows.append(row)
        good = np.array([r for r in rows if r[0] <= SUCCESS_CM])
        if len(good) == 0:
            print(f"SEQ {seq}: no successful run")
            passed = False
            continue
        loc, yaw = good[:, 0].mean(), good[:, 1].mean()
        checks = {
            "success": len(good) == RUNS,
            "location": abs(loc - paper[0]) <= max(0.1 * paper[0], 0.3),
            "yaw": abs(yaw - paper[1]) <= max(0.1 * paper[1], 0.05),
            "evaluators": len(upstream) == len(PAPER)
            and abs(loc - float(upstream[seq - 1][0])) <= 0.02
            and abs(yaw - float(upstream[seq - 1][1])) <= 0.02,
        }
        failed = [name for name, ok in checks.items() if not ok]
        passed = passed and not failed
        print(f"SEQ {seq}: {loc:.2f} ± {good[:, 0].std():.2f} cm / {yaw:.2f} ± {good[:, 1].std():.2f} deg,"
              f" success {len(good)}/{RUNS} | paper {paper[0]:.2f} / {paper[1]:.2f}"
              f" | {'ok' if not failed else 'OUTSIDE: ' + ', '.join(failed)}")
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
