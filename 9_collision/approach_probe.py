"""Approach probe v2: can the arm feel your hand during a slow final approach?

Measures the collision guard's signal (guard.py v2): how far the TIP is behind its command along
the descent, minus the free-air reference taken in the first 10 mm of travel. Free air and a hand
should separate; YOU decide the threshold (LAG_MM in guard.py) from the table and the plot.

Phase 1 FREE (nothing under the gripper): at each spot, hover 4 cm above the target and go down
4 cm slowly (2 cm/s), the guard only logging. --runs times per spot (default 5).
Phase 2 CONTACT: at each spot, --contact-runs times (default 3): hold your palm flat under the
gripper, relaxed but firm like a table, press Enter. VARY THE HEIGHT between runs (about 1, 2 and
3 cm below the gripper), so a model can't learn "contact always comes at 2 cm". It goes down 5 cm
and stops at the safety limit (15 mm of lag, J2+J3 soft), recording the whole contact response.
s + Enter skips.
During every descent J2 and J3 are torque-limited (SOFT_TORQUE), so a late stop only nudges.

Joint numbers: J1 shoulder_pan, J2 shoulder_lift, J3 elbow_flex, J4 wrist_flex, J5 wrist_roll.

Output:
  - a table: per spot, the worst free-air residual vs where/when contact was felt
  - results/approach_v2_<time>.csv  (every 20 ms sample, columns named with J1..J5)
  - results/approach_v2_<time>.png  (free = grey, contact = red, dashed = threshold)

Run (from the project folder, arm folded):
    .venv-lerobot\\Scripts\\python.exe 9_collision\\approach_probe.py
    .venv-lerobot\\Scripts\\python.exe 9_collision\\approach_probe.py --runs 5 --contact-runs 0
"""

import argparse
import csv
import time
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guard  # noqa: E402  (also puts 3_wrist_pose, 4_ik, 7_grasp on the path)
from arm import Arm  # noqa: E402
from so101_ik import ARM_JOINTS  # noqa: E402

SPOTS = [  # (target tip xyz in m, gripper pitch): where handovers happen, near and far
    ((0.16, 0.00, 0.04), 90),
    ((0.22, 0.06, 0.04), 90),
    ((0.20, -0.06, 0.04), 90),
    ((0.28, 0.00, 0.05), 75),
]
HOVER = 0.04          # start this far above the target
CONTACT_EXTRA = 0.01  # contact runs aim 1 cm below the target (your palm is above it)
INF = float("inf")
SHOW = ARM_JOINTS[:4]  # J5 (wrist roll) carries nothing in a vertical descent


def descend(arm, xyz, pitch, mode, rows, run, contact_stop="safety"):
    """Hover above xyz, guarded slow descent, back up. Returns the guard result or None."""
    xyz = np.asarray(xyz, float)
    try:
        arm.go(xyz + [0, 0, HOVER], pitch, move_time=1.5, correct=1)
    except ValueError as e:
        print(f"  skip {xyz.tolist()}: {e}")
        return None
    hover_goal = dict(arm.goal)
    bottom = xyz - [0, 0, CONTACT_EXTRA] if mode == "contact" else xyz
    q, info = arm.solve(bottom, pitch)
    if not info["ok"]:
        print(f"  skip {xyz.tolist()}: target out of reach at pitch {pitch}")
        return None
    log = []
    if mode == "free":
        res = guard.descend(arm, dict(arm.goal, **q), safety_mm=INF, detect="none", log=log)
    elif contact_stop == "safety":  # record the FULL contact response; stop only at the safety limit
        res = guard.descend(arm, dict(arm.goal, **q), detect="none", log=log)
    else:
        res = guard.descend(arm, dict(arm.goal, **q), detect=contact_stop, log=log)
    for r in log:
        rows.append(dict(run=run, mode=mode, spot=str(xyz.tolist()), pitch=pitch, **r))
    time.sleep(0.3)
    arm.go_joints(hover_goal, 1.0)
    return res


def plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (matplotlib missing: no plot)")
        return
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(3, 4)
    a_res, a_lag = fig.add_subplot(gs[0, :2]), fig.add_subplot(gs[0, 2:])
    a_load = [fig.add_subplot(gs[1, k]) for k in range(4)]
    a_jlag = [fig.add_subplot(gs[2, k]) for k in range(4)]
    for (mode, run) in sorted({(r["mode"], r["run"]) for r in rows}):
        rr = [r for r in rows if r["mode"] == mode and r["run"] == run]
        x = [r["travel_mm"] for r in rr]
        style = dict(color="0.6", lw=0.8) if mode == "free" else dict(color="tab:red", lw=1.5)
        a_res.plot([r["travel_mm"] for r in rr if r["resid_mm"] is not None],
                   [r["resid_mm"] for r in rr if r["resid_mm"] is not None], **style)
        a_lag.plot(x, [r["tip_lag_mm"] for r in rr], **style)
        for k, j in enumerate(SHOW):
            a_load[k].plot(x, [r[f"dload_{guard.JOINT_ID[j]}_{j}"] for r in rr], **style)
            a_jlag[k].plot(x, [r[f"dlag_{guard.JOINT_ID[j]}_{j}"] for r in rr], **style)
    a_res.axhline(guard.LAG_MM, ls="--", color="k", lw=0.8)
    a_res.set_title("MAIN SIGNAL: tip lag minus free-air reference (mm)  -  contact = above the dashed line")
    a_res.set_xlabel("travel down (mm)")
    a_lag.axvspan(0, guard.REF_MM, color="tab:blue", alpha=0.08)
    a_lag.set_title(f"tip lag behind command along the descent (mm); blue = reference window (first {guard.REF_MM:.0f} mm)")
    a_lag.set_xlabel("travel down (mm)")
    for k, j in enumerate(SHOW):
        a_load[k].set_title(f"{guard.JOINT_LABEL[j]}: change in load (%)")
        a_jlag[k].set_title(f"{guard.JOINT_LABEL[j]}: change in joint lag (deg)")
        a_jlag[k].set_xlabel("travel down (mm)")
    fig.suptitle("Approach probe v2 (slow 2 cm/s descent, J2+J3 torque-limited): free air = grey, hand = red")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    print(f"  plot: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--runs", type=int, default=5, help="free-air descents per spot")
    parser.add_argument("--contact-runs", type=int, default=3, help="hand descents per spot (0 = none)")
    parser.add_argument("--contact-stop", default="safety", choices=("safety", "lag", "model"),
                        help="what stops a contact run: safety = only the 15 mm safety limit, so the whole "
                             "contact response is recorded (default; the Dec 12 runs were cut off at 6 mm)")
    args = parser.parse_args()

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rows, free, contact = [], [], []
    with Arm(port=args.port, verbose=False) as arm:
        print("== phase 1: FREE AIR (keep everything away from the gripper)")
        run = 0
        for xyz, pitch in SPOTS:
            for _ in range(args.runs):
                run += 1
                res = descend(arm, xyz, pitch, "free", rows, run)
                if res:
                    free.append((str(list(xyz)), res))
                    print(f"  {xyz} run {run}: reference {res['ref_mm']:.1f} mm (sd {res['ref_sd']:.2f}), "
                          f"max residual {res['max_resid_mm']:.1f} mm")
        if args.contact_runs:
            print("\n== phase 2: CONTACT (palm flat ~2 cm under the gripper, relaxed but firm)")
            for xyz, pitch in SPOTS:
                for k in range(args.contact_runs):
                    if input(f"  spot {xyz} ({k + 1}/{args.contact_runs}): hand in place? "
                             "Enter = go, s = skip: ").strip().lower() == "s":
                        continue
                    run += 1
                    res = descend(arm, xyz, pitch, "contact", rows, run, args.contact_stop)
                    if res is None:
                        continue
                    contact.append((str(list(xyz)), res))
                    if res["hit"]:
                        print(f"    felt it ({res['why']}) after {res['travel_mm']:.0f} mm, residual "
                              f"{res['resid_mm']} mm, tip z {res['tip'][2] * 100:.1f} cm")
                    else:
                        print("    reached the bottom without feeling anything (hand too low or too soft?)")
            arm.go_joints(arm.initial, 2.5)

    if rows:
        path = out / f"approach_v2_{stamp}.csv"
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"\n  samples: {path}")
        plot(rows, out / f"approach_v2_{stamp}.png")

    if free:
        print(f"\n== per spot: worst FREE residual | CONTACT: felt after (mm of travel) at residual (mm)"
              f"   [threshold now {guard.LAG_MM} mm]")
        for xyz, _ in SPOTS:
            spot = str(list(xyz))
            fr = [r["max_resid_mm"] for s, r in free if s == spot and r["max_resid_mm"] is not None]
            ct = [r for s, r in contact if s == spot]
            felt = ", ".join(f"{r['travel_mm']:.0f}@{r['resid_mm']}" if r["hit"] else "MISSED" for r in ct) or "-"
            print(f"  {spot:22s} {max(fr) if fr else float('nan'):5.1f} | {felt}")
        worst = max(r["max_resid_mm"] for _, r in free if r["max_resid_mm"] is not None)
        print(f"  worst free-air residual anywhere: {worst:.1f} mm -> a threshold of about "
              f"{max(worst * 1.5, worst + 2):.1f} mm leaves a margin against false alarms.\n"
              "  Good if every contact was felt within ~1-2 cm of travel after touching your palm.")


if __name__ == "__main__":
    main()
