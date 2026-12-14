"""Round-trip tests for the SO-101 IK (so101_ik.py).

offline  - no robot. Random joint angles -> FK -> target -> IK -> FK again, and compare.
           Checks the IK math only (it uses the same URDF both ways).

robot    - real arm. Target xyz -> IK -> move the arm -> read the encoders -> FK, and compare
           with the target. Then it eases back to the starting pose (same flow as wrist_pose.py).
           Shows how well the servos follow the IK; for real-world accuracy, use the grid touch test.

Examples (from the project folder):
    .venv-lerobot\\Scripts\\python.exe 4_ik\\ik_test.py offline
    .venv-lerobot\\Scripts\\python.exe 4_ik\\ik_test.py robot --xyz 0.25 0.0 0.15 --dry-run
    .venv-lerobot\\Scripts\\python.exe 4_ik\\ik_test.py robot --xyz 0.25 0.0 0.10 --pitch 60

Tip: run 2_fk\\read_pose.py first to see where the tip is now, and pick a target a few cm away.
"""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from so101_ik import ARM_JOINTS, SOLVED, SO101Kinematics, combined_limits  # noqa: E402

CALIBRATION = (Path.home() / ".cache/huggingface/lerobot/calibration/robots"
               / "so_follower/so101_follower_01.json")


def fmt(q):
    return "  ".join(f"{n}={q[n]:7.2f}" for n in ARM_JOINTS)


def offline(args):
    kin = SO101Kinematics()
    limits = kin.urdf_limits_deg
    if args.calibration_limits:
        limits = combined_limits(kin, json.loads(CALIBRATION.read_text(encoding="utf-8")))
    rng = np.random.default_rng(args.seed)
    errors, pitch_errors, times, failures = [], [], [], 0
    for _ in range(args.n):
        truth = {n: rng.uniform(*limits[n]) for n in ARM_JOINTS}
        pose = kin.fk(truth)
        target, pitch = pose[:3, 3], (kin.tool_pitch_deg(pose) if args.with_pitch else None)
        # Seed = the true answer nudged by up to 20 degrees, like moving from a nearby pose.
        seed = {n: float(np.clip(truth[n] + rng.uniform(-20, 20), *limits[n])) for n in ARM_JOINTS}
        seed["wrist_roll"] = truth["wrist_roll"]
        t0 = time.perf_counter()
        q, info = kin.solve(target, seed, limits=limits, target_pitch=pitch, rng=rng)
        times.append(time.perf_counter() - t0)
        got = kin.fk(q)
        errors.append(np.linalg.norm(got[:3, 3] - target))
        if pitch is not None:
            pitch_errors.append(abs(kin.tool_pitch_deg(got) - pitch))
        failures += not info["ok"]

    e_mm = np.array(errors) * 1000
    print(f"{args.n} random reachable targets ({'position + pitch' if args.with_pitch else 'position only'}, "
          f"{'calibration' if args.calibration_limits else 'URDF'} limits)")
    print(f"  solved:          {args.n - failures}/{args.n}")
    print(f"  position error:  median {np.median(e_mm):.3f} mm, 95% {np.percentile(e_mm, 95):.3f} mm, "
          f"max {e_mm.max():.3f} mm")
    if pitch_errors:
        print(f"  pitch error:     median {np.median(pitch_errors):.3f} deg, max {max(pitch_errors):.3f} deg")
    print(f"  time per solve:  median {np.median(times) * 1000:.1f} ms, max {max(times) * 1000:.1f} ms")


def robot(args):
    from arm import Arm

    arm = Arm(port=args.port, p_gain=args.p_gain, i_gain=args.i_gain, keep_torque=args.keep_torque,
              move_time=args.move_time, settle=args.settle, correct=args.correct,
              correct_tol=args.correct_tol, correct_time=args.correct_time)
    with arm:
        start_tip = arm.tip(arm.initial)
        print("initial joints:", fmt(arm.initial))
        print(f"initial tip:    xyz = {np.round(start_tip[:3, 3], 4).tolist()} m, "
              f"pitch = {arm.kin.tool_pitch_deg(start_tip):.1f} deg")

        q, info = arm.solve(args.xyz, args.pitch, args.roll)
        print("IK joints:     ", fmt(q))
        print(f"IK error:       {info['position_error_m'] * 1000:.2f} mm, pitch {info['pitch_error_deg']:.2f} deg")
        if not info["ok"]:
            print("IK did not reach the target within the joint limits - not moving.")
            for n in SOLVED:
                lo, hi = arm.limits[n]
                if min(abs(q[n] - lo), abs(q[n] - hi)) < 0.5:
                    print(f"  {n} is at its limit ({lo:.1f}..{hi:.1f} deg)")
            return
        if args.dry_run:
            arm.initial = None  # nothing moved: no need to move back
            return

        print("-> target")
        arm.go(args.xyz, args.pitch, args.roll)
        time.sleep(args.hold)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)

    p = sub.add_parser("offline", help="IK -> FK check without the robot")
    p.add_argument("-n", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--with-pitch", action="store_true", help="also ask for the tool pitch")
    p.add_argument("--calibration-limits", action="store_true",
                   help="use the calibrated servo ranges instead of the URDF limits")

    p = sub.add_parser("robot", help="IK -> move -> encoders -> FK on the real arm")
    p.add_argument("--xyz", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"),
                   help="target tip position in metres, base frame")
    p.add_argument("--pitch", type=float, help="gripper angle below horizontal, deg (90 = straight down)")
    p.add_argument("--roll", type=float, help="wrist_roll in degrees (default: keep current)")
    p.add_argument("--port", default="COM3")
    p.add_argument("--move-time", type=float, default=3.0)
    p.add_argument("--settle", type=float, default=0.5, help="wait before reading the encoders")
    p.add_argument("--hold", type=float, default=1.0)
    p.add_argument("--correct", type=int, default=2, help="sag-correction passes (0 = off)")
    p.add_argument("--correct-tol", type=float, default=2.0, help="stop correcting below this error, mm")
    p.add_argument("--correct-time", type=float, default=0.8, help="seconds for each correction move")
    p.add_argument("--p-gain", type=int, default=24,
                   help="servo position stiffness (LeRobot uses 16; 24 tuned on this arm at 7.5 V; higher = less sag, more jitter)")
    p.add_argument("--i-gain", type=int, default=1,
                   help="servo integral gain (LeRobot uses 0; 1 tuned on this arm). Small values (1-4) slowly remove the "
                        "steady sag; too high makes the arm overshoot or oscillate")
    p.add_argument("--keep-torque", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="solve and print, do not move")

    args = parser.parse_args()
    offline(args) if args.mode == "offline" else robot(args)


if __name__ == "__main__":
    main()
