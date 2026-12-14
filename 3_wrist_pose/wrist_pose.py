"""Move the SO-101 joints into a test pose, then back to where they started.

Flow:
    1. read the current joint angles  -> this is the "initial pose"
    2. ease into the pose             (all joints with an offset move together)
    3. hold it for a moment
    4. ease back to the initial pose

The pose is given as offsets from the initial pose. By default only the wrist and gripper move;
--pan, --lift and --elbow add the shoulder / elbow (default 0 = stay put). A joint with offset 0
is held exactly where it started. Every target is clamped inside the calibrated range of
~/.cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower_01.json.

Usage (from the project folder):
    .venv-lerobot\\Scripts\\python.exe 3_wrist_pose\\wrist_pose.py --dry-run     # print only
    .venv-lerobot\\Scripts\\python.exe 3_wrist_pose\\wrist_pose.py               # move
    .venv-lerobot\\Scripts\\python.exe 3_wrist_pose\\wrist_pose.py --flex 20 --roll -60 --gripper 40
    .venv-lerobot\\Scripts\\python.exe 3_wrist_pose\\wrist_pose.py --pan 5 --lift 20 --elbow -5   # whole arm

Ctrl+C at any point eases the arm back to the initial pose.
"""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import serial
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_fk"))
from read_pose import read_register  # noqa: E402

ROBOT_ID = "so101_follower_01"
MIN_SUPPLY_V = 6.0  # below this the shoulder cannot lift the arm (it stalled at 4.5 V)
CALIBRATION_DIR = Path.home() / ".cache/huggingface/lerobot/calibration/robots/so_follower"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
RATE_HZ = 50
MARGIN_DEG = 3.0  # stay this far inside the calibrated limits
MARGIN_GRIPPER = 3.0  # gripper is 0..100, same idea


def check_supply_voltage(port, min_volts=MIN_SUPPLY_V):
    """Read every servo's supply voltage before torque goes on; stop if it is unsafe to move.

    Too low: the servos are too weak to lift the arm and stall (buzzing, gears straining).
    Too high: above the lowest Max_Voltage_Limit any servo is set to, that servo shuts itself off.
    """
    volts, max_allowed = {}, {}
    with serial.Serial(port, 1_000_000, timeout=0.2) as bus:
        time.sleep(0.1)
        for motor_id in range(1, 7):
            volts[motor_id] = read_register(bus, motor_id, 62, 1) / 10  # Present_Voltage, 0.1 V
            max_allowed[motor_id] = read_register(bus, motor_id, 14, 1) / 10  # Max_Voltage_Limit
    low, high = min(volts.values()), min(max_allowed.values())
    print(f"supply: {low:.1f}-{max(volts.values()):.1f} V (allowed {min_volts:.1f}-{high:.1f} V)")
    if low < min_volts:
        raise SystemExit(f"Supply too low ({low:.1f} V < {min_volts:.1f} V): the servos would stall. "
                         "Raise the converter output before moving.")
    if max(volts.values()) > high:
        raise SystemExit(f"Supply too high ({max(volts.values()):.1f} V): servo(s) "
                         f"{[i for i, m in max_allowed.items() if m == high]} allow at most {high:.1f} V.")


def joint_limits(calibration):
    """Limits in the units LeRobot uses: degrees around the range middle, gripper 0..100."""
    limits = {}
    for name in JOINTS:
        if name == "gripper":
            limits[name] = (MARGIN_GRIPPER, 100 - MARGIN_GRIPPER)
            continue
        joint = calibration[name]
        half = (joint["range_max"] - joint["range_min"]) / 2 * 360 / 4095
        limits[name] = (-half + MARGIN_DEG, half - MARGIN_DEG)
    return limits


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def read_pose(robot):
    obs = robot.get_observation()
    return {name: float(obs[f"{name}.pos"]) for name in JOINTS}


def send_pose(robot, pose):
    robot.send_action({f"{name}.pos": value for name, value in pose.items()})


def move(robot, start, goal, duration):
    """Smooth (cosine-eased) joint-space move from start to goal over `duration` seconds."""
    steps = max(1, int(duration * RATE_HZ))
    t0 = time.perf_counter()
    for i in range(1, steps + 1):
        s = 0.5 - 0.5 * math.cos(math.pi * i / steps)  # 0 -> 1, zero speed at both ends
        send_pose(robot, {n: start[n] + (goal[n] - start[n]) * s for n in JOINTS})
        time.sleep(max(0.0, t0 + i / RATE_HZ - time.perf_counter()))


def fmt(pose):
    return "  ".join(f"{n}={pose[n]:7.2f}" for n in JOINTS)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--pan", type=float, default=0.0, help="shoulder_pan offset, degrees")
    parser.add_argument("--lift", type=float, default=0.0, help="shoulder_lift offset, degrees")
    parser.add_argument("--elbow", type=float, default=0.0, help="elbow_flex offset, degrees")
    parser.add_argument("--flex", type=float, default=-30.0, help="wrist_flex offset, degrees")
    parser.add_argument("--roll", type=float, default=90.0, help="wrist_roll offset, degrees")
    parser.add_argument("--gripper", type=float, default=30.0, help="gripper offset, 0..100 scale")
    parser.add_argument("--move-time", type=float, default=2.0, help="seconds for each move")
    parser.add_argument("--hold", type=float, default=1.5, help="seconds to hold the pose")
    parser.add_argument("--repeat", type=int, default=1, help="how many times to do pose -> back")
    parser.add_argument("--keep-torque", action="store_true",
                        help="leave the motors powered at the end (otherwise they go limp)")
    parser.add_argument("--dry-run", action="store_true", help="read and print the plan, do not move")
    args = parser.parse_args()

    calibration = json.loads((CALIBRATION_DIR / f"{ROBOT_ID}.json").read_text(encoding="utf-8"))
    limits = joint_limits(calibration)
    check_supply_voltage(args.port)

    robot = SO101Follower(SO101FollowerConfig(
        port=args.port,
        id=ROBOT_ID,
        calibration_dir=CALIBRATION_DIR,
        use_degrees=True,
        disable_torque_on_disconnect=not args.keep_torque,
    ))
    # calibrate=False: if the servos disagree with the saved file, stop instead of recalibrating.
    robot.connect(calibrate=False)
    if not robot.is_calibrated:
        robot.disconnect()
        raise SystemExit("Servo calibration differs from the saved file - run lerobot-calibrate first.")

    initial = None
    try:
        initial = read_pose(robot)
        send_pose(robot, initial)  # make the goal = where it already is, so nothing jumps

        offsets = {
            "shoulder_pan": args.pan, "shoulder_lift": args.lift, "elbow_flex": args.elbow,
            "wrist_flex": args.flex, "wrist_roll": args.roll, "gripper": args.gripper,
        }
        target = {n: clamp(initial[n] + offsets[n], *limits[n]) if offsets[n] else initial[n] for n in JOINTS}

        print("initial:", fmt(initial))
        print("target :", fmt(target))
        for name in JOINTS:
            asked = initial[name] + offsets[name]
            if offsets[name] and abs(asked - target[name]) > 1e-6:
                print(f"  note: {name} clamped from {asked:.1f} to {target[name]:.1f} (limits {limits[name][0]:.1f}..{limits[name][1]:.1f})")
        if args.dry_run:
            return

        for k in range(args.repeat):
            print(f"[{k + 1}/{args.repeat}] -> target pose")
            move(robot, initial, target, args.move_time)
            time.sleep(args.hold)
            print(f"[{k + 1}/{args.repeat}] -> initial pose")
            move(robot, target, initial, args.move_time)
            time.sleep(0.3)

        final = read_pose(robot)
        print("final  :", fmt(final))
        err = {n: final[n] - initial[n] for n in JOINTS}
        print("error  :", fmt(err))

    except KeyboardInterrupt:
        if initial is not None:
            print("\nInterrupted - easing back to the initial pose")
            move(robot, read_pose(robot), initial, args.move_time)
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
