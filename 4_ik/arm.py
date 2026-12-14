"""The real SO-101 driven by Cartesian targets: IK + smooth moves + sag correction.

Shared by ik_test.py (one target) and grid_test.py (many targets, jogging).

    with Arm(port="COM3") as arm:       # checks the supply voltage, connects, holds the pose
        arm.go([0.25, 0.0, 0.15], pitch=60)
        arm.jog([0, 0, -0.001])          # 1 mm down, no correction (fast)
    # on exit (also on Ctrl+C) it eases back to the pose it started in
"""

import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "3_wrist_pose"))
from so101_ik import ARM_JOINTS, SOLVED, SO101Kinematics, combined_limits  # noqa: E402
from wrist_pose import CALIBRATION_DIR, ROBOT_ID, check_supply_voltage, move, read_pose, send_pose  # noqa: E402

CALIBRATION = CALIBRATION_DIR / f"{ROBOT_ID}.json"
P_GAIN, I_GAIN = 24, 1  # tuned on this arm at 7.5 V (2.4 mm after correction)


def fmt(q):
    return "  ".join(f"{n}={q[n]:7.2f}" for n in ARM_JOINTS)


class Arm:
    def __init__(self, port="COM3", p_gain=P_GAIN, i_gain=I_GAIN, keep_torque=False,
                 move_time=3.0, settle=0.5, correct=2, correct_tol=2.0, correct_time=0.8, verbose=True,
                 offsets=None):
        self.port, self.p_gain, self.i_gain, self.keep_torque = port, p_gain, i_gain, keep_torque
        self.move_time, self.settle = move_time, settle
        self.correct, self.correct_tol, self.correct_time = correct, correct_tol / 1000, correct_time
        self.verbose = verbose
        self.kin = SO101Kinematics(offsets=offsets)  # None = joint_offsets.json
        self.limits = combined_limits(self.kin, json.loads(CALIBRATION.read_text(encoding="utf-8")))
        self.bot = self.initial = self.goal = None

    # ---------- connection ----------
    def __enter__(self):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        check_supply_voltage(self.port)
        self.bot = SO101Follower(SO101FollowerConfig(
            port=self.port, id=ROBOT_ID, calibration_dir=CALIBRATION_DIR, use_degrees=True,
            disable_torque_on_disconnect=not self.keep_torque,
            position_p_coefficient=self.p_gain, position_i_coefficient=self.i_gain,
        ))
        self.bot.connect(calibrate=False)
        if not self.bot.is_calibrated:
            self.bot.disconnect()
            raise SystemExit("Servo calibration differs from the saved file - run lerobot-calibrate first.")
        self.initial = read_pose(self.bot)
        self.goal = dict(self.initial)
        send_pose(self.bot, self.goal)  # goal = where it already is, so nothing jumps
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if self.initial is not None:
                if exc_type is KeyboardInterrupt:
                    print("\nInterrupted - easing back to the initial pose")
                elif self.verbose:
                    print("-> initial pose")
                self.go_joints(self.initial, self.move_time)
        finally:
            self.bot.disconnect()
        return exc_type is KeyboardInterrupt  # Ctrl+C is a normal way to stop

    # ---------- reading ----------
    def read(self):
        return read_pose(self.bot)

    def tip(self, joints=None):
        """4x4 tip pose from the encoders (or from given joints)."""
        return self.kin.fk(joints or self.read())

    # ---------- moving ----------
    def go_joints(self, goal, duration):
        """Smooth move from the last command to `goal` (never from the sagged reading)."""
        move(self.bot, self.goal, goal, duration)
        self.goal = dict(goal)

    def solve(self, xyz, pitch=None, roll=None):
        return self.kin.solve(np.asarray(xyz, float), self.goal, limits=self.limits,
                              target_pitch=pitch, roll=self.goal["wrist_roll"] if roll is None else roll)

    def go(self, xyz, pitch=None, roll=None, move_time=None, correct=None, label=""):
        """Move the tip to xyz (m, base frame), then correct for sag. Returns the final tip error (m, xyz).
        Raises ValueError if the target is out of reach (the arm does not move then)."""
        target = np.asarray(xyz, float)
        q, info = self.solve(target, pitch, roll)
        if not info["ok"]:
            raise ValueError(f"out of reach: {np.round(target, 4).tolist()} "
                             f"(IK error {info['position_error_m'] * 1000:.1f} mm)")
        self.go_joints(dict(self.goal, **q), self.move_time if move_time is None else move_time)
        time.sleep(self.settle)
        tip, err = self._measure(target, f"{label}pass 0")

        aim, aim_pitch = target.copy(), pitch
        for k in range(1, (self.correct if correct is None else correct) + 1):
            if np.linalg.norm(err) < self.correct_tol:
                break
            aim = aim - err
            if pitch is not None:
                # pitch is measured as asin(...), so 90 (straight down) is the most it can be
                aim_pitch = float(np.clip(aim_pitch + (pitch - self.kin.tool_pitch_deg(tip)), -90, 90))
            q, info = self.solve(aim, aim_pitch, roll)
            if not info["ok"]:
                print(f"  correction {k}: corrected aim is out of reach - keeping the last pose")
                break
            self.go_joints(dict(self.goal, **q), self.correct_time)
            time.sleep(self.settle)
            before = np.linalg.norm(err)
            tip, err = self._measure(target, f"{label}pass {k}")
            if before - np.linalg.norm(err) < 0.001:
                if self.verbose:
                    print(f"  correction {k} improved less than 1 mm - stopping corrections")
                break
        return err

    def jog(self, delta_xyz, pitch=None, duration=0.4):
        """Small relative move of the *commanded* tip, no correction. Returns False if out of reach."""
        target = self.kin.fk(self.goal)[:3, 3] + np.asarray(delta_xyz, float)
        q, info = self.solve(target, pitch)
        if not info["ok"]:
            return False
        self.go_joints(dict(self.goal, **q), duration)
        return True

    def _measure(self, target, label):
        reached = self.read()
        tip = self.kin.fk(reached)
        err = tip[:3, 3] - target
        if self.verbose:
            print(f"[{label}] joint error: ", fmt({n: reached[n] - self.goal[n] for n in ARM_JOINTS}))
            print(f"[{label}] tip error:   {np.linalg.norm(err) * 1000:5.1f} mm  (dx {err[0] * 1000:+.1f}, "
                  f"dy {err[1] * 1000:+.1f}, dz {err[2] * 1000:+.1f} mm), "
                  f"pitch {self.kin.tool_pitch_deg(tip):.1f} deg")
        return tip, err


__all__ = ["Arm", "ARM_JOINTS", "SOLVED", "fmt", "P_GAIN", "I_GAIN"]
