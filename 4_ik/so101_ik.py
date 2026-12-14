"""Numerical inverse kinematics for the SO-101, built from 2_fk/so101_new_calib.urdf.

Angles are in the same degrees LeRobot uses (use_degrees=True, 0 = middle of the calibrated range),
which is also what 2_fk/read_pose.py feeds into the URDF. So IK output can go straight into
robot.send_action and the result can be checked with the same FK.

What the IK solves:
    * the gripper tip position (gripper_frame_link origin), in metres, in the base_link frame
    * optionally the tool pitch: angle of the gripper axis below horizontal
      (0 = pointing straight out, 90 = pointing straight down at the desk)
The arm has 5 joints. wrist_roll spins the gripper around its own axis and moves the tip by
under a centimetre, so it is not solved: you choose it (default: keep the current value) and the
IK accounts for it exactly. The other 4 joints (pan, lift, elbow, wrist_flex) are solved.

Base frame at zero angles: arm stretched forward along +x, tip at about (0.39, 0, 0.23) m,
+z up, positive shoulder_pan turns towards -y.
"""

from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2_fk"))
from read_pose import axis_rotation, transform  # noqa: E402  (same math as the FK you verified)

URDF = Path(__file__).resolve().parents[1] / "2_fk" / "so101_new_calib.urdf"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
SOLVED = ARM_JOINTS[:4]  # wrist_roll is given, not solved
# Joint zero corrections from the grid touch test: real angle = servo reading + offset (degrees).
OFFSETS_FILE = Path(__file__).resolve().parent / "joint_offsets.json"


def load_offsets(path=OFFSETS_FILE):
    if not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {n: float(v) for n, v in data["offsets_deg"].items()}


class SO101Kinematics:
    def __init__(self, urdf=URDF, tip="gripper_frame_link", offsets=None):
        """offsets: joint -> degrees added to the servo reading before the URDF math.
        None loads joint_offsets.json (if there is one); {} means no correction.
        Everything outside this class (IK answers, limits, send_action) stays in servo readings."""
        self.offsets = load_offsets() if offsets is None else dict(offsets)
        root = ET.parse(urdf).getroot()
        by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
        chain, child = [], tip
        while child != "base_link":
            joint = by_child[child]
            chain.append(joint)
            child = joint.find("parent").get("link")

        # Each step: fixed transform, then (if revolute) a rotation about `axis` by the joint angle.
        self.steps = []
        self.urdf_limits_deg = {}
        for joint in reversed(chain):
            origin = joint.find("origin")
            xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()]
            roll, pitch, yaw = map(float, origin.get("rpy", "0 0 0").split())
            rot = axis_rotation((0, 0, 1), yaw) @ axis_rotation((0, 1, 0), pitch) @ axis_rotation((1, 0, 0), roll)
            name, axis = None, None
            if joint.get("type") != "fixed":
                name = joint.get("name")
                axis = np.array([float(v) for v in joint.find("axis").get("xyz").split()])
                lim = joint.find("limit")
                self.urdf_limits_deg[name] = (np.rad2deg(float(lim.get("lower"))),
                                              np.rad2deg(float(lim.get("upper"))))
            self.steps.append((transform(xyz, rot), name, axis))

    # ---------- forward kinematics ----------
    def fk(self, q):
        """q: dict joint -> degrees (all 5 arm joints). Returns the 4x4 tip pose in base_link."""
        pose = np.eye(4)
        for fixed, name, axis in self.steps:
            pose = pose @ fixed
            if name is not None:
                angle = q[name] + self.offsets.get(name, 0.0)
                pose = pose @ transform((0, 0, 0), axis_rotation(axis, np.deg2rad(angle)))
        return pose

    @staticmethod
    def tool_pitch_deg(pose):
        """Angle of the gripper axis (tip frame z) below horizontal, degrees."""
        z = pose[:3, 2]
        return float(np.rad2deg(np.arcsin(np.clip(-z[2], -1, 1))))

    # ---------- inverse kinematics ----------
    def _residual(self, x, roll, target_xyz, target_pitch, pitch_weight):
        q = dict(zip(SOLVED, x), wrist_roll=roll)
        pose = self.fk(q)
        r = list(pose[:3, 3] - target_xyz)
        if target_pitch is not None:
            # 1 degree of pitch error weighs like `pitch_weight` metres of position error
            r.append(pitch_weight * (self.tool_pitch_deg(pose) - target_pitch))
        return np.array(r)

    def _solve_from(self, x0, roll, target_xyz, target_pitch, lo, hi, pitch_weight, iters, tol):
        x = np.clip(np.array(x0, dtype=float), lo, hi)
        damping = 1e-6  # residuals are metres, joints degrees: J J^T is ~1e-5
        r = self._residual(x, roll, target_xyz, target_pitch, pitch_weight)
        for _ in range(iters):
            if np.linalg.norm(r[:3]) < tol and (len(r) == 3 or abs(r[3]) < tol):
                break
            # Finite-difference Jacobian (4 joints -> 4 FK calls), in degrees.
            J = np.empty((len(r), len(x)))
            for i in range(len(x)):
                dx = np.zeros_like(x)
                dx[i] = 1e-3
                J[:, i] = (self._residual(x + dx, roll, target_xyz, target_pitch, pitch_weight) - r) / 1e-3
            # Damped least squares step, limited to 10 degrees per joint per iteration.
            step = -J.T @ np.linalg.solve(J @ J.T + damping * np.eye(len(r)), r)
            step = np.clip(step, -10, 10)
            x_new = np.clip(x + step, lo, hi)
            r_new = self._residual(x_new, roll, target_xyz, target_pitch, pitch_weight)
            if np.linalg.norm(r_new) < np.linalg.norm(r):
                x, r = x_new, r_new
                damping = max(damping * 0.3, 1e-12)
            else:
                damping *= 10
                if damping > 1.0:
                    break
        return x, r

    def solve(self, target_xyz, seed, limits=None, target_pitch=None, roll=None,
              restarts=8, tol=1e-5, pitch_weight=0.002, iters=100, rng=None):
        """Find joint angles that put the gripper tip at target_xyz (metres, base frame).

        seed:   dict of current joint angles (degrees). The answer stays as close to it as possible.
        limits: dict joint -> (lo, hi) degrees. Defaults to the URDF limits.
        target_pitch: optional gripper angle below horizontal, degrees (90 = straight down).
        roll:   wrist_roll to use, degrees. Defaults to seed["wrist_roll"].
        Returns (q, info): q has all 5 arm joints; info has position_error_m, pitch_error_deg, ok.
        """
        limits = limits or self.urdf_limits_deg
        lo = np.array([limits[n][0] for n in SOLVED])
        hi = np.array([limits[n][1] for n in SOLVED])
        roll = seed["wrist_roll"] if roll is None else roll
        target_xyz = np.asarray(target_xyz, dtype=float)
        rng = rng or np.random.default_rng(0)

        x_seed = np.array([seed[n] for n in SOLVED], dtype=float)
        seeds = [x_seed] + [rng.uniform(lo, hi) for _ in range(restarts)]
        best = None
        for s in seeds:
            x, r = self._solve_from(s, roll, target_xyz, target_pitch, lo, hi, pitch_weight, iters, tol)
            pos_err = float(np.linalg.norm(r[:3]))
            pitch_err = float(r[3] / pitch_weight) if len(r) > 3 else 0.0
            ok = pos_err < 1e-3 and abs(pitch_err) < 0.5  # 1 mm, half a degree
            # Prefer: solved > unsolved, then smallest error, then smallest joint motion from the seed.
            key = (not ok, 0 if ok else pos_err + abs(pitch_err) * pitch_weight, float(np.abs(x - x_seed).sum()))
            if best is None or key < best[0]:
                best = (key, x, pos_err, pitch_err, ok)
            if ok and s is x_seed:
                break  # converged from the current pose: the smoothest answer, no need to search

        _, x, pos_err, pitch_err, ok = best
        q = dict(zip(SOLVED, (float(v) for v in x)), wrist_roll=float(roll))
        return q, {"position_error_m": pos_err, "pitch_error_deg": pitch_err, "ok": ok}


def combined_limits(kin, calibration, margin_deg=3.0):
    """Intersection of the URDF limits and the calibrated servo range (LeRobot degrees)."""
    limits = {}
    for name in ARM_JOINTS:
        joint = calibration[name]
        half = (joint["range_max"] - joint["range_min"]) / 2 * 360 / 4095 - margin_deg
        u_lo, u_hi = kin.urdf_limits_deg[name]
        limits[name] = (max(-half, u_lo), min(half, u_hi))
    return limits
