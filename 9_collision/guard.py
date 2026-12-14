"""Collision guard v2: feel when the arm bumps into something (your hand), with no camera.

v1 (Dec 12 probe) compared each joint's load and lag with their values at the start of a fast
(1 s) descent. It could not separate free air from a hand:
  - "load" on these servos is the motor drive, dominated by the arm MOVING (the elbow drops
    20-30 % in free air just from starting to move);
  - friction holds a random part of the weight: at the same spot the start load was 1-30 %;
  - moving fast, the tip lags 6-14 mm behind its command in free air (10-19 mm at contact).

v2 changes the move, the signal and the reference:
  1. SLOW, STEADY final approach: constant SPEED (2 cm/s) with short ramps. The lag caused by
     motion becomes small and nearly constant, so a bump stands out as lag that keeps growing.
  2. ONE PHYSICAL SIGNAL: how far the TIP is behind its command along the direction of travel
     (encoders -> forward kinematics), in mm. A hand blocks the tip; each joint only sees part of it.
  3. REFERENCE WHILE MOVING: the normal lag is measured over the first REF_MM of steady travel
     (above where your hand can be), not at standstill where friction makes it random.
     Contact = lag more than LAG_MM above that reference, HITS_NEEDED samples in a row.
  4. GENTLE BY DESIGN: during the descent, shoulder_lift (J2) and elbow_flex (J3) are limited to
     SOFT_TORQUE % of their torque, so even a late detection only nudges you (like the gripper cap).
  Joint loads and lags are still logged for every sample (for a later statistical look).

v2.1 (detect="model", the default once 9_collision/air_model.json exists): instead of one threshold
on the tip lag, an AIR MODEL (air_model.py) scores how unusual the combination of signals is
(tip lag residual + J4 wrist load by default) compared with free air. On the Dec 12 probe data,
tested on spots it had not seen: 12/12 hand contacts felt, 1/20 false alarms (tip lag alone: 9/12).

Joint numbers: J1 shoulder_pan, J2 shoulder_lift, J3 elbow_flex, J4 wrist_flex, J5 wrist_roll.
"""

from collections import deque
from contextlib import contextmanager
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for sub in ("3_wrist_pose", "4_ik", "7_grasp"):
    if str(ROOT / sub) not in sys.path:
        sys.path.insert(0, str(ROOT / sub))
from wrist_pose import RATE_HZ, send_pose  # noqa: E402
from so101_ik import ARM_JOINTS  # noqa: E402
from gripper_probe import to_signed  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from air_model import AirModel  # noqa: E402

JOINT_ID = {j: f"J{i + 1}" for i, j in enumerate(ARM_JOINTS)}        # shoulder_pan -> J1
JOINT_LABEL = {j: f"J{i + 1} {j}" for i, j in enumerate(ARM_JOINTS)}  # "J2 shoulder_lift"

SPEED = 0.02        # m/s along the descent
RAMP_S = 0.2        # speed up / slow down over this long at both ends
REF_MM = 10.0       # the first 10 mm of travel (after the ramp) = reference: "this is free air"
LAG_MM = 6.0        # contact: tip lag this much above the reference (placeholder: run the probe)
SAFETY_MM = 15.0    # contact for sure, even before the reference is ready
HITS_NEEDED = 3     # samples in a row (3 x 20 ms)
SOFT_TORQUE = {"shoulder_lift": 50, "elbow_flex": 50}  # % of max torque during the descent


_MODEL = []  # cache: [AirModel or None]


def air_model():
    """The fitted air model (9_collision/air_model.json), or None if not fitted yet."""
    if not _MODEL:
        _MODEL.append(AirModel.load())
    return _MODEL[0]


def sample(arm, joints=ARM_JOINTS):
    """(positions deg, loads %) of the arm joints, read in one go per register."""
    bus = arm.bot.bus
    pos = bus.sync_read("Present_Position", list(joints))
    load = bus.sync_read("Present_Load", list(joints), normalize=False)
    return ({j: float(pos[j]) for j in joints},
            {j: to_signed(load[j], 10) / 10 for j in joints})


@contextmanager
def soft_torque(arm, limits):
    """Lower Torque_Limit (RAM) of some joints for a while, then put the old values back."""
    bus, old = arm.bot.bus, {}
    try:
        for j, pct in (limits or {}).items():
            old[j] = int(bus.read("Torque_Limit", j, normalize=False))
            bus.write("Torque_Limit", j, int(pct * 10), normalize=False)
        yield
    finally:
        for j, v in old.items():
            bus.write("Torque_Limit", j, v, normalize=False)


def travel_at(t, dist, total):
    """Distance travelled at time t: constant speed with linear speed ramps of RAMP_S at both ends."""
    v = dist / (total - RAMP_S)
    if t <= 0:
        return 0.0
    if t < RAMP_S:
        return 0.5 * v * t * t / RAMP_S
    if t < total - RAMP_S:
        return 0.5 * v * RAMP_S + v * (t - RAMP_S)
    if t < total:
        return dist - 0.5 * v * (total - t) ** 2 / RAMP_S
    return dist


def descend(arm, goal, speed=SPEED, lag_mm=LAG_MM, safety_mm=SAFETY_MM, ref_mm=REF_MM,
            soft=SOFT_TORQUE, log=None, detect=None, model=None):
    """Slow guarded move from the last command to joint `goal`, stopping on contact.

    detect: "model" (air model: is this still air?), "lag" (tip lag over lag_mm), or "none"
    (only the safety limit - for recording full contact curves). Default: "model" if an air
    model has been fitted, else "lag".

    Returns a dict:
      hit           True if it stopped on contact
      why           "model", "lag" or "safety"
      score, max_score  air-model distance at the stop / highest seen (model only; threshold too)
      travel_mm     how far it had travelled when it stopped (or the whole way)
      lag_mm        tip lag along the motion at the stop (mm, + = held back)
      resid_mm      lag minus the free-air reference at the stop
      ref_mm, ref_sd  the reference (mean, spread) from the first ref_mm of travel
      max_resid_mm  biggest residual seen (free air: how close it came to a false alarm)
      dload         change in each joint's load since the start, at the stop (J-labelled)
      tip           tip xyz (m) at the stop, from the encoders
    `log`: a list to append every sample to (for the probe).
    """
    kin = arm.kin
    model = model if model is not None else air_model()
    if detect is None:
        detect = "model" if model is not None else "lag"
    if detect == "model" and model is None:
        raise ValueError("no air model: run 9_collision/air_model.py first (or detect='lag')")
    buf = deque(maxlen=model.smooth if model is not None else 1)
    score, max_score = None, 0.0
    start = dict(arm.goal)
    tip0, tip1 = kin.fk(start)[:3, 3], kin.fk(goal)[:3, 3]
    dist = float(np.linalg.norm(tip1 - tip0))
    if dist < 1e-4:
        return dict(hit=False, travel_mm=0.0, max_resid_mm=0.0)
    direction = (tip1 - tip0) / dist
    total = dist / speed + RAMP_S
    steps = max(1, int(total * RATE_HZ))
    pos0, load0 = sample(arm)
    lag0 = {j: start[j] - pos0[j] for j in ARM_JOINTS}  # static sag at the start (per joint)
    ref, ref_mean, ref_sd = [], None, None
    max_resid, hits = -1e9, 0
    t0 = time.perf_counter()
    with soft_torque(arm, soft):
        for i in range(1, steps + 1):
            t = i / RATE_HZ
            s = travel_at(t, dist, total) / dist
            cmd = {n: start[n] + (goal[n] - start[n]) * s for n in start}
            send_pose(arm.bot, cmd)
            arm.goal = cmd
            pos, load = sample(arm)
            tip_cmd = kin.fk(cmd)[:3, 3]
            tip_now = kin.fk(dict(cmd, **pos))[:3, 3]
            lag = float((tip_cmd - tip_now) @ direction * 1000)  # mm behind, along the motion
            travel = s * dist * 1000
            if RAMP_S < t and travel <= ref_mm:
                ref.append(lag)
            elif ref and ref_mean is None:
                ref_mean, ref_sd = float(np.mean(ref)), float(np.std(ref))
            resid = None if ref_mean is None else lag - ref_mean
            if resid is not None:
                max_resid = max(max_resid, resid)
            signals = dict(resid_mm=resid, tip_lag_mm=lag,
                           **{f"dload_{JOINT_ID[j]}_{j}": load[j] - load0[j] for j in ARM_JOINTS},
                           **{f"dlag_{JOINT_ID[j]}_{j}": (cmd[j] - pos[j]) - lag0[j] for j in ARM_JOINTS})
            if detect == "model" and resid is not None:
                buf.append([signals[f] for f in model.features])
                score = model.score(np.mean(buf, axis=0))
                max_score = max(max_score, score)
                over_lag = score > model.threshold
            elif detect == "lag":
                over_lag = resid is not None and resid > lag_mm
            else:
                over_lag = False
            over_safety = lag - (ref_mean if ref_mean is not None else 0.0) > safety_mm
            if log is not None:
                log.append(dict(
                    t=round(time.perf_counter() - t0, 3), travel_mm=round(travel, 1),
                    tip_lag_mm=round(lag, 2), resid_mm=None if resid is None else round(resid, 2),
                    score=None if score is None else round(score, 2),
                    in_ref=int(RAMP_S < t and travel <= ref_mm),
                    tip_z_mm=round(float(tip_now[2]) * 1000, 1),
                    **{f"cmd_{JOINT_ID[j]}_{j}": round(cmd[j], 2) for j in ARM_JOINTS},
                    **{f"pos_{JOINT_ID[j]}_{j}": round(pos[j], 2) for j in ARM_JOINTS},
                    **{f"load_{JOINT_ID[j]}_{j}": load[j] for j in ARM_JOINTS},
                    **{f"dload_{JOINT_ID[j]}_{j}": round(load[j] - load0[j], 1) for j in ARM_JOINTS},
                    **{f"dlag_{JOINT_ID[j]}_{j}": round((cmd[j] - pos[j]) - lag0[j], 2) for j in ARM_JOINTS}))
            hits = hits + 1 if (over_lag or over_safety) else 0
            if hits >= HITS_NEEDED:
                # hold where it is, stop pushing: measured position + the static sag it had at the start
                freeze = dict(cmd, **{j: pos[j] + lag0[j] for j in ARM_JOINTS})
                send_pose(arm.bot, freeze)
                arm.goal = freeze
                return dict(hit=True, why=(detect if over_lag else "safety"), t=round(t, 2),
                            score=None if score is None else round(score, 2), max_score=round(max_score, 2),
                            threshold=None if model is None else round(model.threshold, 2),
                            travel_mm=round(travel, 1), lag_mm=round(lag, 2),
                            resid_mm=None if resid is None else round(resid, 2),
                            ref_mm=ref_mean, ref_sd=ref_sd, max_resid_mm=round(max_resid, 2),
                            dload={JOINT_LABEL[j]: round(load[j] - load0[j], 1) for j in ARM_JOINTS},
                            tip=[round(float(v), 4) for v in tip_now])
            time.sleep(max(0.0, t0 + t - time.perf_counter()))
    arm.goal = dict(goal)
    return dict(hit=False, travel_mm=round(dist * 1000, 1), ref_mm=ref_mean, ref_sd=ref_sd,
                max_score=round(max_score, 2), threshold=None if model is None else round(model.threshold, 2),
                max_resid_mm=None if ref_mean is None else round(max_resid, 2))
