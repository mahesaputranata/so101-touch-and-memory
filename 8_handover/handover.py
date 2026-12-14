"""Handover: the arm takes the ball from your open palm.

How (version 2, after the first real run):
  1. Register (5 spots, gripper straight down): touch the BOTTOM of the closed jaw tips with your
     right index fingertip, pinch with the left hand.
  2. Ball on your right palm (rest the back of the hand on the desk). Touch the TOP of the ball with
     your LEFT index fingertip and hold still ~1 s: "Locked". Take the left hand away: the arm goes.
     No pinch needed for this. It cancels by itself after 15 s if you don't take the hand away.
  3. It takes the ball, lifts it and holds it up. Palm under it, left pinch: it lets go into your hand.

Why the fingertip probe: the Quest tracks your hand (25 joints) but not the ball. Version 1 assumed
the ball sat 3 cm above the palm centre; where it really rests on the palm varies by a few cm, more
than the ~1 cm the gripper tolerates. Touching the ball's top measures it instead.
Why no hand checks near the hand: in version 1, 10 of 16 grabs were cancelled as "hand moved"
although the hand was still: once the arm is over the hand it blocks the headset's view and the
tracked hand jumps 2-9 cm. Now the target is locked before the arm comes close, and the gripper's
own sensing (touch, load) decides. The gripper torque stays capped; pulling your hand away is safe.

Every attempt is an episode in memory/episodes.jsonl (task "handover"); type a note in this terminal
(and Enter) to add your "why" to the last one. memory/review.py shows the patterns.

Run (from the project folder; arm folded, Quest on USB, page "pinch hand" = left):
    .venv-lerobot\\Scripts\\python.exe 8_handover\\handover.py --adb
Reach: straight down reaches only ~10 cm tip height (60 deg tilt ~18 cm), so keep the palm low;
it uses the steepest tilt that reaches.
"""

import argparse
from collections import deque
import json
from pathlib import Path
import sys
import threading
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for sub in ("6_quest", "7_grasp", "memory", "4_ik", "3_wrist_pose", "5_webcam"):
    sys.path.insert(0, str(ROOT / sub))

import quest_arm as qa  # noqa: E402
from desk_grasp import SQUEEZE, TORQUE_CAP, close_until_touch, held  # noqa: E402
from episodes import EpisodicMemory  # noqa: E402

# registration spots for "gripper straight down": straight down only reaches up to ~10 cm tip
# height, so they spread mostly sideways (all reachable with pitch 90, checked offline)
REG_POINTS = [(0.16, 0.00, 0.10), (0.22, 0.07, 0.06), (0.22, -0.07, 0.09), (0.14, 0.07, 0.08), (0.19, -0.05, 0.06)]
# grasp tilt: the steepest of these that reaches both the grasp point and the hover above it
PITCHES = (90, 85, 80, 75, 70, 65, 60)
OBJECT = "paper_ball_40mm"
BALL_R = 0.020
# The fingertip joint sits ~7 mm inside the finger pad. Registration touched from below, so the fit
# maps a fingertip joint to the pad surface (+7 mm up); touching the ball's top from above puts the
# joint another 7 mm above the ball. Ball centre = probe (robot frame) - 7 - 7 - 20 mm.
BALL_BELOW_PROBE = 0.034
TIP_DZ = -0.012       # m: tip below the ball centre (desk teach: -18 mm; keep ~8 mm off the palm)
OPEN = 80.0           # wide: more room for aiming error along the closing direction
PRECLOSE = 32.0       # close straight to here (a 40 mm ball touches at ~20), then step
HOVER = 0.04          # m above the grasp point before going down
LIFT = 0.04
EDGE_TOUCH = 16.5     # a touch below this (usually ~19) means the jaws caught the edge of the ball
DWELL_S, DWELL_MM = 1.0, 5.0   # probe still this long, within this radius: lock
CLEAR_M, CLEAR_LOST_S = 0.10, 0.7  # after the lock, go when the probe is this far away / gone this long
LOCK_TIMEOUT_S = 15.0
COOLDOWN_S = 2.0      # after a lock, cancel or refusal: no new lock for this long
NEAR_PALM_M = 0.10    # if the palm is seen, the probe must be within this (horizontally) to lock
MAX_TILT = 50.0       # deg: refuse only a palm clearly not facing up (when it is seen at all)
MIN_BALL_Z = 0.04     # m: a ball centre lower than this would be in the desk (desk is at ~0.02)
SHOW_XYZ = (0.17, 0.0, 0.17)
PALM_JOINTS = ("wrist", "index_prox", "middle_meta", "middle_prox", "pinky_prox")


def palm_in_robot(hand, R, t):
    """Palm centre, normal (out of the palm) and tilt from straight up, in the robot frame."""
    J = {k: R @ np.asarray(hand[k], float) + t for k in PALM_JOINTS}
    centre = J["middle_meta"] + 0.6 * (J["middle_prox"] - J["middle_meta"])
    n = np.cross(J["index_prox"] - J["wrist"], J["pinky_prox"] - J["wrist"])
    n /= np.linalg.norm(n) + 1e-12
    if hand.get("side") == "left":  # the cross product points out of the back of a left hand
        n = -n
    tilt = float(np.degrees(np.arccos(np.clip(n[2], -1, 1))))
    return dict(centre=centre, normal=n, tilt=tilt)


class HandoverController(qa.Controller):
    def __init__(self, worker, kin, limits, memory):
        super().__init__(worker, kin, limits, reg_points=REG_POINTS, reg_pitch=90,
                         reg_hint="Touch the bottom of the gripper tip",
                         ready_hint="Put the ball on your right palm, low. Touch the top of the ball "
                                    "with your left fingertip and hold still.")
        self.memory = memory
        self.palms = deque(maxlen=40)   # (time, palm) robot frame
        self.probes = deque(maxlen=40)  # (time, xyz) robot frame
        self.grip = None
        self.locked = None              # dict(ep, ball, pitch, probe, since)
        self.quiet_until = 0.0
        self.why_shown, self.hint_said = 0.0, 0.0

    # ---- tracking (called with every pointer update, lock held)
    def on_pointer(self, now, p, hand, probe):
        if self.R is None:
            return
        if hand:
            try:
                self.palms.append((now, palm_in_robot(hand, self.R, self.t)))
            except (KeyError, TypeError, ValueError):
                pass
        if probe is not None:
            self.probes.append((now, self.to_robot(probe)))
        if self.state == "ready" and now > self.quiet_until:
            self.try_lock(now)
        elif self.state == "locked":
            self.check_go(now, probe)

    def recent_palm(self, now, max_age=1.0):
        return self.palms[-1][1] if self.palms and now - self.palms[-1][0] < max_age else None

    def why_not(self, now, text):
        """Terminal hint (every 4 s) on why there is no lock yet."""
        if now - self.why_shown > 4.0:
            self.why_shown = now
            print(f"  [no lock] {text}", flush=True)

    def try_lock(self, now):
        pts = np.array([x for t, x in self.probes if now - t < DWELL_S])
        if not self.probes or now - self.probes[-1][0] > 0.5:
            return self.why_not(now, "left fingertip not seen. Reload the page in the headset if this stays.")
        if len(pts) < 6 or now - self.probes[0][0] < DWELL_S:
            return
        mean = pts.mean(0)
        spread = float(np.linalg.norm(pts - mean, axis=1).max() * 1000)
        if spread > DWELL_MM:
            return self.why_not(now, f"left fingertip moving ({spread:.0f} mm in the last second, need < {DWELL_MM:.0f})")
        palm = self.recent_palm(now)
        if palm is not None and np.linalg.norm((mean - palm["centre"])[:2]) > NEAR_PALM_M:
            return self.why_not(now, f"left fingertip {np.linalg.norm((mean - palm['centre'])[:2]) * 100:.0f} cm "
                                     "from the right palm (need < 10): touch the ball in the palm")
        ball = mean - [0, 0, BALL_BELOW_PROBE]
        if ball[2] < MIN_BALL_Z:
            return self.why_not(now, f"fingertip at desk level (ball would be at z {ball[2] * 100:.1f} cm)")
        self.quiet_until = now + COOLDOWN_S
        features = dict(x=ball[0], y=ball[1], z=ball[2], jitter_mm=spread, reg_err_mm=self.reg_err_mm,
                        reg_age_min=round((now - self.reg_time) / 60, 1) if self.reg_time else None)
        if palm is not None:
            features["tilt_deg"] = palm["tilt"]
        features = {k: v for k, v in features.items() if v is not None}
        if palm is not None and palm["tilt"] > MAX_TILT:
            self.memory.start("handover", OBJECT, features, mode="probe").finish("refused", "palm_not_up")
            self.say("Turn your palm up.", "error")
            return
        pitch = self.grasp_pitch(ball + [0, 0, TIP_DZ])
        if pitch is None:
            high = ball[2] > 0.11
            self.memory.start("handover", OBJECT, features, mode="probe").finish(
                "refused", "unreachable_high" if high else "unreachable")
            self.say("Too high for me. Hold your palm lower." if high else
                     "I can't reach there. Bring the ball closer to me.", "error")
            return
        feeling = self.memory.feel("handover", features)
        ep = self.memory.start("handover", OBJECT, features, mode="probe", open=OPEN, tip_dz=TIP_DZ,
                               ball_below_probe=BALL_BELOW_PROBE, torque_cap=TORQUE_CAP, squeeze=SQUEEZE, pitch=pitch)
        ep.record["feeling"] = feeling
        ep.event("locked", probe=mean, spread_mm=spread, palm_seen=palm is not None)
        print(f"  feeling: {feeling['label']} (p={feeling['p']}, evidence {feeling['evidence']}"
              f"{', nearby failures: ' + feeling['reason'] if feeling['reason'] else ''})", flush=True)
        self.locked = dict(ep=ep, ball=ball, pitch=pitch, probe=mean, since=now)
        self.state = "locked"
        doubt = ""
        if feeling["label"] == "unsure":
            why = f", {feeling['reason'].replace('_', ' ')}" if feeling["reason"] else ""
            doubt = f" Not sure about this one{why}."
        self.say(f"Locked.{doubt} Take your left hand away.", "ok")

    def check_go(self, now, probe):
        lk = self.locked
        if now - lk["since"] > LOCK_TIMEOUT_S:
            return self.cancel("timeout", "Too slow. Cancelled.")
        last = self.probes[-1] if self.probes else None
        away = last is not None and last[0] == now and np.linalg.norm(last[1] - lk["probe"]) > CLEAR_M
        gone = probe is None and (last is None or now - last[0] > CLEAR_LOST_S)
        if away or gone:
            self.state = "moving"
            lk["ep"].event("go", why="away" if away else "probe_gone")
            self.worker.do(take, self, lk["ep"], lk["ball"], lk["pitch"], self.gen)
            self.locked = None

    def cancel(self, reason, text):
        self.locked["ep"].finish("cancelled", reason)
        self.locked, self.state = None, "ready"
        self.quiet_until = time.monotonic() + COOLDOWN_S
        self.say(text, "error")

    def grasp_pitch(self, tip):
        """Steepest gripper pitch that reaches the grasp point and the hover above it, or None."""
        seed = dict(shoulder_pan=0, shoulder_lift=-30, elbow_flex=40, wrist_flex=60, wrist_roll=0)
        ok = lambda xyz, pitch: self.kin.solve(np.asarray(xyz, float), seed, limits=self.limits,
                                               target_pitch=pitch)[1]["ok"]
        for pitch in PITCHES:
            if ok(tip, pitch) and ok(tip + [0, 0, HOVER], pitch):
                return pitch
        return None

    # ---- pinches (left hand)
    def ready_pinch(self, p, hand):
        # no pinch needed here; touching the ball can bring the thumb close enough to look like one
        now = time.monotonic()
        if now - self.hint_said > 8.0:
            self.hint_said = now
            self.say("No pinch needed. Touch the top of the ball with your left fingertip and hold still.")

    def other_pinch(self, p, hand):
        if self.state == "holding":  # (pinches while locked are ignored: touching the ball looks like one)
            self.state = "moving"
            self.worker.do(release, self)


# ---- arm jobs (arm thread)
def ensure_grip(arm, ctl):
    if ctl.grip is None:
        from gripper_probe import Gripper
        ctl.grip = Gripper(arm)
        ctl.grip.bus.write("Torque_Limit", "gripper", TORQUE_CAP * 10, normalize=False)
    return ctl.grip


def go_at(arm, xyz, pitch, move_time=1.2, correct=None):
    """Move the tip with the gripper at `pitch`; if that is out of reach here, let it tilt freely."""
    try:
        arm.go(xyz, pitch, move_time=move_time, correct=correct)
    except ValueError:
        arm.go(xyz, None, move_time=move_time, correct=correct)


def back_off(arm, ctl, tip, pitch):
    ctl.grip.command(OPEN)
    time.sleep(0.4)
    go_at(arm, tip + [0, 0, HOVER], pitch, correct=0)
    ctl.grip.command(arm.initial["gripper"])
    arm.go_joints(arm.initial, 2.5)


def take(arm, ctl, ep, ball, pitch, gen):
    try:
        _take(arm, ctl, ep, ball, pitch, gen)
    except Exception as e:  # keep running (24/7): log it as an episode outcome
        traceback.print_exc()
        if ep.record["outcome"] is None:
            ep.finish("error", type(e).__name__, error=str(e))
        ctl.say("Something went wrong. Folding back.", "error")
        try:
            arm.go_joints(arm.initial, 3.0)
        except Exception:
            pass
    finally:
        with ctl.lock:
            if ctl.state == "moving":
                ctl.state = "ready"


def _take(arm, ctl, ep, ball, pitch, gen):
    if gen != ctl.gen:  # re-registered or left since the lock
        return ep.finish("cancelled", "session_changed")
    grip = ensure_grip(arm, ctl)
    tip = ball + [0, 0, TIP_DZ]
    ep.event("plan", ball=ball, tip=tip, pitch=pitch)
    grip.command(OPEN)
    go_at(arm, tip + [0, 0, HOVER], pitch, 2.0)
    retries = 0
    while True:
        go_at(arm, tip, pitch, 1.0)
        grip.command(PRECLOSE)
        time.sleep(0.4)
        touch = close_until_touch(grip)
        ep.event("close", touch_pos=None if touch is None else touch[0], touch_load=None if touch is None else touch[1])
        if touch is None:
            ep.finish("missed", "aim_off_closed_on_nothing", retries=retries)
            ctl.say("Missed it. The ball was not between my jaws.", "error")
            return back_off(arm, ctl, tip, pitch)
        if touch[0] < EDGE_TOUCH and retries == 0:
            retries += 1
            ep.event("edge_grip_retry", touch_pos=touch[0])
            ctl.say("Caught the edge. Once more.")
            grip.command(OPEN)
            time.sleep(0.4)
            go_at(arm, tip + [0, 0, 0.01], pitch, 0.5, correct=0)
            continue
        break
    grip.command(touch[0] - SQUEEZE)
    time.sleep(0.4)
    go_at(arm, tip + [0, 0, LIFT], pitch, 1.0, correct=0)
    ok, pos, load, current = held(grip)
    result = dict(touch_pos=touch[0], touch_load=touch[1], hold_pos=pos, hold_load=load, hold_ma=current,
                  retries=retries, edge=bool(touch[0] < EDGE_TOUCH))
    if not ok:
        reason = "edge_grip_slipped" if touch[0] < EDGE_TOUCH else "wide_touch_slipped" if touch[0] > 26 else "slipped_on_lift"
        ep.finish("dropped", reason, **result)
        ctl.say("I dropped it.", "error")
        return back_off(arm, ctl, tip, pitch)
    ep.finish("held", "", **result)
    go_at(arm, np.array(SHOW_XYZ), None, 1.5, correct=0)
    with ctl.lock:
        ctl.state = "holding"
    feeling = ep.record["feeling"]
    ctl.say("Got it." + (" Better than I expected." if feeling and feeling["label"] == "unsure" else "")
            + " Palm under me and pinch to get it back.", "done")


def release(arm, ctl):
    grip = ensure_grip(arm, ctl)
    grip.command(OPEN)
    ctl.say("Here you go.", "done")
    time.sleep(1.5)
    grip.command(arm.initial["gripper"])
    arm.go_joints(arm.initial, 2.5)
    with ctl.lock:
        ctl.state = "ready"
        ctl.quiet_until = time.monotonic() + COOLDOWN_S


def notes_from_terminal(memory):
    for line in sys.stdin:
        text = line.strip()
        if text:
            eid = memory.note(text)
            print(f"  note added to episode {eid}" if eid else "  no episode yet to attach the note to", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--arm-port", default="COM3")
    parser.add_argument("--adb", action="store_true", help="run `adb reverse` so the headset reaches this server")
    args = parser.parse_args()

    from desk_pointing import ArmWorker
    from so101_ik import SO101Kinematics, combined_limits
    import arm as arm_module

    if args.adb:  # before the arm connects: if the headset is missing, nothing has moved yet
        qa.adb_reverse(args.port)
    kin = SO101Kinematics()
    limits = combined_limits(kin, json.loads(arm_module.CALIBRATION.read_text(encoding="utf-8")))
    worker = ArmWorker(args.arm_port)
    worker.start()
    memory = EpisodicMemory()
    ctl = HandoverController(worker, kin, limits, memory)
    past = memory.load("handover")
    print(f"memory: {len(past)} handover episodes so far ({memory.path})")

    server = qa.ThreadingHTTPServer(("127.0.0.1", args.port), qa.make_handler(ctl))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=notes_from_terminal, args=(memory,), daemon=True).start()
    print(f"headset: open http://localhost:{args.port}, press Start.  Type a note + Enter to add it to the "
          "last episode.  Ctrl+C stops.", flush=True)
    try:
        while worker.is_alive():
            time.sleep(0.5)
        if worker.error:
            print("arm error:", repr(worker.error))
    except KeyboardInterrupt:
        print("stopping: folding the arm back...")
        worker.jobs.put(("quit",))
        worker.join(timeout=15)
    server.shutdown()


if __name__ == "__main__":
    main()
