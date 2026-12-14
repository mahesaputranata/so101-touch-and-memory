"""Pinch handover (baseline): hold the ball pinched between your right thumb and index, the arm takes it.

No camera: everything comes from the Quest's hand tracking (thumb and index tips of the right hand).
  - where the ball is:  midpoint of the thumb and index tips (it sits between them)
  - how wide it is:     tip distance minus the finger pads (PAD_MM)
  - which way to grab:  the jaws must close ACROSS the pinch (thumb->index axis), not along it,
                        or they run into your fingers. Wrist roll sets the jaw direction.

Learning from mistakes (no RL, just counting): every attempt records the jaw angle it used relative
to the pinch axis (90 = across, 0 = along) and whether it worked. The next handover tries first the
angle that has worked best so far (for the same kind of pinch: sideways or vertical). If an
attempt fails before the lift (closed on nothing, closed on your fingers, caught the edge), the
arm backs up, ROTATES THE GRIPPER 90 DEGREES and tries once more.

Flow:
  1. Register (5 spots, gripper straight down): touch the bottom of the closed jaw tips with your
     right index fingertip, pinch with the left hand.
  2. Pinch the ball with your right thumb and index, hold it out low and still (rest your forearm),
     then PINCH YOUR LEFT HAND = "take it". It says the width, the angle it will try, and goes.
  3. It closes until it touches the ball, says "let go"; open your fingers. It lifts and checks.
  4. Holding it up: palm under it, left pinch -> it lets go into your hand.

Every handover is an episode in memory/episodes.jsonl (task "pinch_handover"), with one "attempt"
event per try. Type a note + Enter in this terminal to add your "why" to the last episode.

Run (from the project folder; arm folded, Quest on USB, page "pinch hand" = left):
    .venv-lerobot\\Scripts\\python.exe 8_handover\\pinch_handover.py --adb
"""

import argparse
from collections import deque
import json
import math
from pathlib import Path
import sys
import threading
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import handover as ho  # noqa: E402  (also sets up sys.path for 4_ik, 6_quest, 7_grasp, memory)
import quest_arm as qa  # noqa: E402
from desk_grasp import SQUEEZE, TORQUE_CAP, close_until_touch, held  # noqa: E402
from episodes import ATTEMPTED, EpisodicMemory  # noqa: E402
sys.path.insert(0, str(HERE.parent / "9_collision"))
import guard  # noqa: E402  (collision guard for the last few cm)

TASK, OBJECT = "pinch_handover", "paper_ball_40mm"
PAD_MM = 10.0           # tip joints sit inside the pads: width = distance - pads. Was 15; the Dec 4 run
                        # read the 40 mm ball as ~30 mm on average, so 15 was too much
PINCH_MM = (18.0, 90.0)  # median tip distance that counts as "holding something" (Quest often closes the
                        # tracked fingers around a held ball, so allow small readings)
WIDTH_MM = (15.0, 60.0)  # objects the gripper can take
STILL_MM = 8.0          # spread (90th percentile) of the pinch midpoint over the stillest second
WINDOW_S, SKIP_S = 2.0, 0.25  # look at the last 2 s, minus the last 0.25 s (the left hand pinching)
OBJECT_PRIOR_N = 3      # after this many held grabs, trust the object's own touch width over the hand
Z_BIAS = 0.007          # registration touched from below: tracked joints map ~7 mm high
TIP_DZ = -0.012         # gripper tip below the ball centre (grip around the middle)
HOVER = 0.04
ARRIVE_MM = 10.0        # a contact this close above the grasp height = arrived: close the gripper.
                        # Higher up it is an obstacle (hand, fingers, top of the ball): back off.
LIFT = 0.04
ANGLES = (90, 0)        # jaw angle vs pinch axis: 90 = across the pinch (default), 0 = along it
VERTICAL_FRAC = 0.5     # pinch axis less than half horizontal: a "vertical" pinch (top/bottom)
TOUCH_40, CLOSED = 20.0, 3.0  # gripper units: a 40 mm ball touches at ~20 (probe), shut at ~3
WIDE_MARGIN = 5.0       # touch this much wider than expected: something wider (fingers) -> back off
EDGE_MARGIN = 3.5       # touch this much narrower than expected: edge of the ball
LET_GO_S = 3.0          # after the grip, wait at most this long for the fingers to open
SEED = dict(shoulder_pan=0, shoulder_lift=-30, elbow_flex=40, wrist_flex=60, wrist_roll=0)


def expected_touch(width_mm):
    """Gripper position where jaws meet an object this wide (linear between shut and the 40 mm ball)."""
    return CLOSED + (width_mm / 40.0) * (TOUCH_40 - CLOSED)


def open_for(width_mm):
    """Open enough for the object plus room for aiming error, but not wide (fingers are close)."""
    return float(np.clip(expected_touch(width_mm) + 25, 40, 80))


def width_from_touch(pos):
    """Inverse of expected_touch: object width (mm) from where the jaws touched it."""
    return (pos - CLOSED) / (TOUCH_40 - CLOSED) * 40.0


def object_touch(memory, obj=OBJECT):
    """Where the jaws touched this object in grabs that held: (median position, count).
    The gripper feels the real width; the hand tracking only guesses it. Median is None until
    OBJECT_PRIOR_N holds."""
    touches = [ev["touch_pos"] for e in memory.load(TASK) if e.get("object") == obj
               for ev in e["events"]
               if ev["name"] == "attempt" and ev.get("result") == "held" and ev.get("touch_pos") is not None]
    return (float(np.median(touches)) if len(touches) >= OBJECT_PRIOR_N else None), len(touches)


def guarded_descent(arm, tip, pitch, roll):
    """The last HOVER metres down to the ball with the collision guard: stops if the arm bumps into
    something (your hand). If nothing was hit, a small (unguarded) sag correction follows."""
    q, info = arm.solve(tip, pitch, roll)
    if not info["ok"]:
        arm.go(tip, pitch, roll, move_time=1.0)
        return None
    res = guard.descend(arm, dict(arm.goal, **q))  # slow 2 cm/s, J2+J3 torque-limited
    if not res["hit"]:
        arm.go(tip, pitch, roll, move_time=0.4)
    return res


def wrap90(a):
    """Jaw axes have no direction: angles are equal modulo 180. Wrap to (-90, 90]."""
    return (a + 90.0) % 180.0 - 90.0


def jaw_angle(kin, q):
    """Horizontal direction (deg, robot frame) of the line the jaws close along (tip frame x axis)."""
    v = kin.fk(q)[:3, 0]
    return math.degrees(math.atan2(v[1], v[0]))


def solve_with_jaw(kin, limits, xyz, pitch, want_deg):
    """IK for the tip at xyz, gripper at `pitch`, with wrist roll chosen so the jaws close along
    `want_deg` (horizontal, mod 180). Returns (q, error_deg) or None if unreachable."""
    lo, hi = limits["wrist_roll"]
    roll, best = 0.0, None
    for _ in range(4):
        q, info = kin.solve(np.asarray(xyz, float), SEED, limits=limits, target_pitch=pitch, roll=roll)
        if not info["ok"]:
            return best
        now = jaw_angle(kin, q)
        err = wrap90(want_deg - now)
        if best is None or abs(err) < abs(best[1]):
            best = (q, err)
        if abs(err) < 2.0:
            break
        # which way does roll turn the jaws here? (+1 or -1)
        s = math.copysign(1.0, wrap90(jaw_angle(kin, dict(q, wrist_roll=roll + 10)) - now))
        roll = roll + s * err
        if roll > hi:
            roll -= 180.0  # same jaw line, other way round
        elif roll < lo:
            roll += 180.0
    return best if best is not None and abs(best[1]) < 6.0 else None


def orientation_stats(memory, kind):
    """Success/attempts per jaw angle (vs the pinch) from all past attempts with this kind of pinch."""
    stats = {a: [0, 0] for a in ANGLES}
    for e in memory.load(TASK):
        if e["features"].get("pinch_kind") != kind:
            continue
        for ev in e["events"]:
            if ev["name"] == "attempt" and ev.get("angle") in stats:
                stats[ev["angle"]][1] += 1
                stats[ev["angle"]][0] += ev.get("result") == "held"
    return stats


def choose_order(stats):
    """Best smoothed success rate first (Beta(1,1)); ties keep the default order (across first)."""
    rate = {a: (1 + s) / (2 + n) for a, (s, n) in stats.items()}
    return sorted(ANGLES, key=lambda a: (-rate[a], ANGLES.index(a)))


class PinchController(qa.Controller):
    def __init__(self, worker, kin, limits, memory):
        super().__init__(worker, kin, limits, reg_points=ho.REG_POINTS, reg_pitch=90,
                         reg_hint="Touch the bottom of the gripper tip",
                         ready_hint="Pinch the ball with your right thumb and index, hold it out low and "
                                    "still, then pinch your left hand.")
        self.memory = memory
        self.pinches = deque(maxlen=40)  # (time, thumb, index) robot frame
        self.grip = None
        self.quiet_until = 0.0  # (used by handover.release)

    def on_pointer(self, now, p, hand, probe):
        if self.R is None or not hand or "thumb_tip" not in hand:
            return
        try:
            th, ix = self.to_robot(hand["thumb_tip"]), self.to_robot(hand["index_tip"])
        except (KeyError, TypeError, ValueError):
            return
        self.pinches.append((now, th, ix))

    def current_pinch(self):
        """The right-hand pinch just before the left pinch: dict or (None, why).

        Dec 4 run: 19 of 39 refusals were "hold still" and 15 "fingers touching". Now it uses the
        latest still 1 s of the last 2 s, skips the last 0.25 s (pinching the other hand moves you),
        and takes medians and a 90th percentile, so a few jumpy tracking frames don't spoil it."""
        now = time.monotonic()
        rows = [(t, th, ix) for t, th, ix in self.pinches if SKIP_S <= now - t < SKIP_S + WINDOW_S]
        if len(rows) < 5:
            return None, "I can't see your right hand. Hold the ball out in front of the headset."
        t = np.array([r[0] for r in rows])
        th_all = np.array([r[1] for r in rows])
        ix_all = np.array([r[2] for r in rows])
        mid_all = (th_all + ix_all) / 2
        best = None  # (spread_mm, mask): the LATEST 1 s window that is still enough, else the stillest
        for end in t[::-1]:  # newest first: if you moved and held still again, use where you are now
            sel = (t > end - 1.0) & (t <= end)
            if sel.sum() < 5:
                continue
            m = mid_all[sel]
            spread = float(np.percentile(np.linalg.norm(m - np.median(m, 0), axis=1), 90) * 1000)
            if best is None or spread < best[0]:
                best = (spread, sel)
            if spread <= STILL_MM:
                break
        if best is None:
            return None, "I can't see your right hand. Hold the ball out in front of the headset."
        spread, sel = best
        th, ix, mid = th_all[sel], ix_all[sel], mid_all[sel]
        d_mm = float(np.median(np.linalg.norm(ix - th, axis=1)) * 1000)
        if not PINCH_MM[0] <= d_mm <= PINCH_MM[1]:
            return None, ("Your thumb and index are touching. Hold the ball between them." if d_mm < PINCH_MM[0]
                          else "Your thumb and index are too far apart for a pinch.")
        if spread > STILL_MM:
            return None, "Hold the ball still for a second, then pinch your left hand."
        axis = np.median(ix, 0) - np.median(th, 0)
        horiz = float(np.linalg.norm(axis[:2]) / (np.linalg.norm(axis) + 1e-9))
        ball = np.median(mid, 0) - [0, 0, Z_BIAS]
        width = float(d_mm - PAD_MM)
        if horiz >= VERTICAL_FRAC:
            kind, ref = "side", math.degrees(math.atan2(axis[1], axis[0]))
        else:  # vertical pinch: any horizontal jaw line is clear of the fingers; use the reach line
            kind, ref = "vertical", math.degrees(math.atan2(ball[1], ball[0]))
        return dict(ball=ball, width_mm=width, hand_mm=d_mm, spread_mm=spread, kind=kind, axis_deg=ref,
                    tilt_deg=math.degrees(math.acos(min(1.0, horiz)))), None

    def plan(self, pinch, angle):
        """(pitch, q at the ball, q at the hover) for this jaw angle, or None."""
        want = pinch["axis_deg"] + angle
        tip = pinch["ball"] + [0, 0, TIP_DZ]
        for pitch in ho.PITCHES:
            at = solve_with_jaw(self.kin, self.limits, tip, pitch, want)
            if at is None:
                continue
            q_at, _ = at
            q_hover, info = self.kin.solve(tip + [0, 0, HOVER], q_at, limits=self.limits, target_pitch=pitch,
                                           roll=q_at["wrist_roll"])
            if info["ok"]:
                return dict(pitch=pitch, roll=q_at["wrist_roll"], tip=tip, want_deg=want)
        return None

    # ---- left pinch = "take it" / "give it back"
    def ready_pinch(self, p, hand):
        pinch, why = self.current_pinch()
        features = dict(reg_err_mm=self.reg_err_mm)
        if pinch is None:
            self.memory.start(TASK, OBJECT, features).finish("refused", "no_pinch_seen", why=why)
            return self.say(why, "error")
        features.update(x=pinch["ball"][0], y=pinch["ball"][1], z=pinch["ball"][2], width_mm=pinch["width_mm"],
                        jitter_mm=pinch["spread_mm"], pinch_kind=pinch["kind"], pinch_tilt_deg=pinch["tilt_deg"])
        # Width: the hand only guesses it (Dec 4: 16-43 mm for the same 40 mm ball, and two false
        # "closed on your fingers" alarms, because the jaws touched the ball where a 25 mm guess said
        # fingers). Once this object has been held a few times, use where the jaws really touched it.
        prior, n_prior = object_touch(self.memory)
        hand_w = pinch["width_mm"]
        if prior is not None and hand_w <= WIDTH_MM[1]:
            pinch.update(width_mm=width_from_touch(prior), expect=prior, width_src="memory")
        elif WIDTH_MM[0] <= hand_w <= WIDTH_MM[1]:
            pinch.update(expect=expected_touch(hand_w), width_src="hand")
        else:
            self.memory.start(TASK, OBJECT, features).finish("refused", "width_out_of_range")
            return self.say(f"That looks {hand_w:.0f} millimetres wide. I can take 15 to 60.", "error")
        pinch["open"] = open_for(max(pinch["width_mm"], hand_w))  # the wider guess: room to spare
        features.update(width_src=pinch["width_src"], hand_mm=pinch["hand_mm"])
        # Planning a far grab takes up to ~7 s of IK. Dec 11 run: done here, with the lock held, it froze
        # the hand stream; repeat pinches queued up and were then judged on stale data (29 false "I can't
        # see your right hand"). Now it plans in its own thread; meanwhile pinches get "moving".
        self.state = "moving"
        self.say("Let me see.")
        threading.Thread(target=self._decide, args=(pinch, features, hand_w, prior, n_prior, self.gen),
                         daemon=True).start()

    def _decide(self, pinch, features, hand_w, prior, n_prior, gen):
        started = False
        try:
            stats = orientation_stats(self.memory, pinch["kind"])
            order = choose_order(stats)
            t0 = time.monotonic()
            plans = [(a, self.plan(pinch, a)) for a in order]
            plans = [(a, pl) for a, pl in plans if pl is not None]
            features["plan_s"] = round(time.monotonic() - t0, 2)
            with self.lock:
                if gen != self.gen:  # re-registered meanwhile
                    return
                started = self._go(pinch, features, hand_w, prior, n_prior, stats, plans)
        except Exception as e:
            traceback.print_exc()
            self.say(f"I got confused ({type(e).__name__}). Try again.", "error")
        finally:
            with self.lock:
                if not started and self.state == "moving":  # refused: nothing handed to the arm
                    self.state = "ready"

    def _go(self, pinch, features, hand_w, prior, n_prior, stats, plans):
        if not plans:
            high = pinch["ball"][2] > 0.11
            self.memory.start(TASK, OBJECT, features).finish("refused", "unreachable_high" if high else "unreachable")
            self.say("Too high for me. Hold it lower." if high else "I can't reach there. Come closer.", "error")
            return False
        feeling = self.memory.feel(TASK, features)
        ep = self.memory.start(TASK, OBJECT, features, open=pinch["open"], expected=pinch["expect"],
                               object_touch=prior, object_holds=n_prior, tip_dz=TIP_DZ,
                               z_bias=Z_BIAS, pad_mm=PAD_MM, torque_cap=TORQUE_CAP, squeeze=SQUEEZE,
                               order=[a for a, _ in plans], stats={str(a): s for a, s in stats.items()})
        ep.record["feeling"] = feeling
        ep.event("pinch", ball=pinch["ball"], width_mm=pinch["width_mm"], hand_width_mm=hand_w,
                 width_src=pinch["width_src"], axis_deg=pinch["axis_deg"], kind=pinch["kind"])
        first = plans[0][0]
        s, n = stats[first]
        how = "across your fingers" if first == 90 else "along your fingers"
        memory_note = f" It worked {s} of {n} times before." if n else ""
        print(f"  pinch: {pinch['kind']}, width {pinch['width_mm']:.0f} mm ({pinch['width_src']}; hand says "
              f"{hand_w:.0f}), axis {pinch['axis_deg']:.0f} deg; "
              f"angles to try {[a for a, _ in plans]} (stats {stats}); feeling {feeling['label']}", flush=True)
        size = "The ball I know." if pinch["width_src"] == "memory" else f"{pinch['width_mm']:.0f} millimetres."
        self.say(f"{size} Grabbing {how}.{memory_note}", "ok")
        self.worker.do(take, self, ep, pinch, plans, self.gen)
        return True

    def other_pinch(self, p, hand):
        if self.state == "holding":
            self.state = "moving"
            self.worker.do(ho.release, self)


# ---- arm jobs (arm thread)
def take(arm, ctl, ep, pinch, plans, gen):
    try:
        _take(arm, ctl, ep, pinch, plans, gen)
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


def _take(arm, ctl, ep, pinch, plans, gen):
    if gen != ctl.gen:
        return ep.finish("cancelled", "session_changed")
    grip = ho.ensure_grip(arm, ctl)
    expect, opening = pinch["expect"], pinch["open"]
    fails = []
    for k, (angle, pl) in enumerate(plans[:2]):
        if k == 1:
            ctl.say("Rotating ninety degrees. Once more.")
        tip, pitch, roll = pl["tip"], pl["pitch"], pl["roll"]
        grip.command(opening)
        arm.go(tip + [0, 0, HOVER], pitch, roll, move_time=2.0 if k == 0 else 1.0, correct=0)  # jaws turned up here
        bump = guarded_descent(arm, tip, pitch, roll)
        # how high above the grasp height it felt something (encoders), if it did
        above_mm = None if not (bump and bump["hit"]) else (bump["tip"][2] - float(tip[2])) * 1000
        if above_mm is not None and above_mm <= ARRIVE_MM:
            # touched right at the grasp height: that's arriving, not an obstacle -> close the gripper,
            # whose own touch then says ball / edge / fingers
            print(f"  attempt {k + 1}: contact {above_mm:.0f} mm above the grasp height = arrived, closing",
                  flush=True)
        elif above_mm is not None:
            # the arm itself pushed on something on the way down (your hand?): stop, back up, other pose
            fails.append("collision")
            ep.event("attempt", angle=angle, roll=roll, pitch=pitch, jaw_deg=pl["want_deg"], open=opening,
                     touch_pos=None, touch_load=None, expected=expect, result="collision",
                     bump_why=bump["why"], bump_z=bump["tip"][2], bump_travel_mm=bump["travel_mm"],
                     bump_resid_mm=bump["resid_mm"], bump_dload=bump["dload"], bump_above_mm=round(above_mm, 1))
            print(f"  attempt {k + 1} ({angle} deg vs pinch): COLLISION {above_mm:.0f} mm above the grasp height "
                  f"(after {bump['travel_mm']:.0f} mm of the descent), backing off", flush=True)
            ctl.say("I bumped into something. Backing off.", "error")
            ho.go_at(arm, tip + [0, 0, HOVER], pitch, 0.8, correct=0)
            continue
        grip.command(max(expect + 8, CLOSED))  # quickly to just before the expected touch
        time.sleep(0.3)
        touch = close_until_touch(grip)
        result = ("missed" if touch is None else "fingers" if touch[0] > expect + WIDE_MARGIN
                  else "edge" if touch[0] < expect - EDGE_MARGIN else "touch")
        ep.event("attempt", angle=angle, roll=roll, pitch=pitch, jaw_deg=pl["want_deg"], open=opening,
                 touch_pos=None if touch is None else touch[0], touch_load=None if touch is None else touch[1],
                 expected=expect, result=result if result != "touch" else "pending", arrived_early_mm=
                 None if above_mm is None else round(above_mm, 1),
                 guard_max_resid_mm=None if bump is None else bump["max_resid_mm"],
                 guard_ref_mm=None if bump is None else bump.get("ref_mm"))
        if result != "touch":
            fails.append(result)
            print(f"  attempt {k + 1} ({angle} deg vs pinch): {result}"
                  + ("" if touch is None else f" (touch {touch[0]:.1f}, expected {expect:.1f})"), flush=True)
            grip.command(opening)  # back off at once (it may be your fingers)
            time.sleep(0.4)
            ho.go_at(arm, tip + [0, 0, HOVER], pitch, 0.8, correct=0)
            continue
        # grip it, then let the human let go
        grip.command(touch[0] - SQUEEZE)
        ctl.say("Got it. Let go.", "ok")
        time.sleep(LET_GO_S)
        ho.go_at(arm, tip + [0, 0, LIFT], pitch, 1.0, correct=0)
        ok, pos, load, current = held(grip)
        final = "held" if ok else "dropped"
        ep.record["events"][-1]["result"] = final  # this attempt's real result, for orientation_stats
        result_data = dict(touch_pos=touch[0], touch_load=touch[1], hold_pos=pos, hold_load=load, hold_ma=current,
                           attempts=k + 1, angle=angle, first_fails=fails)
        if not ok:
            ep.finish("dropped", "slipped_on_lift", **result_data)
            ctl.say("I dropped it.", "error")
            return ho.back_off(arm, ctl, tip, pitch)
        ep.finish("held", "" if k == 0 else f"held_after_rotating_from_{fails[0]}", **result_data)
        ho.go_at(arm, np.array(ho.SHOW_XYZ), None, 1.5, correct=0)
        with ctl.lock:
            ctl.state = "holding"
        ctl.say("Thanks." + (" Rotating helped." if k else "") + " Palm under me and pinch to get it back.", "done")
        return
    # every orientation tried failed before the lift: nothing was grabbed
    reason = {"missed": "aim_off_closed_on_nothing", "fingers": "closed_on_fingers", "edge": "edge_grip",
              "collision": "bumped_into_something"}
    ep.finish("missed", reason[fails[-1]], attempts=len(fails), first_fails=fails)
    ctl.say("I couldn't get it, " + ("both ways." if len(fails) > 1 else "sorry."), "error")
    ho.back_off(arm, ctl, tip, pitch)  # from the last orientation tried


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--arm-port", default="COM3")
    parser.add_argument("--adb", action="store_true", help="run `adb reverse` so the headset reaches this server")
    args = parser.parse_args()

    if args.adb:  # before the arm connects: if the headset is missing, nothing has moved yet
        qa.adb_reverse(args.port)
    from desk_pointing import ArmWorker
    from so101_ik import SO101Kinematics, combined_limits
    import arm as arm_module

    kin = SO101Kinematics()
    limits = combined_limits(kin, json.loads(arm_module.CALIBRATION.read_text(encoding="utf-8")))
    worker = ArmWorker(args.arm_port)
    worker.start()
    memory = EpisodicMemory()
    ctl = PinchController(worker, kin, limits, memory)
    past = [e for e in memory.load(TASK) if e["outcome"] in ATTEMPTED]
    print(f"memory: {len(past)} pinch handovers tried so far; jaw angle stats "
          f"side={orientation_stats(memory, 'side')} vertical={orientation_stats(memory, 'vertical')}")
    server = qa.ThreadingHTTPServer(("127.0.0.1", args.port), qa.make_handler(ctl))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    threading.Thread(target=ho.notes_from_terminal, args=(memory,), daemon=True).start()
    print(f"headset: open http://localhost:{args.port} (reload it), press Start.  Type a note + Enter to add it "
          "to the last episode.  Ctrl+C stops.", flush=True)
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
