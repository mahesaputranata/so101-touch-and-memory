"""Desk grasp: pick the ball up from the desk, check it is held, put it back.

First run (teach): the arm lifts its tip over the desk, gripper pointing down and open. Put the
ball under it, then jog the gripper down until the ball sits between the open jaws at about half
its height, and press Enter. That spot is saved (7_grasp/grasp_spot.json) and reused next time.
Why teach: the tip point the arm aims is on the fixed jaw, not in the middle of the jaws, so where
"ball between the jaws" is relative to the tip is easiest to show once by hand.

Each grasp, from the folded rest pose:
  open -> above the spot -> down to the spot -> close until the load passes TOUCH_LOAD (touch)
  -> squeeze SQUEEZE units more -> lift LIFT -> check it is held (position and load)
  -> hold, put it back down, open, lift away, fold back.
Put the ball back on the same spot between grasps (the arm puts it back itself, close enough).

Run (from the project folder; arm folded, ball at hand):
    .venv-lerobot\\Scripts\\python.exe 7_grasp\\desk_grasp.py            # teach if no spot saved yet
    .venv-lerobot\\Scripts\\python.exe 7_grasp\\desk_grasp.py --teach    # teach a new spot
Keys between grasps: Enter = grasp again, t = teach again, n = note on the last grasp, q = stop.
Every grasp is also an episode in memory/episodes.jsonl (task "desk_grasp"); see memory/review.py.
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "4_ik"))
sys.path.insert(0, str(ROOT / "3_wrist_pose"))
sys.path.insert(0, str(ROOT / "memory"))
SPOT_FILE = HERE / "grasp_spot.json"

# from gripper_probe.py on the 40 mm paper ball (2026-12-04): free closing load <= 7 %,
# first touch > 10 % at position ~20 every time, firm hold at 30 % cap with ~20 % load
TORQUE_CAP = 30      # % of max torque on the gripper while grasping
TOUCH_LOAD = 10.0    # % load: the jaws are on something
SQUEEZE = 4.0        # gripper units past the touch point
HELD_MIN_POS = 10.0  # holding if the gripper stays above this (empty jaws close to ~3) ...
HELD_MIN_LOAD = 8.0  # ... and still pushes this hard
OPEN = 60.0          # how far to open (0 closed .. 100 fully open)
CLOSED = 3.0
CLOSE_STEP, CLOSE_STEP_S = 1.0, 0.12
TEACH_START = (0.20, 0.0, 0.10)  # m
HOVER = 0.06         # m above the spot before going down
LIFT = 0.05          # m lift with the ball
HOLD_S = 2.0
EDGE_TOUCH = 16.5     # touch below this (usually ~19): the jaws caught the edge of the ball


def teach(arm, grip):
    from grid_test import JOG, STEPS, PITCH, read_key, travel
    print("\nTEACH: moving over the desk with the gripper open...")
    travel(arm, TEACH_START, 2.5)
    grip.command(OPEN)
    print("Put the ball under the gripper. Jog down until the ball sits between the open jaws,")
    print("at about half its height, without touching them. Then press Enter.")
    print("  w/s x   a/d y   r/f up/down   1/2/3 step 1/5/20 mm   Enter save   q abort")
    step = 5
    while True:
        key = read_key().lower()
        if key in ("\r", "\n"):
            break
        if key == "q":
            raise KeyboardInterrupt
        if key in STEPS:
            step = STEPS[key]
            print(f"  step {step} mm          ")
        elif key in JOG:
            delta = np.array(JOG[key]) * step / 1000
            if not (arm.jog(delta, pitch=PITCH) or arm.jog(delta, pitch=None)):
                print("  can't go there (out of reach)")
            else:
                print(f"  tip {np.round(arm.kin.fk(arm.goal)[:3, 3] * 1000, 1).tolist()} mm      ", end="\r")
    time.sleep(arm.settle)
    tip = arm.tip()
    spot = dict(xyz=tip[:3, 3].tolist(), pitch=round(arm.kin.tool_pitch_deg(tip), 1),
                made=time.strftime("%Y-%m-%d %H:%M"))
    SPOT_FILE.write_text(json.dumps(spot, indent=2), encoding="utf-8")
    print(f"\nsaved spot {np.round(np.array(spot['xyz']) * 1000, 1).tolist()} mm, pitch {spot['pitch']} deg")
    up(arm, spot, HOVER)
    fold(arm, grip)
    return spot


def up(arm, spot, dz):
    from grid_test import travel
    travel(arm, np.array(spot["xyz"]) + [0, 0, dz], 1.2)


def fold(arm, grip):
    grip.command(arm.initial["gripper"])
    arm.go_joints(arm.initial, 2.5)


def close_until_touch(grip):
    """Close step by step; return (touch position, load) or None if the jaws closed on nothing."""
    cmd = grip.arm.goal["gripper"]
    while cmd > CLOSED:
        cmd = max(CLOSED, cmd - CLOSE_STEP)
        grip.command(cmd)
        time.sleep(CLOSE_STEP_S)
        pos, load, _ = grip.sample()
        if abs(load) > TOUCH_LOAD:
            return pos, abs(load)
    return None


def held(grip, seconds=1.0):
    samples = []
    end = time.time() + seconds
    while time.time() < end:
        pos, load, current = grip.sample()
        samples.append((pos, abs(load), current))
        time.sleep(0.1)
    pos, load, current = np.median(np.array(samples), axis=0)
    return pos > HELD_MIN_POS and load > HELD_MIN_LOAD, pos, load, current


def grasp(arm, grip, spot, n):
    from grid_test import descend
    xyz = np.array(spot["xyz"])
    row = dict(trial=n, touch_pos="", touch_load="", hold_pos="", hold_load="", hold_ma="", result="")
    print(f"\n--- grasp {n} ---")
    grip.command(OPEN)
    up(arm, spot, HOVER)
    descend(arm, xyz)
    touch = close_until_touch(grip)
    if touch is None:
        print("  MISSED: the jaws closed on nothing")
        row["result"] = "missed"
        grip.command(OPEN)
        up(arm, spot, HOVER)
        fold(arm, grip)
        return row
    row.update(touch_pos=round(touch[0], 1), touch_load=round(touch[1], 1))
    grip.command(touch[0] - SQUEEZE)
    print(f"  touch at position {touch[0]:.1f} (load {touch[1]:.0f} %), squeezing to {touch[0] - SQUEEZE:.1f}")
    time.sleep(0.4)
    up(arm, spot, LIFT)
    ok, pos, load, current = held(grip)
    row.update(hold_pos=round(pos, 1), hold_load=round(load, 1), hold_ma=round(current), result="held" if ok else "dropped")
    print(f"  lifted {LIFT * 100:.0f} cm: position {pos:.1f}, load {load:.0f} %, {current:.0f} mA -> "
          f"{'HOLDING' if ok else 'DROPPED (or barely held)'}")
    if ok:
        time.sleep(HOLD_S)
        ok2, pos, load, _ = held(grip, 0.5)
        if not ok2:
            print(f"  ...slipped out while holding (position {pos:.1f}, load {load:.0f} %)")
            row["result"] = "slipped"
        descend(arm, xyz + [0, 0, 0.002])  # put it back, 2 mm above where it was picked
    grip.command(OPEN)
    time.sleep(0.5)
    up(arm, spot, HOVER)
    fold(arm, grip)
    return row


def log_episode(memory, spot, row):
    x, y, z = spot["xyz"]
    reason = {"missed": "aim_off_closed_on_nothing", "slipped": "slipped_while_holding",
              "dropped": "edge_grip_slipped" if isinstance(row["touch_pos"], float) and row["touch_pos"] < EDGE_TOUCH
              else "slipped_on_lift"}.get(row["result"], "")
    ep = memory.start("desk_grasp", "paper_ball_40mm", dict(x=x, y=y, z=z),
                      open=OPEN, torque_cap=TORQUE_CAP, squeeze=SQUEEZE, spot_made=spot.get("made"))
    ep.finish(row["result"], reason, **{k: v for k, v in row.items() if k not in ("trial", "result") and v != ""})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--teach", action="store_true", help="teach a new grasp spot")
    args = parser.parse_args()

    from arm import Arm
    from gripper_probe import Gripper
    from grid_test import read_key
    from episodes import EpisodicMemory

    memory = EpisodicMemory()
    rows = []
    out = HERE / "results" / f"grasp_{time.strftime('%Y%m%d_%H%M')}.csv"
    with Arm(port=args.port, move_time=2.5, verbose=False) as arm:
        grip = Gripper(arm)
        old_limit = grip.bus.read("Torque_Limit", "gripper", normalize=False)
        grip.bus.write("Torque_Limit", "gripper", TORQUE_CAP * 10, normalize=False)
        try:
            spot = None if args.teach or not SPOT_FILE.exists() else json.loads(SPOT_FILE.read_text(encoding="utf-8"))
            if spot is None:
                spot = teach(arm, grip)
            else:
                print(f"grasp spot {np.round(np.array(spot['xyz']) * 1000, 1).tolist()} mm (taught {spot['made']})")
            n = 0
            while True:
                print("\nBall on the spot? Enter = grasp, t = teach again, n = note, q = stop")
                key = read_key().lower()
                if key == "q":
                    break
                if key == "n":
                    eid = memory.note(input("note for the last grasp (e.g. 'ball 1.5 cm left'): ").strip())
                    print(f"  saved on episode {eid}")
                    continue
                if key == "t":
                    spot = teach(arm, grip)
                    continue
                if key not in ("\r", "\n"):
                    continue
                n += 1
                row = grasp(arm, grip, spot, n)
                rows.append(row)
                log_episode(memory, spot, row)
        finally:
            grip.command(OPEN if arm.goal["gripper"] > HELD_MIN_POS else arm.goal["gripper"])
            time.sleep(0.3)
            grip.bus.write("Torque_Limit", "gripper", int(old_limit), normalize=False)
            if rows:
                out.parent.mkdir(exist_ok=True)
                with out.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
                print(f"\nsaved {out}")
                print("results:", [r["result"] for r in rows])


if __name__ == "__main__":
    main()
