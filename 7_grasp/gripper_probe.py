"""Gripper probe: how far does the gripper close on an object, and how hard is it pushing?

The arm lifts its tip into the air (gripper pointing down) and stays still; only the gripper moves.
  1. Empty sweep: open, then close a little at a time with nothing in the jaws. This is the
     baseline: how much the gripper lags its command and how much load it shows when free.
  2. Object sweeps (--trials, default 3): you hold the object between the open jaws, press Enter,
     and it closes step by step until the jaws stop on the object (contact). It then squeezes a few
     steps further and holds, so you can tug the object and feel the grip. Then it opens again.
At every step it logs the commanded and the real gripper position and the servo's Present_Load
(% of max torque) and Present_Current (mA). Contact = the real position stops following the
command, compared with the empty sweep. The gripper's torque limit is lowered while probing
(--torque, default 30 %) so it cannot squeeze hard; the old limit is put back at the end.

Run (from the project folder; arm folded in its rest pose, object at hand):
    .venv-lerobot\\Scripts\\python.exe 7_grasp\\gripper_probe.py --object-mm 40
Saves 7_grasp/results/probe_<date>.csv and prints a summary with the thresholds to use for grasping.
"""

import argparse
import csv
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "4_ik"))
sys.path.insert(0, str(ROOT / "3_wrist_pose"))

PROBE_XYZ = (0.20, 0.0, 0.15)  # m: tip in the air, easy to reach with your hand
STEP = 1.0                     # gripper units (0..100 over the calibrated range, about 1.2 deg each)
STEP_S = 0.25                  # wait after each step before reading
MARGIN = 3.0                   # never command closer than this to either end of the range
CONTACT_LAG = 3.0              # units: lag beyond the empty sweep's that counts as "stopped on something"
SQUEEZE_STEPS = 4              # extra steps past contact while holding
HOLD_S = 4.0


def to_signed(raw, sign_bit):
    """Feetech sign-magnitude: bit `sign_bit` is the sign (works too if the value is already signed)."""
    raw = int(raw)
    return -(raw & ((1 << sign_bit) - 1)) if raw >= 0 and raw & (1 << sign_bit) else raw


class Gripper:
    def __init__(self, arm):
        self.arm, self.bus = arm, arm.bot.bus

    def command(self, value):
        self.arm.goal["gripper"] = float(value)
        from wrist_pose import send_pose
        send_pose(self.arm.bot, self.arm.goal)

    def sample(self):
        pos = float(self.bus.read("Present_Position", "gripper"))
        load = to_signed(self.bus.read("Present_Load", "gripper", normalize=False), 10) / 10  # % of max torque
        current = int(self.bus.read("Present_Current", "gripper", normalize=False)) * 6.5    # mA
        return pos, load, current


def sweep(grip, start, end, log, label, baseline=None, stop_on_contact=False):
    """Step the command from start to end; return the first contact row (or None)."""
    grip.command(start)
    time.sleep(1.0)
    direction = np.sign(end - start)
    contact, rows = None, []
    for cmd in np.arange(start, end + direction * 0.01, direction * STEP):
        grip.command(cmd)
        time.sleep(STEP_S)
        pos, load, current = grip.sample()
        lag = (cmd - pos) * direction  # >0: the real position is behind the command
        extra = lag - (baseline(cmd) if baseline else 0.0)
        row = dict(phase=label, cmd=round(cmd, 1), pos=round(pos, 1), lag=round(lag, 1),
                   extra_lag=round(extra, 1), load_pct=load, current_ma=current)
        rows.append(row)
        log.append(row)
        print(f"  cmd {cmd:5.1f}  pos {pos:5.1f}  lag {lag:5.1f}  extra {extra:5.1f}  "
              f"load {load:6.1f} %  current {current:6.0f} mA", flush=True)
        if baseline and contact is None and extra > CONTACT_LAG:
            contact = row
            if stop_on_contact:
                break
    return contact, rows


def summary(contacts, empty, free_load, object_mm):
    deg = (3223 - 1824) / 100 * 360 / 4096  # degrees per gripper unit (calibrated range 1824..3223)
    pos = np.array([c["pos"] for c in contacts])
    hold = np.array([c["hold_pos"] for c in contacts])
    p_closed = empty[-1]["pos"]  # where the empty jaws ended up
    span = abs(pos.mean() - p_closed)
    print("\n=== summary ===")
    print(f"contact position: {np.round(pos, 1).tolist()}  -> mean {pos.mean():.1f}, spread {np.ptp(pos):.1f} units "
          f"({np.ptp(pos) * deg:.1f} deg)")
    print(f"holding position: {np.round(hold, 1).tolist()}  (empty jaws close to {p_closed:.1f})")
    print(f"load: free up to {free_load:.1f} %, holding {np.mean([c['hold_load'] for c in contacts]):.1f} %;  "
          f"current holding {np.mean([c['hold_current'] for c in contacts]):.0f} mA")
    if span > 1:
        print(f"jaw gap: roughly {object_mm / span:.2f} mm per unit ({object_mm:.0f} mm object at {pos.mean():.1f}, "
              f"jaws shut at {p_closed:.1f}; the jaw swings, so only roughly linear)")
    print(f"-> grasp check: holding if the gripper stops more than {abs(hold.mean() - p_closed) / 2:.0f} units "
          f"short of {p_closed:.1f}; dropped if it drifts to it.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--object-mm", type=float, default=40.0, help="object width, for the summary")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--torque", type=float, default=30.0, help="gripper torque limit while probing, %% of max")
    args = parser.parse_args()

    from arm import Arm
    from grid_test import travel

    log, contacts, empty, free_load = [], [], [], 0.0
    with Arm(port=args.port, move_time=2.5) as arm:
        grip = Gripper(arm)
        rest = arm.initial["gripper"]
        closed_end = MARGIN if rest < 50 else 100 - MARGIN
        open_end = 100 - closed_end
        print(f"gripper at rest: {rest:.1f} -> taking {closed_end:.0f} as CLOSED, {open_end:.0f} as OPEN")
        old_limit = grip.bus.read("Torque_Limit", "gripper", normalize=False)
        grip.bus.write("Torque_Limit", "gripper", int(args.torque * 10), normalize=False)
        print(f"gripper torque limit {old_limit / 10:.0f} % -> {args.torque:.0f} % while probing")
        try:
            print("lifting the tip into the air...")
            travel(arm, PROBE_XYZ, 2.5)
            grip.command(open_end)
            time.sleep(1.0)
            if input("Did the gripper just OPEN wide? [Y/n] ").strip().lower().startswith("n"):
                print("Then the open/closed ends are swapped; tell Claude. Stopping.")
                return

            print("\n1) empty sweep: keep everything out of the jaws")
            _, empty = sweep(grip, open_end, closed_end, log, "empty")
            cmds = np.array([r["cmd"] for r in empty])
            lags = np.array([r["lag"] for r in empty])
            order = np.argsort(cmds)
            baseline = lambda c: float(np.interp(c, cmds[order], lags[order]))
            free_load = max(abs(r["load_pct"]) for r in empty[:-5]) if len(empty) > 5 else 0.0
            grip.command(open_end)

            for t in range(1, args.trials + 1):
                input(f"\n2.{t}) hold the object between the open jaws, centred, then press Enter")
                contact, _ = sweep(grip, open_end, closed_end, log, f"object{t}", baseline, stop_on_contact=True)
                if contact is None:
                    print("  no contact found: the jaws closed fully. Was the object between them?")
                    grip.command(open_end)
                    continue
                squeeze_cmd = contact["pos"] + np.sign(closed_end - open_end) * STEP * SQUEEZE_STEPS
                grip.command(squeeze_cmd)
                print(f"  contact at command {contact['cmd']}, position {contact['pos']}; squeezing to {squeeze_cmd:.1f}. "
                      f"Tug the object gently for {HOLD_S:.0f} s - does it hold?")
                end = time.time() + HOLD_S
                held = []
                while time.time() < end:
                    pos, load, current = grip.sample()
                    held.append((pos, load, current))
                    log.append(dict(phase=f"hold{t}", cmd=round(squeeze_cmd, 1), pos=round(pos, 1), lag="",
                                    extra_lag="", load_pct=load, current_ma=current))
                    time.sleep(0.2)
                h = np.array(held)
                contacts.append(dict(cmd=contact["cmd"], pos=contact["pos"], hold_pos=float(np.median(h[:, 0])),
                                     hold_load=float(np.median(np.abs(h[:, 1]))),
                                     hold_current=float(np.median(h[:, 2]))))
                print(f"  holding: position {contacts[-1]['hold_pos']:.1f}, load {contacts[-1]['hold_load']:.1f} %, "
                      f"current {contacts[-1]['hold_current']:.0f} mA")
                grip.command(open_end)
                print("  opened: take the object out")
                time.sleep(1.0)
        finally:
            grip.command(rest)
            time.sleep(0.8)
            grip.bus.write("Torque_Limit", "gripper", int(old_limit), normalize=False)
            out = HERE / "results" / f"probe_{time.strftime('%Y%m%d_%H%M')}.csv"
            out.parent.mkdir(exist_ok=True)
            if log:
                with out.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(log[0]))
                    w.writeheader()
                    w.writerows(log)
                print(f"\nsaved {out}")

    if contacts:
        summary(contacts, empty, free_load, args.object_mm)


if __name__ == "__main__":
    main()
