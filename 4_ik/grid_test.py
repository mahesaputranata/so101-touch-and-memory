"""Grid touch test: how close does the real gripper tip get to points on a printed grid?

The encoder-based error (ik_test.py) cannot see backlash, flex or calibration offsets. Here you
look at the real tip over printed crosses and type how far off it is.

1. Make the sheet (A4 landscape SVG), open it in a browser and print at 100% / "Actual size":
       .venv-lerobot\\Scripts\\python.exe 4_ik\\grid_test.py sheet
   Check the 100 mm scale bar with a ruler.
2. Tape it flat on the desk in front of the robot: the "ROBOT" edge towards the base, the origin
   cross O about 12 cm in front of the base, the x arrow pointing straight away from the robot.
   No need to be exact - the two anchors below take care of where the sheet really is.
3. Close the gripper by hand, then run:
       .venv-lerobot\\Scripts\\python.exe 4_ik\\grid_test.py run
   - Anchor 1: jog the tip down until it just touches cross O, press Enter.
   - Anchor 2: jog it onto cross X (160 mm further along the x arrow), press Enter.
     The sheet's position and rotation now come from where the tip really was.
   - The arm then visits every other cross, hovering 2 mm above it. Look straight down and type
     where the tip is relative to the cross, in mm along the sheet arrows (e.g. "2 -1"),
     or just Enter if it is on the cross.
   Results go to 4_ik\\results\\grid_<date>.csv with a summary at the end.

Jog keys: w/s = +x/-x (away from / towards the robot), a/d = +y/-y (left / right as the robot
sees it), r/f = up/down, 1/2/3 = step 1/5/20 mm, Enter = record, q = abort.
"""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# Grid on the sheet (mm, sheet frame): x away from the robot, y to the robot's left.
XS = (0, 40, 80, 120, 160)
YS = (-80, -40, 0, 40, 80)
ANCHOR_X = 160  # anchor 2 is (ANCHOR_X, 0)
PAGE_W, PAGE_H = 297, 210  # A4 landscape, mm
ORIGIN_ON_PAGE = (50, 105)  # where cross O sits on the page, mm from the top-left corner

# --quick: the corners and edge midpoints, where the old error was largest, plus the centre
QUICK = {(0, -80), (0, 80), (80, -80), (80, 0), (80, 80), (160, -80), (160, 80)}

PITCH = 90  # gripper pointing straight down
FIRST_GUESS = np.array([0.12, 0.0, 0.05])  # where the tip starts looking for O (m)
LIFT = 0.03  # m, travel height above the desk between crosses


# ---------------------------------------------------------------- sheet
def page_xy(x, y):
    """Sheet mm -> page mm (SVG coordinates, y down)."""
    return ORIGIN_ON_PAGE[0] + x, ORIGIN_ON_PAGE[1] - y


def make_sheet(path):
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{PAGE_W}mm" height="{PAGE_H}mm" '
           f'viewBox="0 0 {PAGE_W} {PAGE_H}" font-family="Arial">',
           '<style>@page { size: A4 landscape; margin: 0 }</style>',
           f'<rect width="{PAGE_W}" height="{PAGE_H}" fill="white"/>']
    x0, x1 = page_xy(XS[0] - 20, 0)[0], page_xy(XS[-1] + 20, 0)[0]
    y0, y1 = page_xy(0, YS[-1] + 15)[1], page_xy(0, YS[0] - 15)[1]
    # 5 mm grid, darker every 10 mm, so offsets can be read to about 1 mm
    for i, gx in enumerate(np.arange(x0, x1 + 0.01, 5)):
        out.append(f'<line x1="{gx}" y1="{y0}" x2="{gx}" y2="{y1}" stroke="{"#bbb" if i % 2 == 0 else "#e2e2e2"}" stroke-width="0.15"/>')
    for i, gy in enumerate(np.arange(y0, y1 + 0.01, 5)):
        out.append(f'<line x1="{x0}" y1="{gy}" x2="{x1}" y2="{gy}" stroke="{"#bbb" if i % 2 == 0 else "#e2e2e2"}" stroke-width="0.15"/>')
    # target crosses
    for x in XS:
        for y in YS:
            px, py = page_xy(x, y)
            anchor = (x, y) in ((0, 0), (ANCHOR_X, 0))
            color, size = ("#c00", 6) if anchor else ("#000", 4)
            out.append(f'<line x1="{px - size}" y1="{py}" x2="{px + size}" y2="{py}" stroke="{color}" stroke-width="0.3"/>')
            out.append(f'<line x1="{px}" y1="{py - size}" x2="{px}" y2="{py + size}" stroke="{color}" stroke-width="0.3"/>')
            out.append(f'<circle cx="{px}" cy="{py}" r="1" fill="none" stroke="{color}" stroke-width="0.2"/>')
            label = "O" if (x, y) == (0, 0) else "X" if (x, y) == (ANCHOR_X, 0) else f"{x},{y}"
            out.append(f'<text x="{px + 1.5}" y="{py - 1.5}" font-size="{3.5 if anchor else 2.5}" fill="{color}">{label}</text>')
    # axes arrows
    ax, ay = page_xy(XS[-1] + 22, 0)
    out.append(f'<text x="{ax}" y="{ay + 1.5}" font-size="5">+x →</text>')
    bx, by = page_xy(-12, YS[-1] + 8)
    out.append(f'<text x="{bx}" y="{by}" font-size="5">↑ +y</text>')
    out.append(f'<text x="12" y="{PAGE_H / 2}" font-size="6" transform="rotate(-90 12 {PAGE_H / 2})" '
               f'text-anchor="middle">ROBOT THIS SIDE</text>')
    # scale bar: vertical, in the free strip right of the grid (the grid fills the page height)
    sx, sy = PAGE_W - 22, PAGE_H / 2 - 50
    out.append(f'<line x1="{sx}" y1="{sy}" x2="{sx}" y2="{sy + 100}" stroke="black" stroke-width="0.5"/>')
    for t in (0, 50, 100):
        out.append(f'<line x1="{sx - 2}" y1="{sy + t}" x2="{sx + 2}" y2="{sy + t}" stroke="black" stroke-width="0.4"/>')
    out.append(f'<text x="{sx + 6}" y="{PAGE_H / 2}" font-size="3" text-anchor="middle" '
               f'transform="rotate(90 {sx + 6} {PAGE_H / 2})">100 mm - measure it: print at 100% / Actual size</text>')
    out.append('</svg>')
    path.write_text("\n".join(out), encoding="utf-8")


# ---------------------------------------------------------------- jogging
def read_key():
    import msvcrt
    key = msvcrt.getwch()
    if key in ("\x00", "\xe0"):  # arrow / function keys: ignore
        msvcrt.getwch()
        return ""
    return key


JOG = {"w": (1, 0, 0), "s": (-1, 0, 0), "a": (0, 1, 0), "d": (0, -1, 0), "r": (0, 0, 1), "f": (0, 0, -1)}
STEPS = {"1": 1, "2": 5, "3": 20}


def jog_to(arm, name):
    """Let the user jog the tip onto a cross; return the real tip position (encoders + FK)."""
    step = 5
    print(f"\n{name}: jog the tip until it just touches the cross, then press Enter.")
    print("  w/s x   a/d y   r/f up/down   1/2/3 step 1/5/20 mm   Enter record   q abort")
    while True:
        key = read_key().lower()
        if key in ("\r", "\n"):
            time.sleep(arm.settle)
            tip = arm.tip()[:3, 3]
            print(f"  recorded {name} at {np.round(tip * 1000, 1).tolist()} mm")
            return tip
        if key == "q":
            raise KeyboardInterrupt
        if key in STEPS:
            step = STEPS[key]
            print(f"  step {step} mm")
        elif key in JOG:
            delta = np.array(JOG[key]) * step / 1000
            # Straight down if possible. Near the edge of the reach (far out and a few cm up),
            # straight down can be just out of reach: then let the gripper tilt for this step.
            # It straightens again by itself once it is lower or closer.
            if not (arm.jog(delta, pitch=PITCH) or arm.jog(delta, pitch=None)):
                print("  can't go there (out of reach)")
            else:
                pose = arm.kin.fk(arm.goal)
                pitch = arm.kin.tool_pitch_deg(pose)
                tilt = "" if abs(pitch - PITCH) < 1 else f" (gripper tilted, pitch {pitch:.0f} deg)"
                print(f"  tip command {np.round(pose[:3, 3] * 1000, 1).tolist()} mm{tilt}      ", end="\r")


def descend(arm, xyz):
    """Hover over a cross: straight down if reachable, else tilted as little as possible
    (the far corners are just past straight-down reach). The tip point is what gets placed."""
    for pitch in (PITCH, 85, 80, 75, 70):
        try:
            err = arm.go(xyz, pitch, move_time=1.0)
            if pitch != PITCH:
                print(f"  (gripper tilted to {pitch} deg here: straight down is out of reach)")
            return err
        except ValueError:
            continue
    raise ValueError(f"out of reach even tilted to 70 deg: {np.round(np.asarray(xyz), 4).tolist()}")


def travel(arm, xyz, move_time):
    """Fast move without correction. Straight down if possible; near the edge of the reach,
    raising the tip can make straight-down impossible, so then let the gripper tilt."""
    try:
        arm.go(xyz, PITCH, correct=0, move_time=move_time)
    except ValueError:
        arm.go(xyz, None, correct=0, move_time=move_time)


# ---------------------------------------------------------------- test
def ask_offset(label):
    while True:
        text = input(f"  {label}: tip offset from the cross, 'dx dy' mm (Enter = on it, s = skip, q = stop): ").strip()
        if text == "":
            return 0.0, 0.0
        if text.lower() in ("s", "q"):
            return text.lower()
        try:
            dx, dy = (float(v) for v in text.replace(",", " ").split())
            return dx, dy
        except ValueError:
            print("  type two numbers like: 2 -1")


def run(args):
    from arm import Arm

    results_dir = HERE / "results"
    results_dir.mkdir(exist_ok=True)
    out_path = results_dir / f"grid_{datetime.now():%Y%m%d_%H%M}.csv"
    rows = []

    arm = Arm(port=args.port, verbose=False, move_time=2.5, offsets={} if args.no_offsets else None)
    print("joint offsets:", arm.kin.offsets or "none")
    with arm:
        # ---- anchors
        print("Moving above where cross O should be...")
        arm.go(FIRST_GUESS + [0, -args.shift / 1000, 0], PITCH)
        a1 = jog_to(arm, "Anchor 1 (cross O)")
        q1 = arm.read()
        travel(arm, a1 + [0, 0, LIFT], 1.0)
        travel(arm, a1 + [ANCHOR_X / 1000, 0, LIFT / 2], 2.0)  # lower: straight down still reachable
        a2 = jog_to(arm, "Anchor 2 (cross X)")
        q2 = arm.read()
        # everything a later offset fit needs, besides the CSV
        out_path.with_suffix(".json").write_text(json.dumps({
            "anchor1_m": a1.tolist(), "anchor2_m": a2.tolist(), "anchor1_joints": q1, "anchor2_joints": q2,
            "hover_mm": args.hover, "offsets_deg": arm.kin.offsets}, indent=2), encoding="utf-8")

        ex = a2[:2] - a1[:2]
        span = np.linalg.norm(ex)
        ex = np.append(ex / span, 0.0)
        ey = np.array([-ex[1], ex[0], 0.0])
        desk_z = (a1[2] + a2[2]) / 2
        print(f"\nsheet: rotated {np.degrees(np.arctan2(ex[1], ex[0])):+.1f} deg from the robot x axis, "
              f"desk at z = {desk_z * 1000:.1f} mm, anchors {abs(a1[2] - a2[2]) * 1000:.1f} mm apart in height")
        print(f"scale check: anchors are {span * 1000:.1f} mm apart by the FK, {ANCHOR_X} mm on the sheet "
              f"({(span * 1000 - ANCHOR_X):+.1f} mm)")
        hover = desk_z + args.hover / 1000

        # ---- visit every other cross, row by row in a snake
        targets = []
        for i, x in enumerate(XS):
            for y in (YS if i % 2 == 0 else YS[::-1]):
                if (x, y) not in ((0, 0), (ANCHOR_X, 0)):
                    targets.append((x, y))
        if args.quick:
            targets = [t for t in targets if t in QUICK]
        travel(arm, a2 + [0, 0, LIFT], 1.0)
        print(f"\n{len(targets)} crosses to check. The tip hovers {args.hover:.0f} mm above each one.")
        for n, (x, y) in enumerate(targets, 1):
            p = a1 + ex * x / 1000 + ey * y / 1000
            above = np.array([p[0], p[1], desk_z + LIFT])
            try:
                travel(arm, above, 1.5)
                enc_err = descend(arm, [p[0], p[1], hover])
                joints = arm.read()
            except ValueError as e:
                print(f"  ({x},{y}) skipped: {e}")
                continue
            answer = ask_offset(f"[{n}/{len(targets)}] cross ({x},{y})")
            travel(arm, above, 0.8)
            if answer == "q":
                break
            if answer == "s":
                continue
            dx, dy = answer
            rows.append({"x_mm": x, "y_mm": y, "seen_dx_mm": dx, "seen_dy_mm": dy,
                         "seen_err_mm": round(float(np.hypot(dx, dy)), 2),
                         "encoder_err_x_mm": round(float(enc_err @ ex * 1000), 2),
                         "encoder_err_y_mm": round(float(enc_err @ ey * 1000), 2),
                         "encoder_err_z_mm": round(float(enc_err[2] * 1000), 2),
                         **{f"{n}_deg": round(joints[n], 2) for n in joints}})
            with out_path.open("w", newline="", encoding="utf-8") as f:  # save as we go
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        # lift clear of the desk before the arm folds back to its start pose
        try:
            travel(arm, arm.kin.fk(arm.goal)[:3, 3] + [0, 0, LIFT], 1.0)
        except ValueError:
            pass  # already as high as it can go here

    if rows:
        summarize(rows, span * 1000, out_path)


def summarize(rows, anchor_span_mm, out_path):
    d = np.array([[r["seen_dx_mm"], r["seen_dy_mm"]] for r in rows])
    e = np.hypot(d[:, 0], d[:, 1])
    print(f"\n==== {len(rows)} crosses (saved to {out_path})")
    print(f"seen error:   mean {e.mean():.1f} mm, RMS {np.sqrt((e ** 2).mean()):.1f} mm, max {e.max():.1f} mm")
    print(f"average bias: dx {d[:, 0].mean():+.1f} mm, dy {d[:, 1].mean():+.1f} mm  (a constant shift, not noise)")
    print(f"anchor span:  {anchor_span_mm:.1f} mm by FK vs {ANCHOR_X} mm on the sheet")
    worst = sorted(rows, key=lambda r: -r["seen_err_mm"])[:3]
    print("worst:        " + ", ".join(f"({r['x_mm']},{r['y_mm']}) {r['seen_err_mm']:.1f} mm" for r in worst))
    print("\nsheet map, seen error in mm (x away from the robot ->, +y at the top):")
    table = {(r["x_mm"], r["y_mm"]): f"{r['seen_err_mm']:4.1f}" for r in rows}
    for y in YS[::-1]:
        print(f"  y={y:+4d} " + " ".join(table.get((x, y), "  O " if (x, y) == (0, 0) else
                                                     "  X " if (x, y) == (ANCHOR_X, 0) else "  - ")
                                         for x in XS))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("sheet", help="write the printable grid (SVG)")
    p.add_argument("--out", type=Path, default=HERE / "grid_a4.svg")
    p = sub.add_parser("run", help="run the touch test on the real arm")
    p.add_argument("--port", default="COM3")
    p.add_argument("--hover", type=float, default=2.0, help="mm above the sheet at each cross")
    p.add_argument("--shift", type=float, default=0.0,
                   help="mm the sheet sits to the robot's RIGHT of its centre line (negative = left), "
                        "e.g. when one side of the robot is close to the desk edge")
    p.add_argument("--quick", action="store_true",
                   help=f"check only {len(QUICK)} crosses (corners, edge middles, centre) instead of 23")
    p.add_argument("--no-offsets", action="store_true",
                   help="ignore joint_offsets.json (to compare with and without the correction)")
    args = parser.parse_args()
    if args.mode == "sheet":
        make_sheet(args.out)
        print(f"wrote {args.out} - open it in a browser and print at 100% (Actual size), landscape")
    else:
        run(args)


if __name__ == "__main__":
    main()
