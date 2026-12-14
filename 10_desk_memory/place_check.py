"""Place check: can the arm PUT the ball down, SEE where it is, and PICK it up again from what it saw?

Why picks need a "hand-eye" offset: the arm's tool point is not the middle of the open jaws, and the
camera sees the ball a bit shifted (parallax). Run 1 (Dec 14) put the ball 23 mm IN FRONT of the tool
point (along the reach line), and aiming there landed a jaw on the ball and pushed it away. So:

  TEACH (first run, or --teach): at 3 spots the arm waits with the jaws open just above the desk; you
  put the ball centred between the jaws; it lifts straight up and the camera looks. pick offset =
  where the camera sees the ball - where the tool point was, in the gripper's reach frame (along the
  reach line / sideways), so it still fits when the arm turns. Parallax cancels out. -> hand_eye.json
  CHECK (each spot): put the ball down, the camera finds it, pick it up at (seen - pick offset), the
  gripper confirms it is holding. The first pick is the taught ball itself.

Before: calibrate the tripod camera (5_webcam\\desk_pointing.py calibrate) and DON'T touch the tripod.
Run (from the project folder, arm folded, desk clear):
    .venv-lerobot\\Scripts\\python.exe 10_desk_memory\\place_check.py            (teaches if needed)
    .venv-lerobot\\Scripts\\python.exe 10_desk_memory\\place_check.py --teach    (teach again)
"""

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for sub in ("4_ik", "3_wrist_pose", "5_webcam", "7_grasp", "memory"):
    sys.path.insert(0, str(ROOT / sub))
import ball_eye  # noqa: E402
from desk_pointing import Camera, load_calib  # noqa: E402

HAND_EYE_FILE = HERE / "hand_eye.json"
TEACH_SPOTS = [(0.19, 0.03), (0.21, -0.04), (0.17, -0.01)]  # median of 3: one bad teach can't spoil it
SPOTS = [(0.18, 0.04), (0.22, -0.05), (0.16, -0.03), (0.24, 0.05), (0.20, 0.00)]  # inside the calibrated area
GRASP_DZ = 0.0025   # tip this far above the desk to grip the ball (the taught desk-grasp spot)
PUT_DZ = 0.005      # tip height when letting go (ball bottom just on the desk)
ABOVE = 0.06        # travel height above the desk
LIFT = 0.05
HANDOFF = (0.20, 0.0, 0.10)
LOOK_FRAMES = 7
MAX_OFFSET_MM = 60  # a pick offset bigger than this is not the ball (a hand, a wrist...): rejected
HAND_MM = 90        # a change on the desk wider than this = a hand/arm in view: wait before looking
CLEAR_WAIT_S = 15


# ---------------------------------------------------------------- reach frame
def reach_axes(xy):
    """Unit vectors (along the reach line from the base, sideways to the left) at desk point xy."""
    a = np.asarray(xy, float) / np.linalg.norm(xy)
    return a, np.array([-a[1], a[0]])


def to_reach(offset_xy, at_xy):
    a, s = reach_axes(at_xy)
    return np.array([offset_xy @ a, offset_xy @ s])


def from_reach(offset_as, at_xy):
    a, s = reach_axes(at_xy)
    return offset_as[0] * a + offset_as[1] * s


# ---------------------------------------------------------------- arm moves
def put_down(arm, grip, xy, desk_z, desk_grasp):
    from grid_test import descend, travel
    above = [xy[0], xy[1], desk_z + ABOVE]
    travel(arm, above, 1.5)
    descend(arm, [xy[0], xy[1], desk_z + PUT_DZ])
    grip.command(desk_grasp.OPEN)
    time.sleep(0.5)
    travel(arm, above, 1.0)
    desk_grasp.fold(arm, grip)
    time.sleep(0.8)  # let it settle out of view


def pick_up(arm, grip, xy, desk_z, desk_grasp):
    """Returns (result, touch position or None)."""
    from grid_test import descend, travel
    above = [xy[0], xy[1], desk_z + ABOVE]
    grip.command(desk_grasp.OPEN)
    try:
        travel(arm, above, 1.5)
        descend(arm, [xy[0], xy[1], desk_z + GRASP_DZ])
    except ValueError:
        return "unreachable", None
    touch = desk_grasp.close_until_touch(grip)
    if touch is None:
        grip.command(desk_grasp.OPEN)
        travel(arm, above, 1.0)
        return "missed", None
    grip.command(touch[0] - desk_grasp.SQUEEZE)
    time.sleep(0.4)
    travel(arm, [xy[0], xy[1], desk_z + LIFT], 1.0)
    ok, pos, load, _ = desk_grasp.held(grip)
    return ("held" if ok else "dropped"), touch[0]


def hand_ball(arm, grip, desk_grasp):
    from grid_test import travel
    travel(arm, HANDOFF, 2.0)
    grip.command(desk_grasp.OPEN)
    while True:
        input("  Put the ball between the open jaws (about half its height), then Enter: ")
        touch = desk_grasp.close_until_touch(grip)
        if touch is not None:
            grip.command(touch[0] - desk_grasp.SQUEEZE)
            return
        grip.command(desk_grasp.OPEN)
        print("  the jaws closed on nothing - try again")


# ---------------------------------------------------------------- camera
class CameraMoved(Exception):
    pass


def look(cam, bg, H, n=LOOK_FRAMES):
    """Median ball position (m, as seen) over n frames, or None; plus the last frame + detections.
    Raises CameraMoved if most of the picture changed (tripod bumped, light changed)."""
    t_end, warned = time.time() + CLEAR_WAIT_S, False
    while time.time() < t_end:  # wait until no hand/arm is over the desk
        frame = cam.read()
        if frame is None:
            continue
        big = [f for f in ball_eye.detect(frame, bg, H) if f["diam_mm"] > HAND_MM]
        if not big:
            break
        if not warned:
            print("  (waiting: hands out of the camera's view please)", flush=True)
            warned = True
        time.sleep(0.2)
    xys, frame, found = [], None, []
    for _ in range(n):
        frame = cam.read()
        if frame is None:
            continue
        found = ball_eye.detect(frame, bg, H)
        balls = [f for f in found if f["is_ball"]]
        if balls:
            xys.append(balls[0]["xy"])
    if frame is not None:
        moved = ball_eye.changed_fraction(frame, bg)
        if moved > ball_eye.MOVED_FRAC:
            raise CameraMoved(f"{moved:.0%} of the picture changed")
    return (np.median(xys, axis=0) if len(xys) >= n // 2 + 1 else None), frame, found


def snapshot(path, frame, found, marks=()):
    img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    for f in found:
        c = tuple(int(v) for v in f["px"])
        cv2.circle(img, c, 14 if f["is_ball"] else 8, (0, 255, 0) if f["is_ball"] else (0, 220, 255), 2)
    for px, color in marks:
        cv2.drawMarker(img, tuple(int(v) for v in px), color, cv2.MARKER_CROSS, 18, 2)
    cv2.imwrite(str(path), img)


# ---------------------------------------------------------------- teach
def teach(arm, grip, cam, bg, H, desk_z, desk_grasp, to_px, out, stamp):
    """Returns (pick offset in the reach frame (m), where the camera sees the last taught ball or None)."""
    from grid_test import descend, travel
    print("\n== TEACH: where must the gripper go, relative to where the camera sees the ball?")
    offs, last_seen = [], None
    for i, xy in enumerate(TEACH_SPOTS, 1):
        xy = np.array(xy)
        for attempt in range(3):
            grip.command(desk_grasp.OPEN)
            travel(arm, [xy[0], xy[1], desk_z + ABOVE], 1.5)
            descend(arm, [xy[0], xy[1], desk_z + GRASP_DZ])
            input(f"  teach {i}/{len(TEACH_SPOTS)}: put the ball on the desk CENTRED between the open jaws, "
                  "not touching them. Let go, take your hand OUT of the camera's view, then Enter: ")
            grip.command(min(100.0, desk_grasp.OPEN + 25))  # open wider so the ball can't be carried up
            time.sleep(0.4)
            travel(arm, [xy[0], xy[1], desk_z + ABOVE], 1.5)  # straight up: the ball stays
            desk_grasp.fold(arm, grip)
            time.sleep(0.8)
            seen, frame, found = look(cam, bg, H)
            if frame is not None:
                snapshot(out / f"place_{stamp}_teach{i}.png", frame, found, [(to_px(xy), (255, 0, 255))])
            last_seen = None
            if seen is None:
                print("  the camera does not see the ball on the desk (did it come up with the jaws? "
                      "a hand over it?) - again")
                continue
            off = to_reach(seen - xy, xy) * 1000
            if np.linalg.norm(off) > MAX_OFFSET_MM:
                print(f"  what the camera found is {np.linalg.norm(off):.0f} mm from the jaws - that is not the "
                      "ball under them (a hand? the ball rolled?) - again")
                continue
            print(f"  camera sees it {off[0]:+.0f} mm along the reach line, {off[1]:+.0f} mm sideways from the tool point")
            offs.append(off)
            last_seen = seen
            break
    if not offs:
        raise SystemExit("Nothing taught (the camera never saw the ball).")
    pick = np.median(offs, axis=0)
    spread = float(np.ptp(np.array(offs), axis=0).max()) if len(offs) > 1 else None
    HAND_EYE_FILE.write_text(json.dumps(dict(pick_mm=pick.round(1).tolist(), n=len(offs), spread_mm=spread,
                                             taught=stamp), indent=1), encoding="utf-8")
    print(f"  pick offset {pick[0]:+.1f} along, {pick[1]:+.1f} sideways (mm)"
          + (f"; teaches differ by up to {spread:.0f} mm" + (" - big: check the snapshots, maybe run --teach again"
                                                                if spread > 12 else "") if spread is not None else "") + f" -> {HAND_EYE_FILE.name}")
    return pick / 1000, last_seen


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--teach", action="store_true", help="teach the pick offset again")
    args = parser.parse_args()

    import desk_grasp
    from arm import Arm
    from gripper_probe import Gripper

    H, desk_z, calib = load_calib()
    Hi = np.linalg.inv(H)
    to_px = lambda xy: (lambda p: p[:2] / p[2])(Hi @ np.array([xy[0] * 1000, xy[1] * 1000, 1.0]))  # noqa: E731
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    cam = Camera(calib.get("camera", 0))
    rows, stopped = [], None
    try:
        with Arm(port=args.port, verbose=False) as arm:
            grip = Gripper(arm)
            grip.bus.write("Torque_Limit", "gripper", desk_grasp.TORQUE_CAP * 10, normalize=False)
            input("Clear the desk (the arm stays folded), then Enter to save the empty desk: ")
            bg = ball_eye.capture_background(cam)
            print(f"  saved {ball_eye.BG_FILE.name}; desk height {desk_z * 1000:.1f} mm (from the calibration)")
            try:
                ball_seen = None
                if args.teach or not HAND_EYE_FILE.exists():
                    pick_off, ball_seen = teach(arm, grip, cam, bg, H, desk_z, desk_grasp, to_px, out, stamp)
                else:
                    he = json.loads(HAND_EYE_FILE.read_text(encoding="utf-8"))
                    pick_off = np.array(he["pick_mm"]) / 1000
                    if np.linalg.norm(he["pick_mm"]) > MAX_OFFSET_MM:
                        raise SystemExit(f"{HAND_EYE_FILE.name} has an impossible offset {he['pick_mm']} - run with --teach")
                    print(f"  pick offset from {HAND_EYE_FILE.name} ({he['taught']}): "
                          f"{he['pick_mm'][0]:+.1f} along, {he['pick_mm'][1]:+.1f} sideways (mm)")

                def pick_seen(seen, row):
                    target = seen - from_reach(pick_off, seen)
                    result, touch = pick_up(arm, grip, target, desk_z, desk_grasp)
                    print(f"  pick at x {target[0] * 1000:.0f}, y {target[1] * 1000:.0f} mm: {result.upper()}"
                          + (f" (touch {touch:.1f})" if touch is not None else ""))
                    row.update(pick_x_mm=round(target[0] * 1000, 1), pick_y_mm=round(target[1] * 1000, 1),
                               pick=result, touch=None if touch is None else round(touch, 1))
                    if result in ("missed", "unreachable"):
                        desk_grasp.fold(arm, grip)
                    if result != "held":
                        hand_ball(arm, grip, desk_grasp)

                if ball_seen is not None:
                    print("\n== spot 0: picking up the taught ball from where the camera sees it")
                    row = dict(spot=0, seen="yes", seen_x_mm=round(ball_seen[0] * 1000, 1),
                               seen_y_mm=round(ball_seen[1] * 1000, 1))
                    pick_seen(ball_seen, row)
                    rows.append(row)
                else:
                    hand_ball(arm, grip, desk_grasp)

                for i, xy in enumerate(SPOTS, 1):
                    xy = np.array(xy)
                    print(f"\n== spot {i}/{len(SPOTS)}: putting the ball at x {xy[0] * 1000:.0f}, y {xy[1] * 1000:.0f} mm")
                    put_down(arm, grip, xy, desk_z, desk_grasp)
                    seen, frame, found = look(cam, bg, H)
                    marks = [(to_px(xy), (255, 0, 255))]
                    row = dict(spot=i, put_x_mm=round(xy[0] * 1000, 1), put_y_mm=round(xy[1] * 1000, 1))
                    if seen is None:
                        if frame is not None:
                            snapshot(out / f"place_{stamp}_spot{i}.png", frame, found, marks)
                        print("  the camera does NOT see the ball (rolled away? hidden?)")
                        rows.append(dict(row, seen="no"))
                        hand_ball(arm, grip, desk_grasp)
                        continue
                    hold = to_reach(seen - xy, xy) * 1000
                    print(f"  camera sees it {hold[0]:+.0f} mm along the reach line, {hold[1]:+.0f} mm sideways "
                          "from where the tool point let go")
                    target = seen - from_reach(pick_off, seen)
                    if frame is not None:
                        snapshot(out / f"place_{stamp}_spot{i}.png", frame, found,
                                 marks + [(to_px(target), (0, 0, 255))])
                    row.update(seen="yes", seen_x_mm=round(seen[0] * 1000, 1), seen_y_mm=round(seen[1] * 1000, 1),
                               hold_along_mm=round(hold[0], 1), hold_side_mm=round(hold[1], 1))
                    pick_seen(seen, row)
                    rows.append(row)
                put_down(arm, grip, np.array(SPOTS[-1]), desk_z, desk_grasp)
            except CameraMoved as e:
                stopped = str(e)
                print(f"\nSTOPPED: {e} - the tripod moved or the light changed. Recalibrate "
                      "(desk_pointing.py calibrate) and run again.")
                desk_grasp.fold(arm, grip)
    finally:
        cam.close()

    if rows:
        with (out / f"place_{stamp}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
    print(f"\n== results ({len(rows)} picks, saved results/place_{stamp}.csv + snapshots)"
          + (f"  [stopped early: {stopped}]" if stopped else ""))
    holds = np.array([[r["hold_along_mm"], r["hold_side_mm"]] for r in rows if "hold_along_mm" in r])
    if len(holds):
        print(f"  ball after letting go, as seen: {holds[:, 0].mean():+.1f} mm along, {holds[:, 1].mean():+.1f} mm "
              f"sideways from the tool point (spread {np.ptp(holds, axis=0).max():.0f} mm)")
    picks = [r["pick"] for r in rows if "pick" in r]
    if picks:
        print(f"  picked up from the camera's position: {picks.count('held')}/{len(picks)} held")


if __name__ == "__main__":
    main()
