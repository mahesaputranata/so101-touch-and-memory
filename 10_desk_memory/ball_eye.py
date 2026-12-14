"""Ball eye: find the ball on the desk with the fixed tripod camera, in robot coordinates.

No AI model: the camera does not move, so anything that differs from a picture of the EMPTY desk is
"something new". Each blob is mapped to the desk through the camera calibration (homography from
5_webcam/desk_pointing.py calibrate), and kept if its size on the desk fits a ball (BALL_MM range).

Use (from the project folder, after calibrating the tripod camera):
    .venv-lerobot\\Scripts\\python.exe 10_desk_memory\\ball_eye.py
  1. Clear the desk (arm folded in its rest pose - it is part of the background), press b:
     it saves the empty desk (10_desk_memory\\empty_desk.png). Again whenever the light changes.
  2. Put the ball on the desk. It shows a green circle and the robot x, y in mm.
     Yellow = something new but the wrong size (a hand, a cup...).  q quits.

Honest limits:
  - the light must stay about the same as in the empty-desk picture (press b again if not);
  - the arm must be in its rest pose (it is part of the background);
  - parallax: the ball's centre is ~2 cm above the desk, so with a tilted camera its position comes
    out shifted away from the camera. Positions here are as SEEN; place_check.py measures where the
    gripper must go relative to what the camera sees, so the shift cancels out;
  - only the arm's part of the desk is searched (WORK_X, WORK_Y), so other desk clutter is ignored.
"""

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "5_webcam"))
from desk_pointing import Camera, Window, dot, load_calib, pixel_to_robot  # noqa: E402

BG_FILE = HERE / "empty_desk.png"
WORK_X, WORK_Y = (0.08, 0.36), (-0.18, 0.18)  # m: only look for the ball on the arm's part of the desk
MOVED_FRAC = 0.12  # more of the picture than this changed: the camera moved or the light changed
DIFF = 35          # grey-level difference that counts as "changed"
MIN_PX = 150       # ignore specks smaller than this (pixels)
BALL_MM = (28, 58)  # equivalent diameter on the desk that counts as the ball (it is 40 mm; reads ~45)


def grey(rgb):
    return cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (7, 7), 0)


def desk_area_mm2(H, contour):
    """Area of a pixel contour after mapping it onto the desk (mm^2)."""
    pts = np.array([pixel_to_robot(H, p[0]) * 1000 for p in contour])
    return float(abs(cv2.contourArea(pts.astype(np.float32))))


def changed_fraction(rgb, bg_grey):
    """Share of the picture that differs from the empty desk (a ball is ~1 %; a moved camera is most of it)."""
    return float(np.mean(cv2.absdiff(grey(rgb), bg_grey) > DIFF))


def detect(rgb, bg_grey, H):
    """Blobs on the arm's part of the desk that differ from the empty desk: list of dicts, ball-sized
    ones first. Each: px (centre pixel), xy (m, robot frame, as SEEN - see the parallax note), diam_mm,
    is_ball, contour."""
    diff = cv2.absdiff(grey(rgb), bg_grey)
    mask = (diff > DIFF).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        if cv2.contourArea(c) < MIN_PX:
            continue
        m = cv2.moments(c)
        px = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
        diam = 2 * np.sqrt(desk_area_mm2(H, c) / np.pi)
        xy = pixel_to_robot(H, px)
        if not (WORK_X[0] <= xy[0] <= WORK_X[1] and WORK_Y[0] <= xy[1] <= WORK_Y[1]):
            continue
        found.append(dict(px=px, xy=xy, diam_mm=float(diam), is_ball=BALL_MM[0] <= diam <= BALL_MM[1], contour=c))
    found.sort(key=lambda f: (not f["is_ball"], abs(f["diam_mm"] - 40)))
    return found


def load_background():
    if not BG_FILE.exists():
        return None
    bgr = cv2.imread(str(BG_FILE))
    return grey(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def capture_background(cam, n=15):
    """Average n frames of the empty desk and save it."""
    frames = [cam.read() for _ in range(n)]
    frames = [f for f in frames if f is not None]
    rgb = np.mean(frames, axis=0).astype(np.uint8)
    cv2.imwrite(str(BG_FILE), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return grey(rgb)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=None, help="camera index (default: the calibrated one)")
    args = parser.parse_args()

    H, desk_z, calib = load_calib()
    cam = Camera(args.camera if args.camera is not None else calib.get("camera", 0))
    bg = load_background()
    win = Window("Ball eye - b = save empty desk, q = quit")

    def tick():
        nonlocal bg
        rgb = cam.read()
        if rgb is not None:
            if bg is None:
                win.show(rgb, None, "No empty-desk picture yet: clear the desk (arm folded) and press b.")
            else:
                found = detect(rgb, bg, H)
                balls = [f for f in found if f["is_ball"]]

                def draw(d):
                    for f in found:
                        dot(d, f["px"], "lime" if f["is_ball"] else "yellow", 14 if f["is_ball"] else 8)

                if balls:
                    b = balls[0]
                    text = (f"BALL at robot x {b['xy'][0] * 1000:.0f} mm, y {b['xy'][1] * 1000:.0f} mm "
                            f"(size {b['diam_mm']:.0f} mm)" + (f"   +{len(balls) - 1} more" if len(balls) > 1 else ""))
                else:
                    text = "no ball" + (f"; {len(found)} other change(s): " +
                                        ", ".join(f"{f['diam_mm']:.0f} mm" for f in found[:3]) if found else "")
                moved = changed_fraction(rgb, bg)
                if moved > MOVED_FRAC:
                    text = f"{moved:.0%} of the picture changed: camera moved or light changed (press b / recalibrate)"
                win.show(rgb, draw, text)
        while not win.keys.empty():
            k = win.keys.get()
            if k == "b":
                bg = capture_background(cam)
                print(f"saved the empty desk: {BG_FILE}", flush=True)
            elif k in ("q", "Escape"):
                cam.close()
                win.root.destroy()
                return
        win.root.after(30, tick)

    tick()
    win.root.mainloop()


if __name__ == "__main__":
    main()
