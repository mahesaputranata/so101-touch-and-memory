"""Touch a spot on the desk, the SO-101 moves its gripper there. Webcam = global camera.

Three modes (run from the project folder):

    .venv-lerobot\\Scripts\\python.exe 5_webcam\\desk_pointing.py view
        Camera + hand tracking only, no arm. Use it to aim the camera at the desk (the arm's
        working area and your hand must be in view). After calibration it also shows where
        your fingertip is in robot coordinates.

    .venv-lerobot\\Scripts\\python.exe 5_webcam\\desk_pointing.py calibrate
        Once, and again whenever the camera moves. Start with the arm folded in its rest pose.
        1. In the window, jog the gripper tip down until it just touches the desk, press Enter
           (keys as in the grid test: w/s a/d r/f, 1/2/3 step size). That is the desk height.
        2. The arm visits 9 points just above the desk. Each time, click the gripper tip in the
           window (s = skip a point where the tip is hidden). The script then knows how desk
           positions in the picture map to robot positions. It prints how well the points fit.

    .venv-lerobot\\Scripts\\python.exe 5_webcam\\desk_pointing.py point
        Touch a spot on the desk with your index fingertip and hold it still (~1.5 s) until the
        marker turns green. Take your hand out of view: the arm only moves when no hand is seen.
        It hovers the tip over the spot, waits, and folds back. Repeat. q or Esc quits.

The arm part uses 4_ik (IK, sag correction, joint offsets, supply-voltage check).
"""

import argparse
import json
from pathlib import Path
import queue
import sys
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk
import tkinter as tk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "4_ik"))
CALIB_FILE = HERE / "camera_calib.json"
MODEL_FILE = HERE / "hand_landmarker.task"

# calibration points (m, base frame): 3 x 3 over the reachable desk area
CAL_X = (0.14, 0.20, 0.26)
CAL_Y = (-0.08, 0.0, 0.08)
CAL_HOVER = 0.003   # m above the desk while you click the tip
START_ABOVE = np.array([0.20, 0.0, 0.08])

DWELL_S = 1.5       # hold the fingertip still this long to choose a spot
DWELL_MM = 8.0      # "still" = stays within this radius
CLEAR_S = 0.7       # no hand in view for this long before the arm moves
HOLD_S = 2.0        # the arm stays over the spot this long


# ---------------------------------------------------------------- camera + hands
class Camera:
    def __init__(self, index):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            raise SystemExit(f"Camera {index} did not open (in use by another app?)")

    def read(self):
        ok, frame = self.cap.read()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None

    def close(self):
        self.cap.release()


class Hands:
    """MediaPipe hand landmarker; returns the index fingertip in pixels, or None."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_FILE)),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,
            min_hand_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.t0 = time.monotonic()

    def fingertip(self, rgb):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.detector.detect_for_video(image, int((time.monotonic() - self.t0) * 1000))
        if not result.hand_landmarks:
            return None
        tip = result.hand_landmarks[0][8]  # 8 = index fingertip
        h, w = rgb.shape[:2]
        return np.array([tip.x * w, tip.y * h])

    def close(self):
        self.detector.close()


def pixel_to_robot(H, px):
    """Pixel (x, y) -> robot desk position (m, x y), through the calibration homography."""
    p = H @ np.array([px[0], px[1], 1.0])
    return p[:2] / p[2] / 1000


def load_calib():
    if not CALIB_FILE.exists():
        raise SystemExit("No camera calibration yet - run:  ...desk_pointing.py calibrate")
    data = json.loads(CALIB_FILE.read_text(encoding="utf-8"))
    return np.array(data["H"]), data["desk_z_m"], data


# ---------------------------------------------------------------- window
class Window:
    """Camera picture with drawings on top, mouse clicks and keys. Runs on the main thread."""

    def __init__(self, title):
        self.root = tk.Tk()
        self.root.title(title)
        self.label = tk.Label(self.root)
        self.label.pack()
        self.status = tk.Label(self.root, font=("Segoe UI", 12), anchor="w", justify="left")
        self.status.pack(fill="x")
        self.clicks, self.keys = queue.Queue(), queue.Queue()
        self.label.bind("<Button-1>", lambda e: self.clicks.put((e.x, e.y)))
        self.root.bind("<Key>", lambda e: self.keys.put(e.keysym))
        self.root.protocol("WM_DELETE_WINDOW", lambda: self.keys.put("Escape"))
        self._photo = None

    def show(self, rgb, draw_fn=None, text=""):
        img = Image.fromarray(rgb)
        if draw_fn:
            draw_fn(ImageDraw.Draw(img))
        self._photo = ImageTk.PhotoImage(img)
        self.label.configure(image=self._photo)
        self.status.configure(text=text)


def dot(d, xy, color, r=6):
    d.ellipse([xy[0] - r, xy[1] - r, xy[0] + r, xy[1] + r], outline=color, width=3)


# ---------------------------------------------------------------- arm worker
class ArmWorker(threading.Thread):
    """Owns the arm (all arm calls happen here, so the window never freezes)."""

    def __init__(self, port):
        super().__init__(daemon=True)
        self.port = port
        self.jobs = queue.Queue()
        self.state = "connecting"
        self.busy = True
        self.error = None
        self.arm = None
        self.result = {}

    def run(self):
        from arm import Arm
        try:
            with Arm(port=self.port, verbose=False, move_time=2.5) as arm:
                self.arm = arm
                self.busy, self.state = False, "ready"
                while True:
                    job = self.jobs.get()
                    if job[0] == "quit":
                        self.state = "folding back"
                        self.busy = True
                        lift_clear(arm)
                        break
                    self.busy = True
                    try:
                        job[1](arm, *job[2:])
                    except ValueError as e:
                        self.state = f"skipped: {e}"
                    self.busy = False
        except BaseException as e:  # shown in the window, so it does not vanish in a thread
            self.error = e
        finally:
            self.state = "stopped"

    def do(self, fn, *args):
        self.jobs.put(("job", fn, *args))


def lift_clear(arm):
    """Lift the tip 4 cm before folding back, so it never drags over the desk."""
    from grid_test import travel
    try:
        travel(arm, arm.kin.fk(arm.goal)[:3, 3] + [0, 0, 0.04], 1.0)
    except ValueError:
        pass


# ---------------------------------------------------------------- view
def view(args):
    cam, hands = Camera(args.camera), Hands()
    H, desk_z, _ = load_calib() if CALIB_FILE.exists() else (None, None, None)
    win = Window("Desk camera - view (q to quit)")

    def tick():
        rgb = cam.read()
        if rgb is not None:
            tip = hands.fingertip(rgb)
            text = "no hand" if tip is None else f"fingertip at pixel {tip.round().astype(int).tolist()}"
            if tip is not None and H is not None:
                xy = pixel_to_robot(H, tip) * 1000
                text += f"  ->  robot x {xy[0]:.0f} mm, y {xy[1]:.0f} mm"
            if H is None:
                text += "   (not calibrated yet)"
            win.show(rgb, (lambda d: dot(d, tip, "yellow")) if tip is not None else None, text)
        while not win.keys.empty():
            if win.keys.get() in ("q", "Escape"):
                cam.close(); hands.close(); win.root.destroy()
                return
        win.root.after(15, tick)

    tick()
    win.root.mainloop()


# ---------------------------------------------------------------- calibrate
def calibrate(args):
    from grid_test import JOG, PITCH, STEPS, descend, travel

    cam = Camera(args.camera)
    win = Window("Desk camera - calibration")
    worker = ArmWorker(args.port)
    worker.start()
    s = {"phase": "start", "step": 5, "desk_z": None, "i": 0, "pixels": [], "robot": [], "click": None}
    points = [np.array([x, y]) for x in CAL_X for y in CAL_Y]

    def go_start(arm):
        worker.state = "moving above the desk"
        arm.go(START_ABOVE, PITCH)
        s["phase"] = "jog"

    def jog(arm, delta):
        if not (arm.jog(delta, pitch=PITCH) or arm.jog(delta, pitch=None)):
            worker.state = "can't go there (out of reach)"
        else:
            worker.state = f"tip at {np.round(arm.kin.fk(arm.goal)[:3, 3] * 1000, 1).tolist()} mm"

    def record_desk(arm):
        time.sleep(arm.settle)
        s["desk_z"] = float(arm.tip()[2, 3])
        travel(arm, arm.kin.fk(arm.goal)[:3, 3] + [0, 0, 0.03], 1.0)
        s["phase"] = "visit"

    def visit(arm, i):
        p = points[i]
        worker.state = f"moving to point {i + 1}/{len(points)}"
        travel(arm, [p[0], p[1], s["desk_z"] + 0.03], 1.5)
        descend(arm, [p[0], p[1], s["desk_z"] + CAL_HOVER])
        time.sleep(arm.settle)
        s["tip_now"] = arm.tip()[:3, 3]  # where the tip really is (encoders), not where we asked
        s["phase"] = "click"

    def leave_point(arm, i):
        p = points[i]
        travel(arm, [p[0], p[1], s["desk_z"] + 0.03], 0.8)

    worker.do(go_start)

    def finish():
        px, rb = np.array(s["pixels"], float), np.array(s["robot"], float) * 1000  # robot in mm
        if len(px) < 4:
            s["phase"] = "failed"
            return f"only {len(px)} points clicked - need at least 4. Press q and run calibrate again."
        H, _ = cv2.findHomography(px, rb, 0)
        fit = [np.linalg.norm(pixel_to_robot(H, p) * 1000 - r) for p, r in zip(px, rb)]
        loo = []  # leave-one-out: how well a point is predicted when it is not used to fit
        if len(px) >= 5:
            for k in range(len(px)):
                keep = np.arange(len(px)) != k
                Hk, _ = cv2.findHomography(px[keep], rb[keep], 0)
                loo.append(np.linalg.norm(pixel_to_robot(Hk, px[k]) * 1000 - rb[k]))
        CALIB_FILE.write_text(json.dumps({
            "H": H.tolist(), "desk_z_m": s["desk_z"], "camera": args.camera,
            "pixels": px.tolist(), "robot_mm": rb.tolist(),
            "fit_error_mm": [round(float(e), 2) for e in fit],
            "leave_one_out_error_mm": [round(float(e), 2) for e in loo],
            "made": time.strftime("%Y-%m-%d %H:%M")}, indent=2), encoding="utf-8")
        s["phase"] = "done"
        msg = (f"saved {CALIB_FILE.name}: {len(px)} points, fit error mean {np.mean(fit):.1f} mm, "
               f"max {np.max(fit):.1f} mm")
        if loo:
            msg += f"; predicting an unused point: mean {np.mean(loo):.1f} mm, max {np.max(loo):.1f} mm"
        print(msg)
        return msg + ".  Press q to fold back and quit."

    done_msg = {"text": ""}

    def tick():
        if worker.error:
            print("arm error:", repr(worker.error))
            win.status.configure(text=f"arm error: {worker.error!r}")
        rgb = cam.read()
        phase = s["phase"]
        text = {"start": "moving the arm above the desk...",
                "jog": f"Jog the tip down until it just touches the desk, then Enter.  "
                       f"w/s x  a/d y  r/f up/down  1/2/3 step 1/5/20 mm (now {s['step']} mm)",
                "visit": f"moving to point {s['i'] + 1}/{len(points)}...",
                "click": f"Point {s['i'] + 1}/{len(points)}: click the gripper TIP (s = skip, tip hidden)",
                }.get(phase, done_msg["text"])
        text += f"\narm: {worker.state}"

        while not win.keys.empty():
            key = win.keys.get()
            if key in ("q", "Escape"):
                worker.jobs.put(("quit",))
                s["phase"] = "quit"
            elif phase == "jog" and not worker.busy:
                if key in STEPS:
                    s["step"] = STEPS[key]
                elif key in JOG:
                    worker.do(jog, np.array(JOG[key]) * s["step"] / 1000)
                elif key == "Return":
                    s["phase"] = "visit"
                    worker.do(record_desk)
                    worker.do(visit, 0)
            elif phase == "click" and key == "s":
                next_point()
        if phase == "click":
            while not win.clicks.empty():
                s["click"] = win.clicks.get()
                s["pixels"].append(s["click"])
                s["robot"].append(s["tip_now"][:2].tolist())
                next_point()
        else:
            while not win.clicks.empty():
                win.clicks.get()  # ignore clicks while the arm moves

        if rgb is not None:
            def draw(d):
                for p in s["pixels"]:
                    dot(d, p, "lime", 4)
            win.show(rgb, draw, text)
        if s["phase"] == "quit" and not worker.is_alive():
            cam.close(); win.root.destroy()
            return
        win.root.after(15, tick)

    def next_point():
        i = s["i"]
        s["i"] += 1
        worker.do(leave_point, i)
        if s["i"] < len(points):
            s["phase"] = "visit"
            worker.do(visit, s["i"])
        else:
            done_msg["text"] = finish()

    tick()
    win.root.mainloop()


# ---------------------------------------------------------------- point
def point(args):
    from grid_test import PITCH, descend, travel
    from so101_ik import SO101Kinematics, combined_limits
    import arm as arm_module

    H, desk_z, meta = load_calib()
    kin = SO101Kinematics()
    limits = combined_limits(kin, json.loads(arm_module.CALIBRATION.read_text(encoding="utf-8")))
    cam, hands = Camera(args.camera), Hands()
    win = Window("Desk camera - touch a spot, then take your hand away (q quits)")
    worker = ArmWorker(args.port)
    worker.start()
    s = {"history": [], "locked": None, "last_hand": time.monotonic(), "reachable": None}

    def reachable(xy):
        z = desk_z + args.hover / 1000
        seed = dict(shoulder_pan=0, shoulder_lift=-30, elbow_flex=40, wrist_flex=60, wrist_roll=0)
        for pitch in (PITCH, 85, 80, 75, 70):
            if kin.solve([xy[0], xy[1], z], seed, limits=limits, target_pitch=pitch)[1]["ok"]:
                return True
        return False

    def go_there(arm, xy):
        worker.state = f"going to x {xy[0] * 1000:.0f}, y {xy[1] * 1000:.0f} mm"
        travel(arm, [xy[0], xy[1], desk_z + args.hover / 1000 + 0.04], 2.0)
        descend(arm, [xy[0], xy[1], desk_z + args.hover / 1000])
        worker.state = "there"
        time.sleep(HOLD_S)
        lift_clear(arm)
        worker.state = "folding back"
        arm.go_joints(arm.initial, 2.5)
        worker.state = "ready - touch a spot"

    def tick():
        now = time.monotonic()
        rgb = cam.read()
        if rgb is None:
            win.root.after(15, tick)
            return
        tip = hands.fingertip(rgb)
        xy = pixel_to_robot(H, tip) if tip is not None else None
        if tip is not None:
            s["last_hand"] = now
            s["history"] = [(t, p) for t, p in s["history"] if now - t <= DWELL_S] + [(now, xy)]
            pts = np.array([p for _, p in s["history"]])
            span = now - s["history"][0][0]
            still = np.linalg.norm(pts - pts.mean(0), axis=1).max() * 1000 < DWELL_MM
            if not worker.busy and s["locked"] is None and still and span >= DWELL_S * 0.95:
                target = pts.mean(0)
                s["reachable"] = reachable(target)
                if s["reachable"]:
                    s["locked"] = target
        else:
            s["history"] = []

        # move only once the hand has left the picture
        if s["locked"] is not None and tip is None and now - s["last_hand"] > CLEAR_S and not worker.busy:
            worker.do(go_there, s["locked"])
            s["locked"] = None

        if s["locked"] is not None:
            text = (f"spot chosen: x {s['locked'][0] * 1000:.0f}, y {s['locked'][1] * 1000:.0f} mm  -  "
                    "take your hand out of view")
        elif tip is not None:
            text = f"fingertip: x {xy[0] * 1000:.0f}, y {xy[1] * 1000:.0f} mm  -  hold still to choose"
            if s["reachable"] is False:
                text += "  (last spot was out of reach)"
        else:
            text = "touch a spot on the desk with your index fingertip"
        if worker.error:
            text = f"arm error: {worker.error!r}"
        text += f"\narm: {worker.state}"

        def draw(d):
            if tip is not None:
                held = min(1.0, (now - s["history"][0][0]) / DWELL_S) if s["history"] else 0
                dot(d, tip, "lime" if s["locked"] is not None else "yellow", 6 + int(10 * held))
        win.show(rgb, draw, text)

        while not win.keys.empty():
            if win.keys.get() in ("q", "Escape"):
                worker.jobs.put(("quit",))
                s["quit"] = True
        if s.get("quit") and not worker.is_alive():
            cam.close(); hands.close(); win.root.destroy()
            return
        win.root.after(15, tick)

    tick()
    win.root.mainloop()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("view", "calibrate", "point"):
        p = sub.add_parser(name)
        p.add_argument("--camera", type=int, default=0)
        p.add_argument("--port", default="COM3")
        if name == "point":
            p.add_argument("--hover", type=float, default=30.0, help="mm above the desk at the chosen spot")
    args = parser.parse_args()
    {"view": view, "calibrate": calibrate, "point": point}[args.mode](args)


if __name__ == "__main__":
    main()
