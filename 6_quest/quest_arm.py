"""Quest 3 as the arm's eye: your hand, tracked in 3D by the headset, tells the arm where to go.

The headset's browser page (page/, WebXR hand tracking) streams the index fingertip of the
"pointer" hand; the other hand's pinch is a button. No camera images: the Quest's own hand
tracking gives positions in metres, in the Quest's space. This server links that space to the
robot's (registration) and then drives the arm (4_ik: IK, sag correction, joint offsets).

Run (from the project folder; start with the arm folded in its rest pose):
    .venv-lerobot\\Scripts\\python.exe 6_quest\\quest_arm.py --adb
Headset (USB, developer mode, hand tracking on): open http://localhost:8001 in the browser, Start.

1. Register (about a minute): the arm stops at 5 spots in the air. Each time, touch the gripper
   tip with your pointer fingertip and pinch with the other hand. The server fits the rotation
   and offset between the Quest's space and the robot's and says how well the 5 touches agree.
2. Reach: hold your pointer fingertip where the gripper should go, pinch, then pull your hand
   back (or out of view). The arm moves its tip there, holds, and folds back. Repeat.
Re-centring the headset or leaving the session needs a new registration.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "4_ik"))
sys.path.insert(0, str(ROOT / "5_webcam"))
CALIB_FILE = HERE / "quest_calib.json"
ADB = ROOT / "platform-tools-latest-windows" / "platform-tools" / "adb.exe"

# registration spots for the gripper tip (m, robot base frame): spread out in 3D, clear of the desk
REG_POINTS = [(0.18, 0.00, 0.12), (0.26, 0.07, 0.08), (0.26, -0.07, 0.15), (0.16, 0.08, 0.18), (0.21, -0.08, 0.07)]
REG_MAX_ERR = 0.02   # m: worse than this and the registration is redone
MIN_Z = 0.05         # m: never aim the tip lower than this (the desk is about 2 cm in this frame)
CLEAR_DIST = 0.12    # m: the pointer must be this far from the target before the arm moves
CLEAR_LOST_S = 0.7   # ...or out of tracking this long
HOLD_S = 2.0


def adb_reverse(port):
    """Forward the headset's localhost:port to this PC over USB. Exits with advice if no headset."""
    r = subprocess.run([str(ADB), "reverse", f"tcp:{port}", f"tcp:{port}"], capture_output=True, text=True)
    if r.returncode != 0:
        devices = subprocess.run([str(ADB), "devices"], capture_output=True, text=True).stdout.strip()
        raise SystemExit(
            f"adb reverse failed: {(r.stderr or r.stdout).strip()}\n{devices}\n\n"
            "The PC does not see the Quest. Check:\n"
            "  1. USB-C cable plugged into the headset (a data cable, not charge-only)\n"
            "  2. put the headset on: accept 'Allow USB debugging?' (tick 'Always allow from this computer')\n"
            "  3. run  platform-tools-latest-windows\\platform-tools\\adb.exe devices  -> the Quest must show 'device'\n"
            "     ('unauthorized' = step 2 not done; nothing listed = cable/port, try another one)\n"
            "Then start this script again. (The arm was not connected yet, nothing moved.)")
    print(f"adb reverse tcp:{port} ok")


def fit_rigid(P, Q):
    """Rotation R and offset t with R @ p + t ~= q (least squares, no scaling: both are metres)."""
    P, Q = np.asarray(P, float), np.asarray(Q, float)
    cp, cq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (Q - cq))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])  # a rotation, never a mirror
    R = Vt.T @ D @ U.T
    return R, cq - R @ cp


class Controller:
    def __init__(self, worker, kin, limits, reg_points=REG_POINTS, reg_pitch=None,
                 reg_hint="Touch the gripper tip", ready_hint="Point with your fingertip and pinch."):
        self.worker, self.kin, self.limits = worker, kin, limits
        self.reg_points, self.reg_pitch = reg_points, reg_pitch  # pitch 90: gripper straight down at every spot
        self.reg_hint, self.ready_hint = reg_hint, ready_hint
        self.reg_err_mm, self.reg_time = None, None
        self.hand = None  # the pointer hand's joints (Quest space), if the page sends them
        self.lock = threading.RLock()
        self.state = "connecting"
        self.msg, self.msg_id, self.beep = "", 0, ""
        self.pairs, self.robot_spot, self.awaiting = [], None, None
        self.R = self.t = None
        self.target = None
        self.pointer, self.pointer_seen = None, 0.0
        self.gen = 0  # bumped on every new registration/exit: queued arm jobs from before are skipped

    # ---- talking to the headset (each message is spoken once) and the terminal
    def say(self, text, beep=""):
        with self.lock:
            self.msg, self.beep = text, beep
            self.msg_id += 1
        print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)

    def status(self, **extra):
        with self.lock:
            return dict(state=self.state, msg=self.msg, msg_id=self.msg_id, beep=self.beep, **extra)

    def to_robot(self, p):
        return self.R @ np.asarray(p, float) + self.t

    # ---- events from the page
    def event(self, kind, p=None, hand=None):
        with self.lock:
            if kind == "session_start":
                self.start_registration()
            elif kind in ("recentred", "exit"):
                self.R = self.t = None
                self.gen += 1
                self.target = None
                if kind == "recentred":
                    self.start_registration("The headset re-centred. ", "error")
                else:
                    self.state = "connecting"
                    print("[headset] left the session", flush=True)
                    self.worker.do(fold_back)
            elif kind == "pinch":
                self.pinch(p, hand)
            return self.status()

    def pointer_update(self, p, hand=None, probe=None):
        with self.lock:
            now = time.monotonic()
            if p is not None:
                self.pointer, self.pointer_seen = np.asarray(p, float), now
            self.hand = hand
            self.on_pointer(now, p, hand, probe)
            # armed: move once the pointer hand is out of the way
            if self.state == "armed" and self.target is not None:
                far = p is not None and np.linalg.norm(self.to_robot(p) - self.target) > CLEAR_DIST
                lost = p is None and now - self.pointer_seen > CLEAR_LOST_S
                if far or lost:
                    self.state = "moving"
                    self.worker.do(reach, self, self.target)
            return self.status()

    def on_pointer(self, now, p, hand, probe):
        """Hook for subclasses: called with every pointer update (lock held)."""

    # ---- registration
    def start_registration(self, why="", beep=""):
        if self.worker.busy and self.worker.state == "connecting":
            self.say("Waiting for the arm to connect.")
        self.gen += 1
        self.state, self.pairs, self.awaiting = "register", [], None
        self.say(why + f"Registration. The arm will stop at {len(self.reg_points)} spots. "
                 f"{self.reg_hint} and pinch each time.", beep)
        self.worker.do(go_reg_point, self, 0, self.gen)

    def pinch(self, p, hand=None):
        if self.state == "register":
            if self.awaiting is None:
                self.say("Wait, the arm is still moving.", "error")
            elif p is None:
                self.say("Your pointer hand is not tracked. Try again.", "error")
            else:
                i = self.awaiting
                self.pairs.append((np.asarray(p, float), self.robot_spot))
                self.awaiting = None
                if len(self.pairs) < len(self.reg_points):
                    self.say("Got it.", "ok")
                    self.worker.do(go_reg_point, self, i + 1, self.gen)
                else:
                    self.finish_registration()
        elif self.state == "ready":
            self.ready_pinch(p, hand)
        elif self.state == "armed":
            self.target, self.state = None, "ready"
            self.say("Cancelled.", "error")
        elif self.state == "moving":
            self.say("The arm is moving.")
        else:
            self.other_pinch(p, hand)

    def other_pinch(self, p, hand):
        """Hook for subclasses with more states."""

    def ready_pinch(self, p, hand):
        """Reach: lock the fingertip as the target; the arm goes once the hand is pulled back."""
        if p is None:
            self.say("Your pointer hand is not tracked.", "error")
            return
        target = self.to_robot(p)
        if target[2] < MIN_Z:
            target[2] = MIN_Z
        if not self.reachable(target):
            self.say("Out of reach. Try closer to the arm.", "error")
            return
        self.target, self.state = target, "armed"
        self.say("Locked. Pull your hand back.", "ok")

    def finish_registration(self):
        P = np.array([q for q, _ in self.pairs])
        Q = np.array([r for _, r in self.pairs])
        R, t = fit_rigid(P, Q)
        err = np.linalg.norm((P @ R.T + t) - Q, axis=1)
        print(f"registration errors per spot (mm): {np.round(err * 1000, 1).tolist()}", flush=True)
        if err.max() > REG_MAX_ERR:
            self.start_registration(f"Too loose, one touch was {err.max() * 100:.0f} centimetres off. "
                                    "Touch the very tip each time. ", "error")
            return
        self.R, self.t = R, t
        self.reg_err_mm, self.reg_time = float(err.mean() * 1000), time.monotonic()
        CALIB_FILE.write_text(json.dumps({
            "R": R.tolist(), "t": t.tolist(), "quest_points": P.tolist(), "robot_points": Q.tolist(),
            "error_mm": np.round(err * 1000, 1).tolist(), "made": time.strftime("%Y-%m-%d %H:%M")},
            indent=2), encoding="utf-8")
        self.state = "moving"
        self.say(f"Registered. Average error {err.mean() * 1000:.0f} millimetres. " + self.ready_hint, "done")
        self.worker.do(fold_back_then_ready, self)

    def reachable(self, xyz):
        seed = dict(shoulder_pan=0, shoulder_lift=-30, elbow_flex=40, wrist_flex=60, wrist_roll=0)
        return self.kin.solve(xyz, seed, limits=self.limits, target_pitch=None)[1]["ok"]


# ---- arm jobs (run in the arm thread)
def go_reg_point(arm, ctl, i, gen):
    if gen != ctl.gen:  # a newer registration (or exit) replaced this one
        return
    ctl.worker.state = f"registration spot {i + 1}"
    try:
        try:
            arm.go(ctl.reg_points[i], ctl.reg_pitch)
        except ValueError:
            if ctl.reg_pitch is None:
                raise
            arm.go(ctl.reg_points[i], None)  # straight down out of reach here: let it tilt
    except ValueError as e:
        ctl.say(f"Spot {i + 1} is out of reach for the arm. Stopping registration.", "error")
        print(e, flush=True)
        return
    time.sleep(arm.settle)
    with ctl.lock:
        if gen != ctl.gen:
            return
        ctl.robot_spot = arm.tip()[:3, 3]  # where the tip really is, by the encoders
        ctl.awaiting = i
    ctl.say(f"Spot {i + 1}. {ctl.reg_hint} and pinch.")


def fold_back(arm):
    from desk_pointing import lift_clear
    lift_clear(arm)
    arm.go_joints(arm.initial, 2.5)


def fold_back_then_ready(arm, ctl):
    fold_back(arm)
    with ctl.lock:
        ctl.state = "ready"


def reach(arm, ctl, target):
    from desk_pointing import lift_clear
    ctl.say(f"Going to x {target[0] * 100:.0f}, y {target[1] * 100:.0f}, height {target[2] * 100:.0f} centimetres.")
    try:
        arm.go(target, None)
        time.sleep(HOLD_S)
        lift_clear(arm)
        arm.go_joints(arm.initial, 2.5)
        ctl.say("Done. Point and pinch again.", "done")
    except ValueError as e:
        ctl.say("I could not reach that.", "error")
        print(e, flush=True)
    with ctl.lock:
        ctl.target, ctl.state = None, "ready"


# ---- web server
def make_handler(ctl):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(HERE / "page"), **kw)

        def log_message(self, fmt, *args):
            pass

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            super().end_headers()

        def send_json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/api/status":
                return self.send_json(ctl.status())
            return super().do_GET()

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except json.JSONDecodeError:
                return self.send_json({"ok": False, "error": "bad JSON"}, 400)
            if self.path == "/api/pointer":
                return self.send_json(ctl.pointer_update(body.get("p"), body.get("hand"), body.get("probe")))
            if self.path == "/api/event":
                return self.send_json(ctl.event(body.get("type"), body.get("p"), body.get("hand")))
            return self.send_json({"ok": False, "error": "unknown endpoint"}, 404)

    return Handler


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
        adb_reverse(args.port)
    kin = SO101Kinematics()
    limits = combined_limits(kin, json.loads(arm_module.CALIBRATION.read_text(encoding="utf-8")))
    worker = ArmWorker(args.arm_port)
    worker.start()
    ctl = Controller(worker, kin, limits)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(ctl))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"headset: open http://localhost:{args.port} in the Quest browser, press Start  (Ctrl+C stops)", flush=True)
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
