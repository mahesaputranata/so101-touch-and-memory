"""Record real hand motion with a Quest 3 (hand tracking in the headset's browser, WebXR).

The headset opens a page served by this script, tracks the hand that slides an object on the desk,
and streams the joint positions here. The other hand is a pinch button: pinch to start a take,
pinch again to stop it. Each take is checked right away (hand_recording.check_take) and saved,
good or bad, with its report; the headset beeps and reads out the verdict.

One-time setup:
    1. Developer mode on the Quest (Meta Horizon phone app -> Devices -> Developer mode).
    2. sudo apt install android-tools-adb; plug in the headset, allow USB debugging inside it,
       then `adb devices` must list it.
    3. Hand tracking on (headset: Settings -> Movement tracking -> Hand tracking).

Each session:
    python quest_server.py --kind smooth --adb    # --adb runs `adb reverse` so the headset reaches us
    In the headset's browser open http://localhost:8000, press Start.
    Calibrate: touch 3 tape marks on the desk with the moving hand's index finger, pinching with the
    other hand at each: 1 = origin (where the cube starts), 2 = towards the robot (>= 10 cm away),
    3 = off to the side. Then record takes. Exiting the session or re-centring the headset
    clears the calibration.

Results: recordings/quest/<session>/take_NNN_<kind>.csv (+ .json report), session.csv
"""
import argparse
import csv
import json
import subprocess
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

import hand_recording as hr

ROOT = Path(__file__).resolve().parent
PAGE_DIR = ROOT / "quest"
OUT = ROOT / "recordings" / "quest"
JOINTS = {"wrist": 7, "palm": 3, "index": 3, "thumb": 3}  # joint -> values per frame (wrist: position + quaternion)
COLUMNS = (["t", "tracked"] + [f"wrist_{c}" for c in ("x", "y", "z", "qx", "qy", "qz", "qw")]
           + [f"{j}_{c}" for j in ("palm", "index", "thumb") for c in "xyz"] + ["desk_x", "desk_y", "desk_z"])


class Recorder:
    """Session state: calibrating -> idle <-> recording. Thread-safe; every method returns a status dict."""

    def __init__(self, out_dir, kind):
        if kind not in hr.KINDS:
            raise ValueError(f"unknown kind {kind!r}; choose from {hr.KINDS}")
        self.out_dir, self.kind = Path(out_dir), kind
        self.lock = threading.Lock()
        self.take = len(list(self.out_dir.glob("take_*.json"))) if self.out_dir.exists() else 0
        self.last = None
        self.reset_calibration()

    def reset_calibration(self):
        self.state, self.points, self.desk, self.frames = "calibrating", [], None, []

    def status(self, **extra):
        return dict(state=self.state, kind=self.kind, calib_points=len(self.points), takes=self.take, **extra)

    def event(self, kind, **body):
        with self.lock:
            handler = {"session_start": self._session_start, "calib_point": self._calib_point,
                       "start": self._start, "stop": self._stop, "exit": self._exit,
                       "recalibrate": self._exit}.get(kind)
            if handler is None:
                return self.status(ok=False, error=f"unknown event {kind!r}")
            return handler(**body)

    def _session_start(self, **_):
        self.reset_calibration()
        return self.status(ok=True)

    def _exit(self, **_):
        dropped = self.state == "recording"
        self.reset_calibration()
        return self.status(ok=True, dropped_take=dropped)

    def _calib_point(self, p=None, **_):
        if self.state != "calibrating":
            return self.status(ok=False, error="not calibrating")
        if p is None or len(p) != 3:
            return self.status(ok=False, error="no fingertip position: is the moving hand tracked?")
        self.points.append([float(v) for v in p])
        if len(self.points) < 3:
            return self.status(ok=True)
        try:
            self.desk = hr.desk_frame(*self.points)
        except hr.CalibrationError as e:
            self.points = []
            return self.status(ok=False, error=f"calibration failed, start again: {e}")
        self.state = "idle"
        return self.status(ok=True)

    def _start(self, **_):
        if self.state != "idle":
            return self.status(ok=False, error=f"can't start while {self.state}")
        self.state, self.frames = "recording", []
        return self.status(ok=True)

    def add_frames(self, frames):
        with self.lock:
            if self.state != "recording":
                return self.status(ok=False, error="not recording")
            self.frames.extend(frames)
            return self.status(ok=True, frames=len(self.frames))

    def _stop(self, **_):
        if self.state != "recording":
            return self.status(ok=False, error="not recording")
        self.state = "idle"
        self.take += 1
        report = self._save(self.frames)
        self.frames, self.last = [], report
        return self.status(ok=True, report=report)

    def _save(self, frames):
        """Write the take and its report; returns the report."""
        rows = [frame_row(f) for f in frames]
        if rows:
            raw = np.array(rows, float)
        else:
            raw = np.zeros((0, len(COLUMNS) - 3))
        tracked = raw[:, 1] > 0.5 if len(raw) else np.zeros(0, bool)
        origin, R = self.desk
        desk = np.full((len(raw), 3), np.nan)
        if tracked.any():
            desk[tracked] = hr.to_desk(raw[tracked, 2:5], origin, R)
        if len(raw) >= 2:
            report = hr.check_take(raw[:, 0], tracked, np.nan_to_num(desk), self.kind)
        else:
            report = dict(good=False, problems=["no frames arrived: is the page sending?"], metrics={})
        name = f"take_{self.take:03d}_{self.kind}"
        report.update(take=self.take, kind=self.kind, file=f"{name}.csv", summary=hr.summary(report),
                      recorded_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                      calibration=dict(points=self.points, origin=origin.tolist(), R=R.tolist()))
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with open(self.out_dir / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            for r, d in zip(raw, desk):
                w.writerow([f"{v:.6f}" for v in r[:1]] + [int(r[1])]
                           + ["" if np.isnan(v) else f"{v:.6f}" for v in [*r[2:], *d]])
        (self.out_dir / f"{name}.json").write_text(json.dumps(report, indent=2))
        index = self.out_dir / "session.csv"
        new = not index.exists()
        with open(index, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["take", "kind", "good", "summary"])
            w.writerow([self.take, self.kind, int(report["good"]), report["summary"]])
        return report


def frame_row(f):
    """One frame from the page -> [t, tracked, wrist(7), palm(3), index(3), thumb(3)], NaN where missing."""
    row = [float(f["t"]), 0.0]
    for joint, n in JOINTS.items():
        v = f.get(joint)
        row += [float(x) for x in v] if v is not None and len(v) == n else [np.nan] * n
    row[1] = float(bool(f.get("tracked")) and not np.isnan(row[2]))
    return row


def make_handler(recorder, page_dir=PAGE_DIR):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(page_dir), **kw)

        def log_message(self, fmt, *args):  # keep the terminal for what matters
            pass

        def send_json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def end_headers(self):
            self.send_header("Cache-Control", "no-store")  # always the newest page while developing
            super().end_headers()

        def do_GET(self):
            if self.path == "/api/status":
                return self.send_json(recorder.status())
            if self.path == "/api/last":
                return self.send_json(recorder.last or {})
            return super().do_GET()

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except json.JSONDecodeError:
                return self.send_json({"ok": False, "error": "bad JSON"}, 400)
            if self.path == "/api/frames":
                return self.send_json(recorder.add_frames(body.get("frames", [])))
            if self.path == "/api/event":
                kind = body.pop("type", None)
                out = recorder.event(kind, **body)
                announce(kind, out)
                return self.send_json(out)
            if self.path in ("/api/hello", "/api/log"):
                print(f"[headset] {body.get('msg') or json.dumps(body)}", flush=True)
                return self.send_json({"ok": True})
            return self.send_json({"ok": False, "error": "unknown endpoint"}, 404)

    return Handler


def announce(kind, out):
    """What the terminal shows for each event."""
    if not out.get("ok"):
        print(f"[{kind}] {out.get('error')}", flush=True)
    elif kind == "calib_point":
        print(f"[calibration] point {out['calib_points']} of 3" + (" - calibrated" if out["state"] == "idle" else ""),
              flush=True)
    elif kind == "stop":
        print(f"[take {out['report']['take']}] {out['report']['summary']}", flush=True)
    else:
        print(f"[{kind}] state: {out['state']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=hr.KINDS, required=True, help="what the takes of this session show")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--session", help="session folder name (default: date and time); reuse one to continue it")
    parser.add_argument("--adb", action="store_true", help="run `adb reverse` so the headset reaches this server")
    args = parser.parse_args()
    out_dir = OUT / (args.session or time.strftime("%Y%m%d-%H%M%S"))
    recorder = Recorder(out_dir, args.kind)
    if args.adb:
        subprocess.run(["adb", "reverse", f"tcp:{args.port}", f"tcp:{args.port}"], check=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(recorder))
    print(f"recording '{args.kind}' takes into {out_dir}\nheadset: open http://localhost:{args.port}  (Ctrl+C stops)",
          flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
