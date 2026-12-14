"""Real hand motion from a Quest 3: desk calibration, take analysis and the quality check.

quest_server.py records takes from the headset; this module turns a take into a path on the desk
and decides whether it is good enough to play back in the simulation (hand_motion.py, later).

Coordinates: the headset reports positions in its own frame (metres, y up). Three fingertip
touches on the desk define the desk frame: origin at the first point, x towards the second
(towards where the robot stands), z up out of the desk. A take is then (t, x, y, z) of the wrist.

Kinds of take (what the person is asked to do with the object, sliding it on the desk):
    smooth    keep it moving smoothly, no stops
    stopgo    move, stop for a moment, move again (at least 3 stops)
    turns     move and change direction sharply (at least 3 sharp turns)
    handover  bring it towards the robot (+x), slow down and hold, take it back (at least 2 times)
"""
import numpy as np

KINDS = ["smooth", "stopgo", "turns", "handover"]

# Calibration: the three desk points
MIN_POINT_SPACING = 0.10  # m between any two points
MAX_TILT_DEG = 10.0  # the desk normal may tilt this much from the headset's "up"

# Quality thresholds. A first guess, to be tuned on the first real takes.
MIN_DURATION = 25.0  # s
MIN_COVERAGE = 0.95  # share of frames with a tracked wrist
MAX_DROPOUT = 0.2  # s, longest stretch without a tracked wrist
MAX_STEP = 0.03  # m between two tracked frames: more is a tracking glitch, not motion
MAX_HEIGHT_DEV = 0.02  # m from the median wrist height: more means the object left the desk
MAX_RADIUS = 0.12  # m from the start: the path must fit the robot's workspace around the cube
MIN_RMS_SPEED = 0.01  # m/s: the object has to actually move

# Motion analysis
RESAMPLE_HZ = 100
SMOOTH_S = 0.2  # moving-average window, applied twice (a triangular filter) before differentiating. Once
# with 0.1 s made the acceleration of a 0.13 m/s^2 circle read 0.5 from 0.3 mm tracking noise; this reads
# it within ~15% up to 1 mm noise. The price: spikes shorter than ~0.2 s are rounded off (peaks read low).
PAUSE_SPEED = 0.01  # m/s: slower than this ...
PAUSE_MIN_S = 0.3  # ... for this long is a stop
TURN_SPEED = 0.03  # m/s: only measure direction while moving at least this fast
TURN_DEG = 90.0  # a heading change this large ...
TURN_WINDOW_S = 0.5  # ... within this time is a sharp turn
HANDOVER_APPROACH = 0.03  # m towards the robot (+x) in the HANDOVER_LOOKBACK_S before a stop
HANDOVER_LOOKBACK_S = 1.5
SIM_ACCEL = 0.5  # m/s^2: predict.ACCEL_STD, what the Kalman filter was built for (reported, not checked)

KIND_RULES = {"smooth": "at most 1 stop", "stopgo": "at least 3 stops", "turns": "at least 3 sharp turns",
              "handover": "at least 2 approaches towards the robot that end in a stop"}


class CalibrationError(ValueError):
    pass


def desk_frame(p0, p1, p2):
    """(origin, R) from three desk points in headset coordinates; R's columns are the desk axes.
    A desk point p maps to R.T @ (p - origin)."""
    p0, p1, p2 = (np.asarray(p, float) for p in (p0, p1, p2))
    for a, b, name in ((p0, p1, "1 and 2"), (p0, p2, "1 and 3"), (p1, p2, "2 and 3")):
        if np.linalg.norm(a - b) < MIN_POINT_SPACING:
            raise CalibrationError(f"points {name} are closer than {MIN_POINT_SPACING * 100:.0f} cm: spread them out")
    x = (p1 - p0) / np.linalg.norm(p1 - p0)
    n = np.cross(p1 - p0, p2 - p0)
    if np.linalg.norm(n) < 1e-6 * np.linalg.norm(p1 - p0) * np.linalg.norm(p2 - p0) + 1e-12:
        raise CalibrationError("the three points lie on one line: put the third one off to the side")
    n /= np.linalg.norm(n)
    if n[1] < 0:  # headset y is up; the desk normal must point up too
        n = -n
    tilt = np.degrees(np.arccos(np.clip(n[1], -1, 1)))
    if tilt > MAX_TILT_DEG:
        raise CalibrationError(f"the points define a plane tilted {tilt:.0f} deg: touch the desk surface itself")
    x = x - n * (x @ n)  # in the plane exactly
    x /= np.linalg.norm(x)
    return p0, np.column_stack([x, np.cross(n, x), n])


def to_desk(points, origin, R):
    """Headset positions (N, 3) to desk coordinates (N, 3)."""
    return (np.asarray(points, float) - origin) @ R


def dropouts(t, tracked):
    """Longest time (s) without a tracked frame, measured between tracked frames (and the ends)."""
    t, tracked = np.asarray(t, float), np.asarray(tracked, bool)
    if not tracked.any():
        return t[-1] - t[0] if len(t) else 0.0
    good = t[tracked]
    edges = np.concatenate([[t[0]], good, [t[-1]]])
    return float(np.max(np.diff(edges)))


def resample(t, xyz, hz=RESAMPLE_HZ):
    """Linear interpolation of the tracked frames onto a uniform clock."""
    ts = np.arange(t[0], t[-1], 1 / hz)
    return ts, np.column_stack([np.interp(ts, t, xyz[:, k]) for k in range(xyz.shape[1])])


def smooth(x, hz=RESAMPLE_HZ, window_s=SMOOTH_S, passes=2):
    n = max(1, int(round(window_s * hz)))
    kernel = np.ones(n) / n
    for _ in range(passes):
        pad = np.pad(x, ((n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
        x = np.column_stack([np.convolve(pad[:, k], kernel, mode="valid") for k in range(x.shape[1])])
    return x


def runs(mask):
    """(start, end) index pairs of the True stretches, end exclusive."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def motion(t, xy, hz=RESAMPLE_HZ):
    """Speed and acceleration of a uniformly sampled, smoothed desk path."""
    v = np.gradient(xy, 1 / hz, axis=0)
    a = np.gradient(v, 1 / hz, axis=0)
    return v, np.linalg.norm(v, axis=1), np.linalg.norm(a, axis=1)


def find_pauses(t, speed):
    """Start and end times of the stops (slower than PAUSE_SPEED for PAUSE_MIN_S or longer)."""
    return [(t[s], t[e - 1]) for s, e in runs(speed < PAUSE_SPEED) if t[e - 1] - t[s] >= PAUSE_MIN_S]


def count_turns(t, v, speed):
    """Sharp turns: the direction of travel changes by TURN_DEG within TURN_WINDOW_S while moving."""
    hz = 1 / (t[1] - t[0])
    lag = max(1, int(round(TURN_WINDOW_S * hz)))
    heading = np.arctan2(v[:, 1], v[:, 0])
    turns, k = 0, lag
    while k < len(t):
        if speed[k] > TURN_SPEED and speed[k - lag] > TURN_SPEED:
            change = abs((heading[k] - heading[k - lag] + np.pi) % (2 * np.pi) - np.pi)
            if np.degrees(change) > TURN_DEG:
                turns += 1
                k += lag  # one turn is counted once
                continue
        k += 1
    return turns


def count_approaches(t, xy, pauses):
    """Stops that come right after moving towards the robot (+x)."""
    n = 0
    for start, _ in pauses:
        i = np.searchsorted(t, start)
        j = np.searchsorted(t, start - HANDOVER_LOOKBACK_S)
        if i > j and xy[i, 0] - xy[j:i, 0].min() >= HANDOVER_APPROACH:
            n += 1
    return n


def check_take(t, tracked, wrist_desk, kind):
    """Quality report of one take: {'good': bool, 'problems': [str], 'metrics': {...}}.
    t (s), tracked (bool per frame), wrist_desk (N, 3) desk coordinates (rows ignored where untracked)."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; choose from {KINDS}")
    t, tracked, wrist = np.asarray(t, float), np.asarray(tracked, bool), np.asarray(wrist_desk, float)
    problems, m = [], {}
    m["duration_s"] = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    m["frames"] = int(len(t))
    m["frame_hz"] = (len(t) - 1) / m["duration_s"] if m["duration_s"] > 0 else 0.0
    m["coverage"] = float(tracked.mean()) if len(t) else 0.0
    m["longest_dropout_s"] = dropouts(t, tracked) if len(t) else 0.0
    if m["duration_s"] < MIN_DURATION:
        problems.append(f"too short: {m['duration_s']:.0f} s, record at least {MIN_DURATION:.0f} s")
    if tracked.sum() < 10:
        problems.append("the wrist was almost never tracked: keep your hand in front of the headset")
        return dict(good=False, problems=problems, metrics=m)
    if m["coverage"] < MIN_COVERAGE:
        problems.append(f"the wrist was tracked in only {100 * m['coverage']:.0f}% of frames "
                        f"(need {100 * MIN_COVERAGE:.0f}%): keep your hand in front of the headset")
    if m["longest_dropout_s"] > MAX_DROPOUT:
        k = np.argmax(np.diff(np.concatenate([[t[0]], t[tracked], [t[-1]]])))
        at = np.concatenate([[t[0]], t[tracked]])[k] - t[0]
        problems.append(f"tracking dropped for {m['longest_dropout_s']:.1f} s at {at:.0f} s: "
                        "your hand probably left the headset's view")

    tt, p = t[tracked], wrist[tracked]
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    m["jumps"] = int((steps > MAX_STEP).sum())
    if m["jumps"]:
        at = tt[1:][steps > MAX_STEP][0] - t[0]
        problems.append(f"{m['jumps']} tracking jump(s) over {MAX_STEP * 100:.0f} cm, first at {at:.0f} s: "
                        "probably the object hid your fingers; hold it so the back of the hand faces the headset")
    height = p[:, 2] - np.median(p[:, 2])
    m["height_dev_cm"] = float(100 * np.abs(height).max())
    if m["height_dev_cm"] > 100 * MAX_HEIGHT_DEV:
        at = tt[np.argmax(np.abs(height))] - t[0]
        problems.append(f"the hand rose or sank {m['height_dev_cm']:.0f} cm at {at:.0f} s: keep the object "
                        "sliding on the desk")
    radius = np.linalg.norm(p[:, :2] - p[0, :2], axis=1)
    m["max_radius_cm"] = float(100 * radius.max())
    if radius.max() > MAX_RADIUS:
        problems.append(f"the object went {m['max_radius_cm']:.0f} cm from where it started "
                        f"(max {MAX_RADIUS * 100:.0f}): stay within the taped area")

    ts, xy = resample(tt, p[:, :2])
    xy = smooth(xy)
    v, speed, accel = motion(ts, xy)
    pauses = find_pauses(ts, speed)
    m.update(rms_speed_cm_s=float(100 * np.sqrt(np.mean(speed ** 2))), peak_speed_cm_s=float(100 * speed.max()),
             accel_p95=float(np.percentile(accel, 95)), accel_peak=float(accel.max()),
             above_sim_accel=float(np.mean(accel > SIM_ACCEL)), pauses=len(pauses),
             turns=count_turns(ts, v, speed), approaches=count_approaches(ts, xy, pauses))
    if m["rms_speed_cm_s"] < 100 * MIN_RMS_SPEED:
        problems.append("the object hardly moved: keep it moving")
    rule_ok = {"smooth": m["pauses"] <= 1, "stopgo": m["pauses"] >= 3, "turns": m["turns"] >= 3,
               "handover": m["approaches"] >= 2}[kind]
    if not rule_ok:
        found = {"smooth": f"{m['pauses']} stops", "stopgo": f"{m['pauses']} stops",
                 "turns": f"{m['turns']} sharp turns", "handover": f"{m['approaches']} approaches"}[kind]
        problems.append(f"doesn't look like a '{kind}' take: needs {KIND_RULES[kind]}, found {found}")
    return dict(good=not problems, problems=problems, metrics=m)


def summary(report):
    """One or two sentences for the person wearing the headset."""
    m = report["metrics"]
    if report["good"]:
        text = "Good take."
    else:
        text = "Redo: " + report["problems"][0] + "."
        if len(report["problems"]) > 1:
            text += f" ({len(report['problems']) - 1} more problem(s) in the report.)"
    if "peak_speed_cm_s" in m:
        text += (f" Peak speed {m['peak_speed_cm_s']:.0f} cm/s, acceleration p95 {m['accel_p95']:.2f} m/s^2"
                 f" (the simulation was built for {SIM_ACCEL} m/s^2).")
    return text
