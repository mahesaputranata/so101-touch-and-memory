"""Blind test: can the arm feel when it touches something? You decide, it guesses, the script scores it.

Scope (guard chapter): CONTACT vs AIR only. It does not try to tell a hand from a ball - that is a
job for context (expected grasp height), the gripper's own touch, or a camera.

For each trial the arm moves freely to a position (hovering 4 cm above a target), then waits.
YOU decide in secret: your hand under the gripper (palm, fingers, side - anywhere about 1-3 cm
below it), an object (e.g. the ball), or nothing. Aim for about HALF AIR, mixed up. Keep your hand
well away on air trials. Press Enter. The arm comes down slowly (2 cm/s, J2+J3 torque-limited) with
the collision guard on and says CONTACT (it stopped) or AIR (it reached the bottom).
Then you type what it really was: h = hand, o = object, a = air. Correct = contact for h and o,
air for a. At the end: a score table, and every sample saved for analysis.

The positions are NOT the probe's training spots, so this also tests whether the air model works
in places it has never seen.

Run (from the project folder, arm folded; fit the air model first with air_model.py):
    .venv-lerobot\\Scripts\\python.exe 9_collision\\blind_test.py
    .venv-lerobot\\Scripts\\python.exe 9_collision\\blind_test.py --trials 10 --detect lag
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import guard  # noqa: E402  (also puts 3_wrist_pose, 4_ik, 7_grasp on the path)
from arm import Arm  # noqa: E402

POSITIONS = [  # (target tip xyz in m, gripper pitch) - between and beside the probe's training spots
    ((0.18, 0.03, 0.04), 90),
    ((0.24, -0.03, 0.04), 90),
    ((0.19, 0.08, 0.045), 90),
    ((0.25, 0.04, 0.05), 80),
    ((0.15, -0.05, 0.04), 90),
]
HOVER = 0.04
BELOW = 0.01  # aim 1 cm below the target: with no hand it ends ~3 cm above the desk (desk = 2.2 cm)


def ask(prompt, options):
    while True:
        a = input(prompt).strip().lower()
        if a in options:
            return a
        print(f"    please type one of: {', '.join(options)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="COM3")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--detect", default=None, choices=("model", "lag"),
                        help="detector to test (default: the air model if fitted, else lag)")
    parser.add_argument("--seed", type=int, default=None, help="shuffle the positions (default: fixed order)")
    args = parser.parse_args()

    model = guard.air_model()
    detect = args.detect or ("model" if model is not None else "lag")
    if detect == "model" and model is None:
        raise SystemExit("No air model yet: run 9_collision\\air_model.py on your probe CSVs first.")
    print(f"detector: {detect}" + (f" (features {model.features}, threshold {model.threshold:.2f}, "
                                   f"fitted {model.info.get('fitted')})" if detect == "model" else
                                   f" (tip lag > {guard.LAG_MM} mm)"))
    order = list(POSITIONS)
    if args.seed is not None:
        random.Random(args.seed).shuffle(order)
    trials = [order[i % len(order)] for i in range(args.trials)]

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    rows, results = [], []
    with Arm(port=args.port, verbose=False) as arm:
        for k, (xyz, pitch) in enumerate(trials, 1):
            xyz = np.asarray(xyz, float)
            try:
                arm.go(xyz + [0, 0, HOVER], pitch, move_time=1.5, correct=1)
            except ValueError as e:
                print(f"  trial {k}: skip, {e}")
                continue
            hover_goal = dict(arm.goal)
            q, info = arm.solve(xyz - [0, 0, BELOW], pitch)
            if not info["ok"]:
                print(f"  trial {k}: skip, out of reach at pitch {pitch}")
                continue
            print(f"\n== trial {k}/{len(trials)} at {np.round(xyz * 100, 1).tolist()} cm, pitch {pitch}")
            input("   Hand, object or nothing - your secret choice. Enter to start... ")
            log = []
            res = guard.descend(arm, dict(arm.goal, **q), detect=detect, log=log)
            guess = "contact" if res["hit"] else "air"
            detail = (f"stopped after {res['travel_mm']:.0f} mm ({res['why']}"
                      + (f", score {res['score']} > {res['threshold']}" if res.get("score") is not None else "")
                      + ")") if res["hit"] else (
                      f"reached the bottom; highest score {res.get('max_score')} (threshold {res.get('threshold')})"
                      if detect == "model" else "reached the bottom")
            print(f"   ARM SAYS: {guess.upper()}  - {detail}")
            truth = {"h": "hand", "o": "object", "a": "air"}[
                ask("   What was it really? h = hand, o = object, a = air: ", ("h", "o", "a"))]
            ok = (truth != "air") == (guess == "contact")
            print("   " + ("correct" if ok else "WRONG" + (" (false alarm)" if guess == "contact" else " (missed it)")))
            note = input("   note (optional, Enter to skip): ").strip()
            results.append(dict(trial=k, xyz=xyz.round(3).tolist(), pitch=pitch, truth=truth, guess=guess,
                                correct=ok, travel_mm=res["travel_mm"], why=res.get("why"),
                                score=res.get("score"), max_score=res.get("max_score"),
                                threshold=res.get("threshold"), resid_mm=res.get("resid_mm"), note=note))
            for r in log:
                rows.append(dict(trial=k, truth=truth, guess=guess, scoring="one-sided" if model is not None and model.one_sided else "two-sided", spot=str(xyz.round(3).tolist()), pitch=pitch, **r))
            time.sleep(0.3)
            arm.go_joints(hover_goal, 1.0)
        arm.go_joints(arm.initial, 2.5)

    if not results:
        return
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with (out / f"blind_{stamp}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    summary = dict(time=stamp, detector=detect, model=None if model is None or detect != "model" else model.to_dict(),
                   trials=results)
    (out / f"blind_{stamp}.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    def count(t, g):
        return sum(1 for r in results if r["truth"] == t and r["guess"] == g)
    n_ok = sum(r["correct"] for r in results)
    print(f"\n== score: {n_ok}/{len(results)} correct   (detector: {detect})")
    print("                  arm said CONTACT   arm said AIR")
    for t in ("hand", "object", "air"):
        tag = "   (false alarm = left column)" if t == "air" else "   (missed = right column)"
        print(f"  really {t:7s}        {count(t, 'contact'):5d}            {count(t, 'air'):5d}{tag}")
    for t in ("hand", "object"):
        felt = [r["travel_mm"] for r in results if r["truth"] == t and r["guess"] == "contact"]
        if felt:
            print(f"  {t} felt after {np.median(felt):.0f} mm of travel (median)")
    print(f"  saved: results/blind_{stamp}.json and .csv")


if __name__ == "__main__":
    main()
