"""Look for patterns in the arm's episodic memory (memory/episodes.jsonl).

    .venv-lerobot\\Scripts\\python.exe memory\\review.py                 # all tasks
    .venv-lerobot\\Scripts\\python.exe memory\\review.py --task handover --last 20

Prints: outcomes and reasons, success rate by area of the desk / by hand stillness / by
registration quality, how successes and failures differ in each feature, and your notes.
"""

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from episodes import ATTEMPTED, SUCCESS, EpisodicMemory  # noqa: E402


def rate(eps):
    tried = [e for e in eps if e["outcome"] in ATTEMPTED]
    ok = sum(e["outcome"] in SUCCESS for e in tried)
    return f"{ok}/{len(tried)}" + (f" ({ok / len(tried) * 100:.0f} %)" if tried else "")


def by_bins(eps, feature, edges, unit, scale=1.0):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        group = [e for e in eps if feature in e["features"] and lo <= e["features"][feature] * scale < hi]
        if group:
            rows.append(f"    {lo:g}-{hi:g} {unit}: {rate(group)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task")
    parser.add_argument("--last", type=int, help="only the last N episodes")
    args = parser.parse_args()

    eps = EpisodicMemory().load(args.task)
    if args.last:
        eps = eps[-args.last:]
    if not eps:
        print("no episodes yet")
        return
    print(f"{len(eps)} episodes, {eps[0]['start']} .. {eps[-1]['start']}")
    for task in sorted({e["task"] for e in eps}):
        te = [e for e in eps if e["task"] == task]
        print(f"\n== {task}: {len(te)} episodes, grab success {rate(te)}")
        print("  outcomes:", dict(Counter(e["outcome"] for e in te)))
        reasons = Counter(e["reason"] for e in te if e["outcome"] not in SUCCESS and e["reason"])
        if reasons:
            print("  failure reasons:", dict(reasons.most_common()))
        retried = [e for e in te if e.get("retries")]
        if retried:
            print(f"  needed a retry: {len(retried)}, of which held: {sum(e['outcome'] in SUCCESS for e in retried)}")
        tried = [e for e in te if e["outcome"] in ATTEMPTED]
        for title, rows in (
            ("by forward distance x", by_bins(tried, "x", list(range(10, 36, 4)), "cm", 100)),
            ("by side y (+ = robot's left)", by_bins(tried, "y", list(range(-16, 17, 4)), "cm", 100)),
            ("by hand stillness", by_bins(tried, "jitter_mm", [0, 2, 4, 6, 10, 100], "mm")),
            ("by registration error", by_bins(tried, "reg_err_mm", [0, 6, 9, 12, 15, 100], "mm")),
            ("by palm tilt", by_bins(tried, "tilt_deg", [0, 10, 20, 30, 45, 90], "deg")),
        ):
            if len(rows) > 1:
                print(f"  {title}:")
                print("\n".join(rows))
        good = [e for e in tried if e["outcome"] in SUCCESS]
        bad = [e for e in tried if e["outcome"] not in SUCCESS]
        if good and bad:
            print("  successes vs failures (mean):")
            for f in sorted({f for e in tried for f in e["features"] if isinstance(e["features"][f], (int, float))}):
                g = [e["features"][f] for e in good if f in e["features"]]
                b = [e["features"][f] for e in bad if f in e["features"]]
                if g and b:
                    print(f"    {f:12s} {np.mean(g):8.3f}  vs {np.mean(b):8.3f}")
            for f in ("touch_pos",):
                g = [e[f] for e in good if isinstance(e.get(f), (int, float))]
                b = [e[f] for e in bad if isinstance(e.get(f), (int, float))]
                if g and b:
                    print(f"    {f:12s} {np.mean(g):8.1f}  vs {np.mean(b):8.1f}")
        notes = [(e["start"], e["outcome"], n) for e in te for n in e["notes"]]
        if notes:
            print("  your notes:")
            for start, outcome, n in notes[-10:]:
                print(f"    {start} [{outcome}] {n}")


if __name__ == "__main__":
    main()
