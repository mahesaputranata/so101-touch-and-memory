"""Air model: what "free air" looks like, so the arm can tell when something is NOT air (your hand).

Anomaly detection (one-class): from the FREE-air descents of approach_probe.py, learn the mean of a
few signals and how they vary together (covariance). During a descent, every 20 ms the guard asks:
how unusual is the current combination? That is the Mahalanobis distance - a z-score in several
dimensions. Unusual for HITS_NEEDED samples in a row = contact.

ONE-SIDED (default since the Dec 12 blind test): contact only pushes one way - the tip is held
back (tip lag UP) and the wrist is pushed (J4 load UP). The first, two-sided version flagged
"unusual in ANY direction": in blind trial 5 (air) both signals were LOWER than normal air (the arm
was lighter, the opposite of a push) and it said "hand". Now each signal only counts when it moves
in its contact direction (DIRECTIONS: +1 up, -1 down, 0 either way), as a one-sided z-score:
    score = sqrt( sum_i max(0, dir_i * (x_i - mean_i) / sd_i)^2 )

Why model air and not the hand: air data is free (no helper needed) and the same every time; a hand
is different every time (soft, hard, where, or not a hand at all). The robot only needs "normal".

Signals are the CSV column names, e.g. resid_mm (tip lag minus the free-air reference) and
dload_J4_wrist_flex (change in the wrist's load). Each is smoothed over the last SMOOTH samples
(the servo ripple), and only samples after the reference window are used.

Fit (from the project folder):
    .venv-lerobot\\Scripts\\python.exe 9_collision\\air_model.py 9_collision\\results\\approach_v2_*.csv
    .venv-lerobot\\Scripts\\python.exe 9_collision\\air_model.py <csv...> --features resid_mm dload_J4_wrist_flex dlag_J2_shoulder_lift
It prints an honest check (fit on all spots but one, test on the one left out) and saves
9_collision\\air_model.json, which guard.py then uses.
"""

import argparse
import glob
import json
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "air_model.json"
DEFAULT_FEATURES = ("resid_mm", "dload_J4_wrist_flex")
DIRECTIONS = {"resid_mm": +1, "tip_lag_mm": +1, "dload_J4_wrist_flex": +1}  # others: 0 = either way
SMOOTH = 5            # samples (100 ms): average over the servo ripple
MIN_TRAVEL_MM = 10.5  # only after the reference window
HITS_NEEDED = 3
MARGIN = 1.1          # threshold = worst free-air run x MARGIN


class AirModel:
    def __init__(self, features, mean, cov, threshold, smooth=SMOOTH, one_sided=False, directions=None, **info):
        self.features = list(features)
        self.mean = np.asarray(mean, float)
        self.cov = np.atleast_2d(np.asarray(cov, float))
        self.cov_inv = np.linalg.inv(self.cov)
        self.sd = np.sqrt(np.diag(self.cov))
        self.threshold = float(threshold)
        self.smooth = int(smooth)
        self.one_sided = bool(one_sided)  # old model files (two-sided) load as they were
        self.directions = np.asarray(directions if directions is not None
                                     else [DIRECTIONS.get(f, 0) for f in self.features], float)
        self.info = info

    def score(self, x):
        """How unusual one feature vector (or rows of them) is compared with air.
        one-sided: z-scores counted only in each signal's contact direction; two-sided: Mahalanobis."""
        z = np.atleast_2d(np.asarray(x, float)) - self.mean
        if self.one_sided:
            u = z / self.sd
            u = np.where(self.directions > 0, np.clip(u, 0, None),
                         np.where(self.directions < 0, np.clip(-u, 0, None), np.abs(u)))
            d = np.sqrt((u ** 2).sum(1))
        else:
            d = np.sqrt(np.einsum("ij,jk,ik->i", z, self.cov_inv, z))
        return d if d.size > 1 else float(d[0])

    def to_dict(self):
        return dict(features=self.features, mean=self.mean.tolist(), cov=self.cov.tolist(),
                    threshold=self.threshold, smooth=self.smooth, one_sided=self.one_sided,
                    directions=self.directions.tolist(), **self.info)

    def save(self, path=MODEL_PATH):
        Path(path).write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path=MODEL_PATH):
        path = Path(path)
        return cls(**json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None


# ---------- fitting ----------
def read_runs(paths):
    """{(file, run): DataFrame} with smoothed features, only after the reference window."""
    import pandas as pd
    runs = {}
    for p in paths:
        d = pd.read_csv(p)
        for run, x in d.groupby("run"):
            runs[(Path(p).name, run)] = x.reset_index(drop=True)
    return runs


def prepared(x, features):
    x = x[x["travel_mm"] >= MIN_TRAVEL_MM].copy()
    for f in features:
        x[f] = x[f].astype(float).rolling(SMOOTH, min_periods=1).mean()
    return x.dropna(subset=list(features))


def fit(runs, features, one_sided=True):
    X = np.vstack([prepared(x, features)[features].values for x in runs.values()])
    mean, cov = X.mean(0), np.atleast_2d(np.cov(X.T))
    model = AirModel(features, mean, cov, threshold=1.0, one_sided=one_sided)
    worst = max(sustained_max(model.score(prepared(x, features)[features].values)) for x in runs.values())
    model.threshold = worst * MARGIN
    return model


def sustained_max(scores, n=HITS_NEEDED):
    """Highest level the score stayed above for n samples in a row (what the detector reacts to)."""
    s = np.atleast_1d(scores)
    if len(s) < n:
        return 0.0
    return float(max(s[i:i + n].min() for i in range(len(s) - n + 1)))


def first_hit(x, model):
    s = np.atleast_1d(model.score(x[model.features].values))
    over = s > model.threshold
    for i in range(HITS_NEEDED - 1, len(s)):
        if over[i - HITS_NEEDED + 1:i + 1].all():
            return float(x["travel_mm"].values[i])
    return None


def leave_one_spot_out(runs, features, one_sided=True):
    free = {k: x for k, x in runs.items() if x["mode"].iloc[0] == "free"}
    spots = sorted({x["spot"].iloc[0] for x in runs.values()})
    fa, felt, missed = 0, [], 0
    for sp in spots:
        train = {k: x for k, x in free.items() if x["spot"].iloc[0] != sp}
        if not train:
            continue
        m = fit(train, features, one_sided)
        for k, x in runs.items():
            if x["spot"].iloc[0] != sp:
                continue
            h = first_hit(prepared(x, features), m)
            if x["mode"].iloc[0] == "free":
                fa += h is not None
            elif h is None:
                missed += 1
            else:
                felt.append(h)
    n_free = sum(1 for x in runs.values() if x["mode"].iloc[0] == "free")
    n_contact = len(runs) - n_free
    return dict(false_alarms=f"{fa}/{n_free}", felt=f"{len(felt)}/{n_contact}",
                median_felt_at_mm=float(np.median(felt)) if felt else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="+", help="approach_v2_*.csv files (wildcards ok)")
    parser.add_argument("--features", nargs="+", default=list(DEFAULT_FEATURES))
    parser.add_argument("--out", default=str(MODEL_PATH))
    parser.add_argument("--two-sided", action="store_true", help="old scoring: unusual in any direction")
    args = parser.parse_args()

    paths = sorted({p for pat in args.csv for p in glob.glob(pat)})
    runs = read_runs(paths)
    free = {k: x for k, x in runs.items() if x["mode"].iloc[0] == "free"}
    print(f"{len(paths)} file(s): {len(free)} free-air runs, {len(runs) - len(free)} contact runs; "
          f"features {args.features}")
    one_sided = not args.two_sided
    print(f"scoring: {'one-sided, directions ' + str({f: DIRECTIONS.get(f, 0) for f in args.features}) if one_sided else 'two-sided (Mahalanobis)'}")
    check = leave_one_spot_out(runs, args.features, one_sided)
    print(f"honest check (fit without one spot, test on it): false alarms {check['false_alarms']}, "
          f"contacts felt {check['felt']}, median at {check['median_felt_at_mm']} mm of travel")
    model = fit(free, args.features, one_sided)
    model.info = dict(fitted=time.strftime("%Y-%m-%d %H:%M"), files=[Path(p).name for p in paths],
                      n_free_runs=len(free), check=check)
    model.save(args.out)
    print(f"air mean {np.round(model.mean, 2).tolist()}, threshold {model.threshold:.2f} "
          f"(worst free run x{MARGIN}) -> {args.out}")


if __name__ == "__main__":
    main()
