"""Episodic memory for the arm: every attempt is one episode, kept forever in memory/episodes.jsonl.

An episode records
    where  - the target (robot frame, m) and the conditions (hand stillness, registration quality, ...)
    what   - the task ("handover", "desk_grasp"), the object, the settings used
    how    - a timeline of events (touch position and load, retries, re-aims, ...)
    result - outcome ("held", "missed", "dropped", ...) and the reason, worked out from the sensors,
             plus any note you type afterwards.

feel() gives the arm a "feeling" before it moves, without any learning step: it looks up the most
similar past attempts (nearest neighbours over the features) and turns their outcomes into a
success chance, how much evidence there is, and the most common reason for failing nearby.
With few episodes the feeling is weak, and feel() says so.

The file is append-only JSON lines (one record per line), so nothing is ever rewritten and the
log can be read by anything later (review.py, a notebook, an LLM).
"""

import json
from pathlib import Path
import threading
import time
import uuid

import numpy as np

PATH = Path(__file__).resolve().parent / "episodes.jsonl"

# how different two attempts must be in each feature to count as "not similar" (about 1 sigma)
SCALES = {"x": 0.02, "y": 0.02, "z": 0.02,          # m
          "jitter_mm": 3.0, "reg_err_mm": 5.0, "tilt_deg": 15.0}
# outcomes where the arm really tried to grab (aborts caused by the hand or by reach are kept
# in the log, but they say nothing about whether a grab here works)
ATTEMPTED = {"held", "missed", "dropped", "slipped"}
SUCCESS = {"held"}


class Episode:
    def __init__(self, memory, task, obj, features, settings):
        self.memory = memory
        self.record = dict(kind="episode", id=uuid.uuid4().hex[:8], task=task, object=obj,
                           start=time.strftime("%Y-%m-%d %H:%M:%S"), features=features,
                           settings=settings, events=[], feeling=None, outcome=None, reason="")
        self.t0 = time.monotonic()

    def event(self, name, **data):
        self.record["events"].append(dict(t=round(time.monotonic() - self.t0, 2), name=name, **_plain(data)))

    def finish(self, outcome, reason="", **data):
        self.record.update(outcome=outcome, reason=reason, duration_s=round(time.monotonic() - self.t0, 1),
                           **_plain(data))
        self.memory.append(self.record)
        self.memory.last_id = self.record["id"]
        return self.record


class EpisodicMemory:
    def __init__(self, path=PATH):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.last_id = None

    def start(self, task, obj, features, **settings):
        return Episode(self, task, obj, _plain(features), _plain(settings))

    def append(self, record):
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def note(self, text, episode_id=None):
        """Attach a free-text note (your 'why') to an episode, by default the last one."""
        episode_id = episode_id or self.last_id
        if episode_id:
            self.append(dict(kind="note", episode=episode_id, time=time.strftime("%Y-%m-%d %H:%M:%S"), text=text))
        return episode_id

    def load(self, task=None):
        """Episodes (notes merged in), oldest first."""
        if not self.path.exists():
            return []
        episodes, notes = {}, {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("kind") == "note":
                notes.setdefault(r["episode"], []).append(r["text"])
            elif r.get("kind") == "episode":
                episodes[r["id"]] = r
        out = []
        for e in episodes.values():
            e["notes"] = notes.get(e["id"], [])
            if task is None or e["task"] == task:
                out.append(e)
        return out

    def feel(self, task, features, k=8):
        """Success chance from the most similar past attempts.

        Returns dict(p, evidence, label, reason, neighbours): p is a Beta(1,1)-smoothed success rate
        weighted by similarity, evidence is the summed weight (about "how many similar attempts"),
        label is "new" (evidence < 2), "unsure" (p < 0.6), or "confident", and reason is the most
        common failure reason among the similar attempts (empty if none failed)."""
        past = [e for e in self.load(task) if e.get("outcome") in ATTEMPTED]
        scored = []
        for e in past:
            d2 = [((features[f] - e["features"][f]) / s) ** 2
                  for f, s in SCALES.items() if f in features and f in e.get("features", {})]
            if d2:
                scored.append((float(np.sum(d2)), e))
        scored.sort(key=lambda x: x[0])
        near = scored[:k]
        w = np.array([np.exp(-d2 / 2) for d2, _ in near])
        ok = np.array([e["outcome"] in SUCCESS for _, e in near], float)
        evidence = float(w.sum()) if len(w) else 0.0
        p = float((1 + (w * ok).sum()) / (2 + evidence)) if len(w) else 0.5
        reasons = {}
        for wi, (_, e) in zip(w, near):
            if e["outcome"] not in SUCCESS:
                key = e.get("reason") or e["outcome"]
                reasons[key] = reasons.get(key, 0.0) + wi
        reason = max(reasons, key=reasons.get) if reasons and max(reasons.values()) > 0.3 else ""
        label = "new" if evidence < 2 else "unsure" if p < 0.6 else "confident"
        return dict(p=round(p, 2), evidence=round(evidence, 1), label=label, reason=reason,
                    neighbours=[dict(id=e["id"], outcome=e["outcome"], distance=round(float(np.sqrt(d2)), 2))
                                for d2, e in near[:3]])


def _plain(obj):
    """numpy -> plain JSON types (rounded), so every record stays readable."""
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _plain(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        return round(float(obj), 4)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
