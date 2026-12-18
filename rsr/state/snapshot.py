"""The state a rehearsal must not change: taken before it and put back after it; and the ticks that
say how current a frame is. The functions take the harness that holds the state."""
from __future__ import annotations

import numpy as np


def snapshot(harness):
    m = harness.model
    ents = {i: (e.pts, e.cols, e.rng, dict(e.features), e.sigma_touch, e.held_by, e.missing, e.name, e.T.copy(),
                e._feature_points, e.sigma_recall, e.recalled)
            for i, e in m.entities.items()}
    return {"ents": ents, "order": list(m.entities.keys()), "objs": dict(m.entities),
            "cloud": (m.cloud, m.cols, m.rng), "version": m.version, "gripping": dict(harness.gripping),
            "attached": {a: dict(v) for a, v in harness.twin.attachments.items()},
            "tick": harness.tick, "touches": list(harness.touch_events),
            "cap_ticks": {c: cap.get("tick", 0) for c, cap in harness.last_caps.items()}}


def restore(harness, s):
    m = harness.model
    m.entities = {i: s["objs"][i] for i in s["order"]}
    for i, e in m.entities.items():
        pts, cols, rng, feats, st, hb, miss, name, T, feature_points, sr, recalled = s["ents"][i]
        e.set_points(pts, cols, rng)
        e.features, e.sigma_touch, e.held_by, e.missing, e.name, e.T = feats, st, hb, miss, name, T
        e._feature_points = feature_points
        e.sigma_recall, e.recalled = sr, recalled
    m.cloud, m.cols, m.rng = s["cloud"]
    m.version = s["version"]
    harness.gripping = dict(s.get("gripping", {}))
    harness.tick, harness.touch_events = s.get("tick", harness.tick), list(s.get("touches", harness.touch_events))
    for c, t in s.get("cap_ticks", {}).items():
        if c in harness.last_caps:
            harness.last_caps[c]["tick"] = t
    q = harness.real.qpos()
    for a in harness.twin.ARMS:
        harness.twin.detach(a)
    for arm, attachment in s["attached"].items():
        harness.twin.restore_attachment(arm, attachment, q)


def touched(harness, xyz):
    """A hand has just touched the world here (closed, opened, or moved something it holds)."""
    harness.tick += 1
    harness.touch_events = harness.touch_events[-30:] + [(harness.tick, np.asarray(xyz, dtype=float).copy())]


def forecast_look(harness, cams):
    """Rehearsal of a look: the frames of those cameras count as taken now."""
    for c in cams:
        if c in harness.last_caps:
            harness.last_caps[c]["tick"] = harness.tick
