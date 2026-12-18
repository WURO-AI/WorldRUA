"""Scene memory on disk: the world model kept between the tasks of one scene.

save() writes the model a task ends with into the scene's directory. load() reads it back into the empty model of the
next task; what that task's looks then make of each remembered entity is for harness.py and recall.py to decide.

Kept:
- the table;
- every entity that is still seen and not in a hand, or only those the caller names (the harness keeps only what a
  fixed camera can see). For each: its name, what the robot knows of it, how many tasks of the scene have begun since
  a look last saw it, and its points with the closest range each was seen from (its sigma is computed from that);
- of the fused cloud, only those entities' points.

Not kept:
- fitted features (an entity fits them again from its points when asked);
- entities a hand holds or that are no longer seen;
- points that belong to no entity.

Everything is in one file, replaced in one step, so a task that stops while saving leaves the previous memory whole.
world.json beside it is only for reading.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from rsr.state.world import Entity

SCHEMA = 1
FILE = "world.npz"
FLAGS = ("handled", "joined", "described")      # what the model knows of an entity beyond its points


def _plain(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    return str(o)


def save(model, scene_dir, meta=None, keep=None, unchecked=None):
    """Write the model into scene_dir, making the directory if needed. Only entities whose ids are in `keep` are
    written when it is given, and of the fused cloud only their points. `unchecked` maps an entity's id to the number
    of tasks begun since a look last saw it. Returns what was kept and what was not."""
    os.makedirs(scene_dir, exist_ok=True)
    unchecked = unchecked or {}
    candidates = [e for e in model.entities.values() if not e.missing and e.held_by is None and len(e.pts)]
    kept = [e for e in candidates if keep is None or e.id in keep]
    left_out = [e.name for e in candidates if e not in kept]
    arrays = {}
    rows = []
    for e in kept:
        key = f"e{e.id}"
        n = len(e.pts)
        arrays[key + "_pts"] = np.asarray(e.pts, np.float32)
        arrays[key + "_cols"] = np.asarray(e.cols, np.uint8) if len(e.cols) == n else np.zeros((n, 3), np.uint8)
        arrays[key + "_rng"] = np.asarray(e.rng, np.float32) if len(e.rng) == n else np.full(n, 9.9, np.float32)
        rows.append({"id": int(e.id), "name": e.name, "sigma_touch": round(float(e.sigma_touch), 6),
                     "unchecked": int(unchecked.get(e.id, 0)),
                     **{flag: True for flag in FLAGS if getattr(e, flag, False)}})
    # the fused cloud is kept only where it belongs to a kept entity: anything else would come back unchecked
    arrays["cloud"] = np.concatenate([arrays[f"e{e.id}_pts"] for e in kept]) if kept else np.zeros((0, 3), np.float32)
    arrays["cloud_cols"] = (np.concatenate([arrays[f"e{e.id}_cols"] for e in kept]) if kept
                            else np.zeros((0, 3), np.uint8))
    arrays["cloud_rng"] = np.concatenate([arrays[f"e{e.id}_rng"] for e in kept]) if kept else np.zeros(0, np.float32)
    head = {"schema": SCHEMA, "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"), "meta": meta or {},
            "table": model.table, "next_id": int(model.next_id), "entities": rows}
    text = json.dumps(head, default=_plain)
    arrays["head"] = np.array(text)
    tmp = os.path.join(scene_dir, f".{FILE}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, os.path.join(scene_dir, FILE))
    with open(os.path.join(scene_dir, "world.json"), "w") as f:      # for reading only; load() never uses it
        f.write(json.dumps(head, default=_plain, indent=1) + "\n")
    return {"dir": scene_dir, "saved_at": head["saved_at"], "entities": [r["name"] for r in rows],
            "cloud_points": int(len(arrays["cloud"])), "not_kept": left_out}


def load(scene_dir, model):
    """Read the scene's model into `model`, an empty WorldModel. Returns the header of what was read, or None when the
    scene has no model yet. The header says when the memory was saved and by which task, gives the fixed cameras'
    poses then, and has one row per entity (`unchecked` among them)."""
    path = os.path.join(scene_dir, FILE)
    if not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as z:
        head = json.loads(str(z["head"]))
        if head.get("schema") != SCHEMA:
            raise ValueError(f"{path}: scene memory schema {head.get('schema')!r}, this harness reads {SCHEMA}")
        model.cloud = np.asarray(z["cloud"], np.float32)
        model.cols = np.asarray(z["cloud_cols"], np.uint8)
        model.rng = np.asarray(z["cloud_rng"], np.float32)
        model.table = head.get("table")
        entities = {}
        for row in head.get("entities", []):
            key = f"e{row['id']}"
            e = Entity(int(row["id"]), z[key + "_pts"], z[key + "_cols"], z[key + "_rng"])
            e.name = row["name"]
            e.sigma_touch = float(row.get("sigma_touch", 0.0))
            for flag in FLAGS:
                if row.get(flag):
                    setattr(e, flag, True)
            entities[e.id] = e
    model.entities = dict(sorted(entities.items()))
    model.next_id = max(int(model.next_id), int(head.get("next_id", 1)), max(entities, default=0) + 1)
    model.version += 1
    return head
