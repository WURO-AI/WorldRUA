"""Scene memory in the harness: one task's memory, from the start of the task to scene_save.

The life of a task's memory:
- SceneMemory.open() reads the memory the last task in this scene saved (store.py) into this task's model, unless it
  does not fit this scene; the task then starts from an empty model.
- Every remembered entity starts unchecked: it carries SIGMA_RECALL and the mark `not seen yet` until a look sees it.
- A look checks each capture against the remembered entities before the capture is fused (check()), settles what the
  check found after the fusion (settle()), and tells the agent what became of the memory (report()).
- The runner's scene_save writes the model back (save()).

A memory that does not fit the scene at all is set aside. That happens when a fixed camera stands elsewhere, the
table is at another height, or most of the remembered fixtures in a fixed camera's view are not where they were.
When a task begins, an entity no look has seen through MAX_UNCHECKED whole tasks is forgotten, because memory of what
is never seen again fades. So is an entity the robot, as it stands, would be inside, because it cannot be right.
"""
from __future__ import annotations

import numpy as np

from rsr.base import geom as G
from rsr.perception import fuse
from rsr.scene_memory import recall, store

SIGMA_RECALL = 0.02     # what an entity kept from an earlier task in this scene adds to its sigma until a look sees it
#                         again: anything may have moved it in between
MAX_UNCHECKED = 2       # a remembered entity no look has seen through this many whole tasks is forgotten
CAMERA_SHIFT_M = 0.01   # a fixed camera further than this from where it stood when the memory was saved has moved
CAMERA_TURN_DEG = 1.0
TABLE_SHIFT_M = 0.01    # a table plane higher or lower than this is another table

# what the looks of a task have made of a remembered entity (Entity.recalled: the `memory:` mark the agent sees)
NOT_SEEN = "not seen yet"
KEPT = "confirmed"
REPOSED = "moved, re-posed"
AGAIN = "measured again"
MOVED = "moved, measured again"
GONE = "gone"
ORDER = (KEPT, REPOSED, AGAIN, MOVED, GONE)


class SceneMemory:
    """The memory of one scene as one task of the harness uses it. The harness keeps it in Harness.scene_memory,
    which is None without --scene."""

    def __init__(self, harness, scene_dir):
        self.harness = harness
        self.dir = scene_dir
        self.rec = None          # what this task started from and has told the agent; None: no memory to check
        self.unchecked = {}      # entity id -> tasks of this scene begun since a look last saw it
        self.start = None        # one line on what the task starts from (the daemon's log; ping, for the runner)

    @property
    def model(self):
        return self.harness.model

    # ------------------------------------------------------------------ the start of a task
    @classmethod
    def open(cls, harness, scene_dir):
        """At the harness's start (--scene): the task starts from the memory the last task in this scene saved, if
        that memory fits this scene. Prints one line on what the task starts from and keeps it in `start`."""
        memory = cls(harness, scene_dir)
        try:
            head = store.load(scene_dir, harness.model)
        except Exception as e:
            head = None
            memory.start = memory.set_aside(f"it could not be read: {e!r}")
        if head is not None:
            memory.start = memory.begin(head, harness.fixed_cam_poses)
            inside = memory.forget(memory.inside_robot(),
                                   "the robot as it stands now would be inside them, so they cannot be right")
            if inside:
                memory.start += f"; {inside}"
        elif memory.start is None:
            memory.start = f"no scene memory in {scene_dir} yet: starting from an empty model"
        print(f"[rsrd] {memory.start}", flush=True)
        return memory

    def begin(self, head, cam_poses):
        """A memory has just been read into the model, and store.load() returned `head`. Every entity in it starts
        unchecked, unless the memory does not fit this scene (a fixed camera stands elsewhere). An entity no look has
        seen through MAX_UNCHECKED whole tasks is forgotten, because memory of what is never seen again fades. Returns
        one line on what the task starts from."""
        model = self.model
        meta = head.get("meta") or {}
        for cam, before in (meta.get("cams") or {}).items():
            now = cam_poses.get(cam)
            if now is None:
                continue
            before, now = np.asarray(before, float), np.asarray(now, float)
            shift = float(np.linalg.norm(before[:3, 3] - now[:3, 3]))
            turn = float(np.degrees(G.rot_angle(before[:3, :3], now[:3, :3])))
            if shift > CAMERA_SHIFT_M or turn > CAMERA_TURN_DEG:
                return self.set_aside(f"the {cam} camera stands {shift * 1000:.0f} mm, {turn:.1f} deg from where it "
                                      f"stood when the memory was saved")
        counts = {int(row["id"]): int(row.get("unchecked", 0)) for row in head.get("entities", [])}
        for e in model.entities.values():
            e.sigma_recall, e.recalled = SIGMA_RECALL, NOT_SEEN
            self.unchecked[e.id] = counts.get(e.id, 0) + 1     # a look that sees it sets it to 0 (settle)
        faded = [e for e in model.entities.values() if self.unchecked[e.id] > MAX_UNCHECKED]
        self.rec = {"saved_at": head.get("saved_at"), "task": meta.get("task"), "table_checked": False,
                    "reported": False, "cleared": []}
        line = self.forget(faded, f"not seen in the last {MAX_UNCHECKED} tasks")
        return (f"{len(model.entities)} entities from the memory of this scene, saved {head.get('saved_at')} after "
                f"task {meta.get('task')!r} (seed {meta.get('seed')}): "
                + ", ".join(e.name for e in model.entities.values()) + (f"; {line}" if line else ""))

    def set_aside(self, why):
        """Forget the whole memory: the task starts from an empty model. Returns the line that says so."""
        model = self.model
        model.entities = {}
        model.cloud = np.zeros((0, 3), np.float32)
        model.cols = np.zeros((0, 3), np.uint8)
        model.rng = np.zeros((0,), np.float32)
        model.table = None
        model.version += 1
        note = f"scene memory set aside ({why}): this task starts from an empty model"
        self.rec = {"set_aside": note, "reported": False}
        return note

    def forget(self, entities, why):
        """Take remembered entities out of the model; the agent's first look says why. Returns a line for the log, or
        None."""
        if not entities:
            return None
        names = [e.name for e in entities]
        recall.drop(self.model, entities)
        if self.rec is not None:
            self.rec.setdefault("cleared", []).append((names, why))
        return f"forgotten, {why}: " + ", ".join(names)

    def inside_robot(self):
        """Find remembered entities that overlap the robot at its initial pose."""
        harness = self.harness
        q = harness.real.qpos()
        found = []
        for e in list(self.model.entities.values()):
            if e.recalled is None or e.missing or not len(e.pts):
                continue
            harness.twin.set_env(np.asarray(e.pts, dtype=np.float64))
            if any(c[0] == "env" for a in harness.twin.ARMS for c in harness.twin.state_collisions(a, q)):
                found.append(e)
        return found

    # ------------------------------------------------------------------ each capture of a look
    def check(self, cap, fixed, view=""):
        """Before a capture is fused: what it says about the remembered entities it can tell something new about.
        Those that fit it are re-posed here. Those that do not lose their remembered points, so that the fusion builds
        them from what is seen now. Returns what settle() needs after the fusion, or None when there is nothing to
        check. Each verdict goes to the daemon's log (`view` names the camera there)."""
        model, rec = self.model, self.rec
        if not rec or rec.get("set_aside"):
            return None
        if fixed and not rec.get("table_checked") and model.table is not None:
            xyz = cap["xyz"].reshape(-1, 3)[cap["valid"].reshape(-1)]
            table = fuse.fit_table(model, xyz) if len(xyz) >= 500 else None
            if table is not None:
                rec["table_checked"] = True
                if abs(table["z"] - model.table["z"]) > TABLE_SHIFT_M:
                    return {"set_aside": self.set_aside(f"the table is at z={table['z']:.3f} m in this view, at "
                                                        f"{model.table['z']:.3f} m in the memory")}
        todo = [e for e in model.entities.values()
                if e.sigma_recall > 0 and not e.missing and e.held_by is None and len(e.pts) >= recall.MIN_SEEN]
        if not todo:
            return None
        owner = recall.owners(model, cap)
        verdicts = {}
        for e in todo:
            v = recall.verdict(e, cap, owner)
            print(f"[recall] {view} {e.name}: {v.get('action') or 'not seen'} {v.get('counts')}"
                  + (f" ({v['why']})" if v.get("why") else ""), flush=True)
            if e.recalled != NOT_SEEN and v["seen"]:
                # already seen in this task: a finer view only narrows its pose. What changes after that (the robot
                # pushing it, say) is the fusion's to follow, as for anything else in the model
                if v.get("action") != "repose" or v["pixel_m"] >= e.sigma_recall:
                    continue
            verdicts[e.id] = v
        if not verdicts:
            return None
        fixtures = [v for i, v in verdicts.items() if v["seen"] and not recall.movable(model.entities[i])]
        moved = sum(v["changed"] for v in fixtures)
        if fixed and len(fixtures) >= 2 and 2 * moved > len(fixtures):
            return {"set_aside": self.set_aside(f"{moved} of the {len(fixtures)} remembered fixtures in this view "
                                                f"are not where they were")}
        for i, v in verdicts.items():
            if v.get("action") == "repose" and (v["shift_mm"] > 0 or v["turn_deg"] != 0):
                recall.move(model, model.entities[i], np.asarray(v["pose"], float))
        recall.drop_points(model, [model.entities[i] for i, v in verdicts.items() if v.get("action") == "measure"])
        return {"verdicts": verdicts, "names": {i: model.entities[i].name for i in verdicts}}

    def settle(self, prepared):
        """After the capture is fused: each verdict becomes what the entity now is. Returns [(name, status, verdict)]
        for the entities whose status this capture changed."""
        if prepared is None or "set_aside" in prepared:      # a memory set aside is reported by report()
            return []
        model = self.model
        changes = []
        for i, v in prepared["verdicts"].items():
            if not v["seen"]:
                continue
            name = prepared["names"][i]
            e = model.entities.get(i)
            if v["action"] == "repose" and e is not None and not e.missing:
                e.sigma_recall = min(e.sigma_recall, v["pixel_m"])
                # a later view that finds it where an earlier one re-posed it confirms the move, not the memory
                status = REPOSED if v["changed"] or e.recalled == REPOSED else KEPT
            else:
                if e is None or e.name != name:
                    # rebuilt as another entity (the fusion handed the name on to what it found nearby), or gone
                    e = next((x for x in model.entities.values() if x.name == name and not x.missing), None)
                    status = MOVED if e is not None else GONE
                else:
                    status = GONE if e.missing else AGAIN
                if e is not None:
                    e.sigma_recall = 0.0
            if e is not None:
                self.unchecked[e.id] = 0
                if e.recalled == status:
                    continue
                e.recalled = status
            changes.append((name, status, v))
        return changes

    def report(self, changes):
        """One line for the agent on what a look has made of the memory, or None when it has changed nothing."""
        rec = self.rec
        if not rec:
            return None
        if rec.get("set_aside"):
            if rec.get("reported"):
                return None
            rec["reported"] = True
            return rec["set_aside"]
        if not changes and rec.get("reported"):
            return None
        first = not rec.get("reported")
        rec["reported"] = True
        last = {}
        for n, s, v in changes:        # what each entity has become by the end of this look (several views may say)
            last[n] = (s, v) if s != REPOSED or n not in last or last[n][0] != REPOSED else last[n]
        changes = [(n, s, v) for n, (s, v) in last.items()]
        parts = []
        for status in ORDER:
            rows = [(n, v) for n, s, v in changes if s == status]
            if not rows:
                continue
            if status == REPOSED:
                parts.append(f"{status}: " + ", ".join(
                    f"{n} ({v['shift_mm']:.0f} mm"
                    + (f", turned {v['turn_deg']:.0f} deg" if abs(v["turn_deg"]) >= 2 else "") + ")" for n, v in rows))
            else:
                parts.append(f"{status}: " + ", ".join(n for n, _ in rows))
        unseen = [e.name for e in self.model.entities.values() if e.recalled == NOT_SEEN and not e.missing]
        if unseen:
            parts.append(f"{NOT_SEEN} (sigma raised by {SIGMA_RECALL * 1000:.0f} mm until a look sees them; "
                         f"M.forget(name) drops one that is no longer there): " + ", ".join(unseen))
        if first:
            for names, why in rec.get("cleared") or []:
                parts.append(f"forgotten, {why}: " + ", ".join(names))
        if not parts:
            return None
        return ("scene memory (what earlier tasks in this scene left in the model; a confirmed or re-posed entity keeps "
                "its remembered shape, known to about a pixel of the view that saw it): " + "; ".join(parts))

    # ------------------------------------------------------------------ names, and the end of the task
    def free_name(self, name, keep):
        """Return an unseen entity to its numeric ID if the agent reuses its name."""
        for e in list(self.model.entities.values()):
            if e is not keep and e.name == name and e.recalled == NOT_SEEN:
                e.name = f"e{e.id}"
                return (f"{name} was also the name of a remembered entity not seen yet in this task; that one is now "
                        f"{e.name}")
        return None

    def save(self):
        """Save only entities that a fixed camera can check at the start of the next task."""
        harness = self.harness
        meta = {"platform": harness.spec.get("platform"), "task": harness.task_name, "seed": harness.seed,
                "success": harness.latched_clock is not None,
                "cams": {c: T.tolist() for c, T in harness.fixed_cam_poses.items()}}
        caps = [harness.last_caps[c] for c in harness.fixed_cams if c in harness.last_caps]
        keep = recall.in_view(self.model, caps) if caps else None
        return store.save(self.model, self.dir, meta, keep, self.unchecked)
