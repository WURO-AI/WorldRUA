#!/usr/bin/env python3
"""Offline check of scene memory (runner --scene), without a simulator, a GPU or a model.

    python tools/scene_memory_check.py          # exits 1 if anything fails

A table with a few boxes is ray-cast into RGB-D frames for a head camera about a metre away and a camera close to an
object (standing in for a wrist camera). The frames go through the harness's own look (rsr/perception/look.py: fusion,
segmentation, and the check of what is remembered, rsr/scene_memory/), with a stand-in for the platform and the twin.
One task looks and its model is saved (rsr/scene_memory/store.py); the next task in the same scene starts from it, in
a scene where nothing has moved, where an object has moved, gone, or is hidden, where a fixture has moved, and in
scenes the memory does not fit (a fixed camera moved, another table, most fixtures moved). Then the harness's
scene_save and ping, that nothing of scene memory is loaded without --scene, and the runner's part: the scene lock,
its record of the scene, and the agent's notebook, with a stand-in agent CLI.
Needs numpy, scipy and open3d (requirements.txt).
"""
from __future__ import annotations

import json
import os
import runpy
import stat
import subprocess
import sys
import tempfile
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "runner"))

from rsr.perception import evidence  # noqa: E402
from rsr.perception.look import look  # noqa: E402
from rsr.scene_memory import harness as memory, recall, store  # noqa: E402
from rsr.scene_memory.harness import SIGMA_RECALL, SceneMemory  # noqa: E402
from rsr.state import snapshot  # noqa: E402
from rsr.state.world import WorldModel, sensor_bias  # noqa: E402

FAILED = []


def need(ok, what):
    print(("  ok   " if ok else "  FAIL ") + what, flush=True)
    if not ok:
        FAILED.append(what)


# ---------------------------------------------------------------------------------------------------- the world
W_IMG, H_IMG, FOCAL = 320, 240, 280.0
K = np.array([[FOCAL, 0, W_IMG / 2], [0, FOCAL, H_IMG / 2], [0, 0, 1.0]])
TABLE_Z = 0.75
CLOSE = 0.45            # seen from close range (world.Entity.tier)


class Box:
    """A box standing on the table, turned by yaw (radians) about the vertical through its centre."""

    def __init__(self, name, lo, hi, color, yaw=0.0):
        self.name, self.lo, self.hi, self.color = name, np.asarray(lo, float), np.asarray(hi, float), color
        self.yaw = yaw

    @property
    def center(self):
        return (self.lo + self.hi) / 2

    def moved(self, d):
        return Box(self.name, self.lo + d, self.hi + d, self.color, self.yaw)

    def turned(self, deg):
        return Box(self.name, self.lo, self.hi, self.color, self.yaw + np.radians(deg))


def table(z=TABLE_Z):
    return Box("table", (-0.40, -0.65, z - 0.05), (0.60, 0.65, z), (150, 120, 90))


def objects(z=TABLE_Z):
    return {"rack": Box("rack", (0.20, -0.35, z), (0.40, -0.05, z + 0.20), (200, 60, 60)),     # fixtures: not
            "bin": Box("bin", (0.25, 0.20, z), (0.45, 0.40, z + 0.12), (60, 60, 200)),        # liftable
            "cup": Box("cup", (0.02, 0.12, z), (0.08, 0.18, z + 0.10), (60, 180, 60))}        # movable


def look_at(eye, target):
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    f = target - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = r, u, -f, eye
    return T


HEAD = look_at((-0.45, 0.0, 1.45), (0.15, 0.0, TABLE_Z))
FRONT = look_at((0.05, 0.95, 0.85), (0.05, 0.375, 0.80))      # a second fixed camera, low, from the side


def close_to(box):
    return look_at(box.center + np.array([-0.13, -0.12, 0.22]), box.center)


def render(boxes, T, rng):
    """One RGB-D frame as the platforms give it (camera looking along -z, y up; depth along the optical axis)."""
    uu, vv = np.meshgrid(np.arange(W_IMG), np.arange(H_IMG))
    dc = np.stack([(uu - K[0, 2]) / FOCAL, -(vv - K[1, 2]) / FOCAL, -np.ones(uu.shape)], -1).reshape(-1, 3)
    dw = dc @ T[:3, :3].T
    o = T[:3, 3]
    best = np.full(len(dw), np.inf)
    col = np.zeros((len(dw), 3), np.uint8)
    with np.errstate(divide="ignore", invalid="ignore"):
        for b in boxes:
            cs, sn = np.cos(b.yaw), np.sin(b.yaw)
            R = np.array([[cs, -sn, 0.0], [sn, cs, 0.0], [0.0, 0.0, 1.0]])
            half = (b.hi - b.lo) / 2
            ol, dl = R.T @ (o - b.center), dw @ R          # the ray in the box's own frame
            t1, t2 = (-half - ol) / dl, (half - ol) / dl
            tn = np.nanmax(np.minimum(t1, t2), axis=1)
            tf = np.nanmin(np.maximum(t1, t2), axis=1)
            closer = (tn <= tf) & (tn > 0) & (tn < best)
            best[closer] = tn[closer]
            col[closer] = b.color
    valid = np.isfinite(best)
    depth = np.where(valid, best, 0.0)
    depth[valid] += rng.normal(0.0, 0.3 * sensor_bias(depth[valid]))
    xyz = o + dw * depth[:, None]
    return {"rgb": col.reshape(H_IMG, W_IMG, 3), "depth": depth.reshape(H_IMG, W_IMG).astype(np.float32),
            "valid": valid.reshape(H_IMG, W_IMG), "xyz": xyz.reshape(H_IMG, W_IMG, 3).astype(np.float32),
            "K": K.copy(), "cam2world": T.copy(), "qpos": np.zeros(7)}


# ------------------------------------------------------------------------------- a stand-in for the harness around
class Twin:
    ARMS = ["arm"]
    attachments = {}

    def robot_points(self, q):
        return np.zeros((0, 3))

    def held_points(self, arm, q):
        return None

    def held(self, arm):
        return None

    def detach(self, arm):
        pass

    def restore_attachment(self, arm, attachment, q):
        pass


class Real:
    def __init__(self, boxes, seed):
        self.boxes, self.poses, self.rng = boxes, {"head": HEAD, "front": FRONT}, np.random.default_rng(seed)

    def capture(self, cam):
        return render(self.boxes, self.poses[cam], self.rng)

    def qpos(self):
        return np.zeros(7)


class Harness:
    """What look() reads of the daemon's Harness."""

    def __init__(self, boxes, seed=0):
        self.real, self.twin = Real(boxes, seed), Twin()
        self.model = WorldModel()
        self.model.robot_xy = np.array([-0.7, 0.0])
        self.cams, self.fixed_cams, self.wrist_cam = ["head", "front", "wrist"], ["head", "front"], {"arm": "wrist"}
        self.last_caps, self.tick, self.touch_events, self.gripping = {}, 0, [], {}
        self.wrist_free_views, self.cavity_wrist_caps, self.spec = [], [], {}
        self.seg_refine, self.rec = False, None
        self.scene_memory = None

    def project(self, cap, pts):
        return evidence.project(self, cap, pts)

    def sync_held(self, q=None):
        pass

    def look(self, cam="head", at=None):
        if at is not None:
            self.real.poses[cam] = close_to(at)
        return look(self, [cam], annotate=False)


def save(H, scene_dir, meta, keep=None):
    """The model of H into the scene, with the tasks each remembered entity has gone unseen (SceneMemory.save, without
    its choice of what a fixed camera sees unless `keep` is given)."""
    return store.save(H.model, scene_dir, meta, keep, H.scene_memory.unchecked if H.scene_memory else None)


def remember(H, scene, cam_poses):
    """What the daemon does at the start of a task with --scene (SceneMemory.open, without the check against the
    robot): the memory is read into the model and marked unchecked. Returns the line on what the task starts from."""
    H.scene_memory = SceneMemory(H, scene)
    return H.scene_memory.begin(store.load(scene, H.model), cam_poses)


def by_name(model):
    return {e.name: e for e in model.entities.values()}


def name_entities(model, objs):
    for name, box in objs.items():
        e = min((x for x in model.entities.values() if not x.missing), key=lambda x: np.linalg.norm(x.center - box.center))
        if np.linalg.norm(e.center - box.center) < 0.06:
            e.name = name


def first_task(scene):
    """Task 1: no memory. The head camera, then close looks at the cup and the rack; the model is saved."""
    objs = objects()
    H = Harness([table(), *objs.values()], seed=1)
    H.look()
    name_entities(H.model, objs)
    H.look("wrist", objs["cup"])
    H.look("wrist", objs["rack"])
    names = by_name(H.model)
    need(set(objs) <= set(names), f"task 1 sees and names rack, bin and cup (has {sorted(names)})")
    need(names["cup"].min_range < CLOSE and names["rack"].min_range < CLOSE,
         f"task 1: cup and rack were seen from close range ({names['cup'].min_range:.2f} m, {names['rack'].min_range:.2f} m)")
    saved = save(H, scene, {"platform": "check", "task": "task1", "seed": 1, "cams": {"head": HEAD.tolist()}})
    need(set(objs) <= set(saved["entities"]), "the model is saved with its entities")
    return H


def next_task(scene, boxes, head_pose=HEAD, seed=2):
    """A later task in the same scene: the memory is read and marked unchecked, as the daemon does at start."""
    H = Harness(boxes, seed=seed)
    return H, remember(H, scene, {"head": head_pose})


def statuses(model):
    return {e.name: e.recalled for e in model.entities.values() if e.recalled}


def off_mm(entity, box):
    """How far the entity's points are from the box, across the table (the fusion leaves out the band of 8 mm above
    the table, which moves the centre of the points' bounds up by about 4 mm)."""
    return float(np.linalg.norm(entity.center[:2] - box.center[:2])) * 1000


def main():
    tmp = tempfile.mkdtemp(prefix="rsr_scene_check_")
    scene = os.path.join(tmp, "scene")
    print("task 1, then the memory on disk")
    H1 = first_task(scene)
    M = WorldModel()
    head = store.load(scene, M)
    a, b = by_name(H1.model), by_name(M)
    need(sorted(a) == sorted(b), "what is read back has the same entities")
    need(all(np.array_equal(a[n].pts, b[n].pts) and np.array_equal(a[n].rng, b[n].rng) for n in a),
         "and the same points, with the range each was seen from")
    in_entities = np.concatenate([e.pts for e in M.entities.values()])
    need(len(M.cloud) == len(in_entities) and len(np.unique(M.cloud, axis=0)) == len(np.unique(in_entities, axis=0))
         and M.table == json.loads(json.dumps(H1.model.table)),
         f"and of the fused cloud only the entities' points ({len(M.cloud)} of {len(H1.model.cloud)}), and the table")
    need(M.next_id >= H1.model.next_id and head["meta"]["task"] == "task1", "ids go on from where they were")

    print("a box no fixed camera sees, found by a close look, is not carried over")
    objs = objects()
    aside = Box("aside", (-0.05, -0.64, TABLE_Z), (0.05, -0.58, TABLE_Z + 0.10), (200, 120, 60))
    S = Harness([table(), *objs.values(), aside], seed=70)
    S.look()
    S.look("wrist", aside)
    name_entities(S.model, {**objs, "aside": aside})
    keep = recall.in_view(S.model, [S.last_caps["head"]])
    saved = save(S, os.path.join(tmp, "scene_aside"), {"cams": {"head": HEAD.tolist()}}, keep)
    need("aside" in by_name(S.model) and "aside" in saved["not_kept"] and {"rack", "bin", "cup"} <= set(saved["entities"]),
         f"kept {saved['entities']}, not kept {saved['not_kept']}")

    print("task 2, nothing has moved")
    objs = objects()
    H, start = next_task(scene, [table(), *objs.values()])
    need("3 entities" in start or "entities from the memory" in start, f"start: {start[:90]}")
    cup = by_name(H.model)["cup"]
    need(cup.recalled == memory.NOT_SEEN and cup.sigma_recall == SIGMA_RECALL and cup.sigma >= SIGMA_RECALL,
         f"before any look a remembered entity carries the raised sigma ({cup.sigma * 1000:.1f} mm)")
    snap = snapshot.snapshot(H)
    for e in H.model.entities.values():       # what a rehearsed look does (runtime/ctx.py), then put back
        e.sigma_recall, e.recalled = 0.0015, "rehearsed"
    snapshot.restore(H, snap)
    need(by_name(H.model)["cup"].sigma_recall == SIGMA_RECALL and by_name(H.model)["cup"].recalled == memory.NOT_SEEN,
         "a rehearsal's changes to it are put back")
    out = H.look()
    st = statuses(H.model)
    need(set(st.values()) == {memory.KEPT}, f"everything is confirmed by the head view {st}")
    rack, cup = by_name(H.model)["rack"], by_name(H.model)["cup"]
    pixel = np.linalg.norm(rack.center - HEAD[:3, 3]) / FOCAL
    need(rack.min_range < CLOSE and abs(rack.sigma_recall - pixel) < 0.0015,
         f"the rack keeps its close-range shape; one head pixel is left of its memory uncertainty "
         f"({rack.sigma_recall * 1000:.1f} mm, sigma {rack.sigma * 1000:.1f} mm)")
    need(off_mm(rack, objs["rack"]) < 2.5, f"and it stays where it is ({off_mm(rack, objs['rack']):.1f} mm off)")
    need(not any(e.missing for e in H.model.entities.values()) and len(H.model.entities) == 3,
         f"nothing missing, nothing new ({len(H.model.entities)} entities)")
    note = next((n for n in out["notes"] if n.startswith("scene memory")), "")
    need("confirmed: " in note and "rack" in note, f"the look tells the agent: {note[:150]}")
    far = cup.sigma_recall
    out = H.look("wrist", objs["cup"])
    cup = by_name(H.model)["cup"]
    need(cup.recalled == memory.KEPT and cup.sigma_recall < far / 2 and cup.sigma < 0.003,
         f"a close look narrows the cup to its pixel there ({far * 1000:.1f} -> {cup.sigma_recall * 1000:.1f} mm)")
    need(not any(n.startswith("scene memory") for n in out["notes"]), "without telling the agent anything new")
    out = H.look()
    need(not any(n.startswith("scene memory") for n in out["notes"]),
         "a look that changes nothing says nothing more about the memory")
    H.real.boxes = [b if b.name != "cup" else b.moved(np.array([0.0, 0.03, 0.0])) for b in H.real.boxes]
    out = H.look()      # the robot has pushed the cup within the task: that is the fusion's to follow, not memory's
    cup = by_name(H.model).get("cup")
    need(cup is not None and cup.recalled == memory.KEPT and not any(n.startswith("scene memory") for n in out["notes"]),
         "a change within the task, after the memory was confirmed, is left to the fusion")

    print("task 2, the cup has been moved 10 cm")
    objs = objects()
    objs["cup"] = objs["cup"].moved(np.array([0.0, 0.10, 0.0]))
    H, _ = next_task(scene, [table(), *objs.values()])
    H.look()
    st, cup = statuses(H.model), by_name(H.model).get("cup")
    need(st.get("cup") == memory.REPOSED and cup is not None and not cup.missing and off_mm(cup, objs["cup"]) < 3,
         f"the cup is found moved and re-posed where it is now {st}")
    need(cup is not None and 0 < cup.sigma_recall < 0.005 and cup.min_range < CLOSE,
         f"with its remembered close-range shape ({cup.sigma_recall * 1000:.1f} mm left of its memory uncertainty)")
    need(st.get("rack") == memory.KEPT and st.get("bin") == memory.KEPT, "the fixtures are confirmed")

    print("task 2, the cup is gone")
    objs = objects()
    del objs["cup"]
    H, _ = next_task(scene, [table(), *objs.values()])
    out = H.look()
    st = statuses(H.model)
    need(st.get("cup") == memory.GONE and by_name(H.model)["cup"].missing, f"the cup is gone, and missing {st}")
    need(any("gone: cup" in n for n in out["notes"]), "the look says so")

    print("task 2, the cup is hidden behind a new board")
    objs = objects()
    board = Box("board", (-0.10, 0.08, TABLE_Z), (-0.05, 0.24, TABLE_Z + 0.36), (120, 120, 120))
    H, _ = next_task(scene, [table(), *objs.values(), board])
    out = H.look()
    st, cup = statuses(H.model), by_name(H.model)["cup"]
    need(st.get("cup") == memory.NOT_SEEN and cup.sigma_recall == SIGMA_RECALL and not cup.missing,
         f"the hidden cup stays as remembered, with the raised sigma {st}")
    new = [e for e in H.model.entities.values() if e.recalled is None]
    need(len(new) == 1 and np.linalg.norm(new[0].center[:2] - board.center[:2]) < 0.05,
         "the board is a new entity, without a memory mark")
    need(any("not seen yet" in n and "cup" in n for n in out["notes"]), "the look names what is not seen yet")

    print("the agent names something else 'cup' while the remembered cup is not seen yet")
    import copy
    N = copy.deepcopy(H.model)
    stale = by_name(N)["cup"]
    other = next(e for e in N.entities.values() if e.recalled is None)
    names = SceneMemory(types.SimpleNamespace(model=N), None)
    note = names.free_name("cup", other)
    other.name = "cup"
    need(note and stale.name == f"e{stale.id}" and [e.name for e in N.entities.values()].count("cup") == 1,
         f"the stale holder gives the name up: {note}")
    keeper = by_name(N)["rack"]
    need(names.free_name("rack", by_name(N)["bin"]) is None and keeper.name == "rack",
         "an entity seen in this task keeps its name")

    print("the next task begins with the robot standing where the cup was remembered")
    from rsr.daemon import Harness as Daemon

    class BodyTwin(Twin):
        """The planner's view of the robot: a body that collides with any obstacle point inside its box."""
        def __init__(self, lo, hi):
            self.lo, self.hi, self.env = np.asarray(lo), np.asarray(hi), np.zeros((0, 3))

        def set_env(self, points, detail=None):
            self.env = points

        def state_collisions(self, arm, q, env=True):
            hit = len(self.env) and np.all((self.env >= self.lo) & (self.env <= self.hi), axis=1).any()
            return [("env", "frame_mesh", "scene_pcd")] if hit else []

    probe = WorldModel()
    store.load(scene, probe)
    cup0 = by_name(probe)["cup"]
    R2 = object.__new__(Daemon)
    R2.model, R2.real, R2.fixed_cam_poses = WorldModel(), Real([table(), *objects().values()], 61), {"head": HEAD}
    R2.twin = BodyTwin(cup0.pts.min(0) - 0.01, cup0.pts.max(0) + 0.01)
    R2.scene_memory = SceneMemory.open(R2, scene)
    line = R2.scene_memory.start.split("; forgotten", 1)[-1]
    left = by_name(R2.model)
    need("cup" not in left and {"rack", "bin"} <= set(left) and "cup" in line,
         f"a remembered entity the robot stands in is forgotten when the task opens, the others kept: ...{line}")
    stand = Harness([table(), *objects().values()], seed=62)
    stand.model, stand.scene_memory = R2.model, R2.scene_memory
    out = stand.look()
    need(any("so they cannot be right: cup" in n for n in out["notes"]),
         "the agent's first look says so")

    print("the cup stays hidden behind the board, task after task: memory of it fades")
    chain = os.path.join(tmp, "scene_fade")
    save(H, chain, {"task": "hidden1", "cams": {"head": HEAD.tolist()}})
    kept, starts = [], []
    for k in range(3):
        F, start = next_task(chain, [table(), *objects().values(), board], seed=40 + k)
        starts.append(start)
        look(F, ["head"], annotate=False)
        kept.append("cup" in by_name(F.model))
        save(F, chain, {"task": f"hidden{k + 2}", "cams": {"head": HEAD.tolist()}})
    need(kept == [True, False, False] and "forgotten" in starts[1] and "cup" in starts[1].split("forgotten")[-1],
         f"kept through two unseen tasks, forgotten at the start of the third ({kept}): ...{starts[1][-60:]}")

    print("task 3, after the task with the board: the board is gone, the cup in view again")
    scene3 = os.path.join(tmp, "scene3")
    board_name = new[0].name if new else "?"
    save(H, scene3, {"task": "task2-board", "cams": {"head": HEAD.tolist()}})
    H, _ = next_task(scene3, [table(), *objects().values()])
    out = H.look()
    st = statuses(H.model)
    need(st.get("cup") == memory.KEPT, f"what stayed unseen through a task is confirmed when seen again {st}")
    need(board_name not in by_name(H.model) and any(f"gone: {board_name}" in n for n in out["notes"]),
         f"the board ({board_name}) is gone from the model, and the look says so")
    held = by_name(H.model)["rack"]
    H.model.hold(held, "arm", 0.004)
    need(held.sigma_recall == 0, "once a hand takes an entity, its touches account for it, not the memory")

    for cm in (1, 2):
        print(f"task 2, the rack has been pushed {cm} cm sideways")
        objs = objects()
        objs["rack"] = objs["rack"].moved(np.array([0.0, cm / 100, 0.0]))
        H, _ = next_task(scene, [table(), *objs.values()], seed=30 + cm)
        out = H.look()
        st, rack = statuses(H.model), by_name(H.model)["rack"]
        need(st.get("rack") == memory.REPOSED and st.get("bin") == memory.KEPT,
             f"the rack is found moved and re-posed; the bin is confirmed {st}")
        need(off_mm(rack, objs["rack"]) < 2.5 and rack.min_range < CLOSE,
             f"the rack keeps its close-range shape, now where it is ({off_mm(rack, objs['rack']):.1f} mm off)")
        need(any(f"{memory.REPOSED}: rack ({cm}" in n for n in out["notes"]), "the look says by how much")

    print("one look with both fixed cameras, after the rack was pushed 2 cm")
    objs = objects()
    objs["rack"] = objs["rack"].moved(np.array([0.0, 0.02, 0.0]))
    H, _ = next_task(scene, [table(), *objs.values()], seed=33)
    out = look(H, ["head", "front"], annotate=False)
    note = next((n for n in out["notes"] if n.startswith("scene memory")), "")
    listed = note.split("): ", 1)[-1].replace(";", ",").replace(":", ",").split(",")
    names = [x.strip().split(" ")[0] for x in listed if x.strip().split(" ")[0] in ("rack", "bin", "cup")]
    need(statuses(H.model).get("rack") == memory.REPOSED and len(names) == len(set(names)),
         f"each entity once, a moved one stays moved when the next view confirms its new pose: {note[-90:]}")

    for cm, expect in ((6, memory.REPOSED), (15, (memory.AGAIN, memory.MOVED))):
        print(f"task 2, the rack has been pushed {cm} cm sideways" + (", further than the search follows" if cm > 12 else ""))
        objs = objects()
        objs["rack"] = objs["rack"].moved(np.array([0.0, cm / 100, 0.0]))
        H, _ = next_task(scene, [table(), *objs.values()], seed=36 + cm)
        H.look()
        st, rack = statuses(H.model), by_name(H.model).get("rack")
        ok = st.get("rack") in (expect if isinstance(expect, tuple) else (expect,))
        need(ok and rack is not None and off_mm(rack, objs["rack"]) < 6,
             f"{'re-posed' if cm <= 12 else 'measured again, not re-posed by a clipped guess'}, where it is {st}")

    for name, deg in (("cup", 20), ("rack", 10)):
        print(f"task 2, the {name} has been turned {deg} deg in place")
        objs = objects()
        objs[name] = objs[name].turned(deg)
        H, _ = next_task(scene, [table(), *objs.values()], seed=50 + deg)
        prepared = H.scene_memory.check(H.real.capture("head"), True)
        v = next(x for i, x in prepared["verdicts"].items() if prepared["names"][i] == name)
        need(v.get("action") == "repose" and abs(v.get("turn_deg", 0) - deg) <= 3,
             f"the turn is found: {v.get('turn_deg')} deg, shift {v.get('shift_mm')} mm, misfit {v.get('misfit')}")

    print("an entity tucked under another, which only the second fixed camera sees")
    under = os.path.join(tmp, "scene_under")
    body = Box("body", (-0.05, 0.30, TABLE_Z + 0.07), (0.15, 0.45, TABLE_Z + 0.19), (200, 200, 200))
    strip = Box("strip", (-0.04, 0.31, TABLE_Z + 0.05), (0.14, 0.44, TABLE_Z + 0.056), (90, 90, 90))
    two = {"body": body, "strip": strip}
    T1 = Harness([table(), body, strip], seed=7)
    look(T1, ["head", "front"], annotate=False)
    name_entities(T1.model, two)
    need({"body", "strip"} <= set(by_name(T1.model)), f"task 1 sees both ({sorted(by_name(T1.model))})")
    save(T1, under, {"task": "under1", "cams": {"head": HEAD.tolist(), "front": FRONT.tolist()}})
    T2 = Harness([table(), body, strip], seed=8)
    remember(T2, under, {"head": HEAD, "front": FRONT})
    out = look(T2, ["head", "front"], annotate=False)
    st = statuses(T2.model)
    need(st.get("strip") == memory.KEPT and st.get("body") == memory.KEPT,
         f"hidden in one fixed view, confirmed by the other {st}")

    print("a fixture whose door was left open, closed again in the next task")
    hinge = os.path.join(tmp, "scene_door")
    cab = Box("cabinet", (0.10, 0.25, TABLE_Z), (0.30, 0.45, TABLE_Z + 0.18), (180, 180, 60))
    door_open = Box("door", (-0.06, 0.25, TABLE_Z + 0.01), (0.10, 0.262, TABLE_Z + 0.17), (180, 180, 60))
    door_closed = Box("door", (0.088, 0.25, TABLE_Z + 0.01), (0.10, 0.45, TABLE_Z + 0.17), (180, 180, 60))
    D1 = Harness([table(), cab, door_open], seed=11)
    look(D1, ["head"], annotate=False)
    name_entities(D1.model, {"cabinet": cab})
    save(D1, hinge, {"task": "door1", "cams": {"head": HEAD.tolist(), "front": FRONT.tolist()}})
    D2 = Harness([table(), cab, door_closed], seed=12)
    remember(D2, hinge, {"head": HEAD, "front": FRONT})
    out = look(D2, ["head"], annotate=False)
    st = statuses(D2.model)
    need(st and set(st.values()) <= {memory.AGAIN, memory.MOVED},
         f"a fixture part of which is no longer where it was is measured again, not confirmed or re-posed {st}")

    print("a flat surface just in front of a remembered entity hides it; seeing through where it was does not")
    H, _ = next_task(scene, [table(), *objects().values()], seed=9)
    cup = by_name(H.model)["cup"]
    for case, expect in (("a sheet 15 mm in front of it", "hidden"), ("the background 20 cm behind it", "measure")):
        cap = H.real.capture("head")
        u, v, z = evidence.project(H, cap, cup.pts)
        ok = (u >= 0) & (u < W_IMG) & (v >= 0) & (v < H_IMG)
        uu, vv = np.round(u[ok]).astype(int), np.round(v[ok]).astype(int)
        y0, y1, x0, x1 = vv.min() - 2, vv.max() + 3, uu.min() - 2, uu.max() + 3
        if case.startswith("a sheet"):     # flat, nearer than any of its points: not its shape moved, something else
            cap["depth"][y0:y1, x0:x1] = np.float32(z[ok].min() - 0.015)
        else:
            cap["depth"][y0:y1, x0:x1] += np.float32(0.20)
        verdict = recall.verdict(cup, cap, recall.owners(H.model, cap))
        got = "hidden" if not verdict["seen"] else verdict.get("action")
        need(got == expect, f"{case}: {got} (want {expect})")

    print("task 2, scenes the memory does not fit")
    objs = objects()
    moved_head = HEAD.copy()
    moved_head[:3, 3] += [0.0, 0.03, 0.0]
    H, start = next_task(scene, [table(), *objs.values()], head_pose=moved_head)
    need("set aside" in start and len(H.model.entities) == 0, f"a fixed camera that moved: {start[:100]}")
    H.real.poses["head"] = moved_head
    out = H.look()
    need(any("set aside" in n for n in out["notes"]) and len(H.model.entities) >= 3
         and not statuses(H.model), "its first look says so and builds the model afresh")
    lifted = {k: v.moved(np.array([0.0, 0.0, 0.05])) for k, v in objects().items()}
    H, _ = next_task(scene, [table(TABLE_Z + 0.05), *lifted.values()])
    out = H.look()
    need(any("set aside" in n and "table" in n for n in out["notes"]) and not statuses(H.model)
         and abs(H.model.table["z"] - (TABLE_Z + 0.05)) < 0.01, "another table: set aside, the new table is used")
    objs = objects()
    objs["rack"] = objs["rack"].moved(np.array([-0.12, 0.0, 0.0]))
    objs["bin"] = objs["bin"].moved(np.array([-0.12, 0.0, 0.0]))
    H, _ = next_task(scene, [table(), *objs.values()])
    out = H.look()
    need(any("set aside" in n and "fixtures" in n for n in out["notes"]), "most fixtures moved: set aside")

    print("the harness: scene_save and ping")
    from rsr.base import access
    from rsr.daemon import Harness as Daemon
    D = object.__new__(Daemon)
    D.t_start, D.time_limit, D.success, D.latched_clock, D.timed_out = None, 900.0, None, None, False
    D.model = H1.model
    D.spec, D.task_name, D.seed, D.fixed_cam_poses, D.boot_s = {"platform": "check"}, "task9", 9, {"head": HEAD}, 1.0
    D.fixed_cams, D.last_caps = ["head"], {"head": H1.last_caps["head"]}
    D.scene_memory = SceneMemory(D, os.path.join(tmp, "scene2"))
    D.scene_memory.start = "no scene memory yet"
    reply = D.handle({"cmd": "scene_save"})
    need(os.path.exists(os.path.join(D.scene_memory.dir, "world.npz")) and "cup" in reply["entities"],
         f"scene_save keeps the model ({reply['cloud_points']} points)")
    need(D.t_start is None, "scene_save does not start the task clock")
    need("scene_save" not in access.AGENT_COMMANDS, "the agent cannot save or overwrite the memory")
    need(D.handle({"cmd": "ping"}).get("scene") == "no scene memory yet", "ping tells the runner what the harness started from")
    D.scene_memory = None
    try:
        D.handle({"cmd": "scene_save"})
        need(False, "scene_save without --scene is refused")
    except ValueError:
        need(True, "scene_save without --scene is refused")

    print("the agent's command shows the memory mark")
    cli = runpy.run_path(os.path.join(REPO, "agent", "rsr"))
    line = cli["fmt_entity"]({"name": "cup", "color": "green", "center": [0, 0, 0], "size": [0, 0, 0], "top_z": 0.85,
                              "sigma_mm": 1.0, "closest_view_m": 0.3, "memory": memory.REPOSED})
    need(f"memory: {memory.REPOSED}" in line, line.strip()[:110])
    plain = cli["fmt_entity"]({"name": "cup", "color": "green", "center": [0, 0, 0], "size": [0, 0, 0], "top_z": 0.85,
                               "sigma_mm": 1.0, "closest_view_m": 0.3})
    need("memory" not in plain, "and none without scene memory")
    fresh = Harness([table(), *objects().values()], seed=5)
    out = fresh.look()
    need(fresh.scene_memory is None and not any("memory" in e for e in out["entities"])
         and not any(n.startswith("scene memory") for n in out["notes"]),
         "without scene memory a look reports exactly what it did before")
    loaded = subprocess.run(
        [sys.executable, "-c", "import sys; sys.path[:0] = [%r, %r]; import rsr.daemon, rsr.perception.look, run_episode; "
         "print(sorted(m for m in sys.modules if m.startswith('rsr.scene_memory')))" % (REPO, os.path.join(REPO, "runner"))],
        capture_output=True, text=True)
    need(loaded.stdout.strip() == "[]",
         f"without --scene nothing of rsr/scene_memory is imported ({loaded.stdout.strip() or loaded.stderr[-300:]})")

    print("the runner: one episode per scene, the notebook")
    notebook_checks(tmp)
    if FAILED:
        print(f"\nFAILED: {len(FAILED)} (files kept in {tmp})")
        return 1
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nall checks passed")
    return 0


FAKE_CLI = """#!{python}
import json, os, sys
args = sys.argv[1:]
open(os.environ["FAKE_LOG"], "a").write(json.dumps(args) + "\\n")
print(json.dumps({{"type": "system", "subtype": "init", "session_id": "fake-session"}}), flush=True)
mode = os.environ.get("FAKE_MODE", "edit")
if mode == "edit":
    with open("NOTEBOOK.md", "a") as f:
        f.write("- the rack's left post is hard to see from the head camera\\n")
elif mode == "long":
    with open("NOTEBOOK.md", "a") as f:
        f.write("x" * 20000)
print(json.dumps({{"type": "result", "result": "notebook updated", "total_cost_usd": 0.01}}), flush=True)
"""


def notebook_checks(tmp):
    import run_episode as RE
    from rsr.scene_memory import runner as scene_runner
    from rsr.scene_memory.runner import SceneRun
    scene = os.path.join(tmp, "nb_scene")
    first, second = SceneRun(scene), SceneRun(scene)
    need(first.lock() and not second.lock(), "a scene in use is refused to a second episode")
    first.release()
    need(second.lock(), "and is free again once the first has ended")
    second.release()
    run = SceneRun(scene)
    ep = os.path.join(tmp, "episode")
    W, A = os.path.join(ep, "workspace"), os.path.join(ep, "agent")
    os.makedirs(W), os.makedirs(A)
    run.notebook_in(W)
    need(open(os.path.join(W, "NOTEBOOK.md")).read() == scene_runner.NOTEBOOK_EMPTY,
         "a new scene starts with an empty notebook")

    class Robot:
        def cli(self, port, cmd, timeout=None):
            return {"dir": scene, "entities": ["cup"], "_files": {}} if cmd == "scene_save" else {}

    run.started({"scene": "no scene memory yet"})
    run.save(Robot(), 1234)
    need(run.record.get("start") == "no scene memory yet" and run.record.get("saved") == {"dir": scene, "entities": ["cup"]}
         and run.harness_args() == f" --scene {scene}" and run.record.get("dir") == scene,
         f"the runner's record of the scene: {sorted(run.record)}")
    with open(os.path.join(A, "transcript.jsonl"), "w") as f:
        f.write(json.dumps({"type": "system", "subtype": "init", "session_id": "sess-123"}) + "\n")
        f.write(json.dumps({"type": "result", "result": "RESULT: success=true clock=80"}) + "\n")
    need(scene_runner.agent_session(os.path.join(A, "transcript.jsonl")) == "sess-123", "the agent's session is found")
    fake = os.path.join(tmp, "fake_cli.py")
    with open(fake, "w") as f:
        f.write(FAKE_CLI.format(python=sys.executable))
    os.chmod(fake, os.stat(fake).st_mode | stat.S_IEXEC)
    log = os.path.join(tmp, "fake_cli.log")
    os.environ.update(RSR_AGENT_CLI=fake, RSR_CODEX_CLI=fake, FAKE_LOG=log, FAKE_MODE="edit")

    def turn(backend, result, report=None):
        """The runner's call after the task (runner/run_episode.py), with its own agent_argv and agent_env."""
        return run.notebook_turn(W, A, result, agent=lambda p: RE.agent_argv(p, "m", "high", backend), backend=backend,
                                 env=RE.agent_env(ep), instruction="put the cup in the bin", report=report,
                                 label="cup_in_bin_s3")

    out = turn("cc", {"success": True, "agent_cost_usd": 0.004}, "done")
    args = json.loads(open(log).read().splitlines()[-1])
    need(out.get("how") == "resumed" and "--resume" in args and args[args.index("--resume") + 1] == "sess-123",
         "Claude Code resumes its own session for the notebook")
    need(any("The task is over (the benchmark's check held" in x for x in args) and not any("put the cup" in x for x in args),
         "it is asked to update the notebook (its session already knows the task)")
    kept = open(os.path.join(scene, "notebook.md")).read()
    need(out.get("kept") and "left post" in kept and run.record.get("notebook") is out,
         "the scene keeps the new notebook, and the record says so")
    need(out.get("cost_usd") == 0.006 and out.get("session_cost_usd") == 0.01,
         "a resumed session's whole cost has the task's taken off: the turn's own cost is recorded")
    need(os.path.exists(os.path.join(scene, "notebooks", out.get("history", "-"))), "with a copy in its history")
    run.notebook_in(W)
    need("left post" in open(os.path.join(W, "NOTEBOOK.md")).read(), "the next task reads it")
    os.environ["FAKE_MODE"] = "none"
    out = turn("cc", {"success": False})
    need(out.get("kept") is False and out.get("why") == "unchanged", "an unchanged notebook is left as it was")
    os.environ["FAKE_MODE"] = "long"
    out = turn("cc", {"success": False})
    need(out.get("kept") is False and "more than" in out.get("why", "") and "x" * 100 not in
         open(os.path.join(scene, "notebook.md")).read(), "a notebook grown too long is not kept")
    run.notebook_in(W)
    os.environ["FAKE_MODE"] = "edit"
    out = turn("codex", {"success": False}, "blocked at step 4")
    args = json.loads(open(log).read().splitlines()[-1])
    need(out.get("how") == "new session" and "--resume" not in args and any(
        "put the cup in the bin" in x and "blocked at step 4" in x for x in args),
        "Codex (ephemeral sessions) gets the task and its last report in a new session")
    need(SceneRun.PROMPT.strip().startswith("This scene has a memory"), "the prompt part for a scene")


if __name__ == "__main__":
    sys.exit(main())
