"""Grasps: the candidates for an entity, ranked. The functions take the program's geo object."""
from __future__ import annotations

import numpy as np
from rsr.base.errors import Found
from rsr.base import geom as G
from rsr.base.errors import Stop
from rsr.primitives.timing import timed
from rsr.primitives import grasp as grasp_mod
from rsr.state.world import liftable
from rsr.state import memory as _memory


class GraspCandidate:
    def __init__(self, d, arm):
        self.pose, self.pre, self.width = d["pose"], d["pre"], d["width"]
        self.kind, self.score, self.approach, self.arm = d["kind"], d["score"], d["approach"], arm
        self.offset_from_centroid = d["offset_from_centroid"]
        self.lever = d.get("lever", 0.0)
        self.depth = d.get("depth", 0.0)       # how far the fingers reach past the surface they enter
        # whether a camera has seen past the surface each pad will meet; if not, the object may go on there and the
        # width is only what is seen of it (closing the fingers measures it)
        self.sides_seen = d.get("sides_seen") or [None, None]
        # the finger opening to come in with: None, fully open; a width, where fully open fingers would not fit (the
        # harness narrows the fingers to it before moving to this grasp or its pre-pose)
        self.open_width = d.get("open")

    @property
    def width_known(self):
        return all(x is True for x in self.sides_seen)

    def __repr__(self):
        p = self.pose[:3, 3]
        return (f"Grasp(arm={self.arm}, kind={self.kind}, width={self.width * 1000:.0f}mm"
                f"{'' if self.width_known else ' as seen (one side unseen: closing will measure it)'}, depth={self.depth * 1000:.0f}mm, "
                f"at=[{p[0]:.3f},{p[1]:.3f},{p[2]:.3f}], approach={self.approach}, swing_lever={self.lever * 1000:.0f}mm, "
                + (f"open={self.open_width * 1000:.0f}mm (fingers narrowed to fit), " if self.open_width else "")
                + f"score={self.score:.2f})")


def swing_lever(T_tcp, com):
    """Lever arm (m) with which gravity turns a pinched object about the fingers' closing axis.
    Near zero, the object hangs straight below the pinch and stays put; large, it swings."""
    r = np.asarray(com, dtype=float) - T_tcp[:3, 3]
    return float(abs(np.cross(r, [0.0, 0.0, 1.0]) @ T_tcp[:3, 1]))


def _cands(geo, ent, approach=None, near=None, radius=0.06, source="analytic", guess=False):
    """Grasp candidates in the entity's fitted frame (cached per model version)."""
    H = geo.ctx.H
    # in rehearsal, an object a look in this program has been aimed at counts as seen: the look will decide
    forecast = geo.ctx.mode == "twin" and ent.name in geo.ctx.inspected
    key = (source, forecast, guess, ent.id, H.model.version, ent.held_by, tuple(np.round(geo.ctx.q[:40], 2)) if ent.held_by else None,
           None if approach is None else tuple(np.round(approach, 2)),
           None if near is None else tuple(np.round(near, 3)), radius)
    cache = _memory.of(H).setdefault("_grasp_cache", {})
    if key not in cache:
        if len(cache) > 30:
            cache.clear()
        Ti = G.inv(ent.T)
        pts_fit = G.transform(Ti, ent.pts)
        others = H.model.static_points(exclude=[ent])
        others_fit = G.transform(Ti, others) if len(others) else others
        if ent.held_by is not None:
            # taking something out of a hand: that hand is the thing the fingers must stay clear of
            tw = H.twin
            fk = tw.fk_all(geo.ctx.q)
            names = [nm for nm in tw.arm_link_names[ent.held_by] if nm in tw.link_pts
                     and not any(nm.endswith(x) for x in ("base_link", "link1", "link2"))]
            others = np.concatenate([G.transform(fk[nm], tw.link_pts[nm]) for nm in names])
            others = others[np.linalg.norm(others - ent.center, axis=1) < float(np.linalg.norm(ent.size)) + 0.15]
            others_fit = G.transform(Ti, others) if len(others) else others
        tz = H.model.table["z"] if ent.held_by is None else -1e9
        st = {}
        _memory.of(H).setdefault("_grasp_stats", {})[key] = st
        # just behind a seen surface counts as the object's own shadow (free for a finger) for small things; once a
        # look from another side has not shown more, the shadow is guessed as deep as the object is large
        big = float(ent.size.max())
        behind = (min(0.12, max(0.04, big)) if guess else 0.04) if liftable(ent) else (0.05 if guess else 0.0)
        props = None
        if source == "graspgen":
            from rsr.primitives import graspgen
            props = graspgen.propose(pts_fit, n=200)    # where and from which direction; tested below like any other
            st["proposals"] = len(props)
        cache[key] = grasp_mod.candidates(pts_fit, tz, H.gripper, others=others_fit, stats=st, proposals=props,
                                          approach=None if approach is None else Ti[:3, :3] @ G.unit(approach),
                                          near=None if near is None else G.transform(Ti, np.asarray(near, dtype=float)[None])[0],
                                          radius=radius,
                                          is_free=(lambda p: H.seen_free(G.transform(ent.T, p), margin=0.003, behind=behind))
                                          if ent.held_by is None and not forecast else None,
                                          seen_free=(lambda p: H.seen_free(G.transform(ent.T, p), margin=0.003))
                                          if ent.held_by is None and not forecast else None)
    geo.last_stats = _memory.of(H).get("_grasp_stats", {}).get(key, {})
    return cache[key]


def _feature_fit(geo, ent, dd, near, Tw):
    """How well a pinch agrees with the fitted features of what it closes on: across a bar or a round
    body (closing axis square to its axis, width about its thickness, fingers reaching past its axis)."""
    try:
        feats = ent.features if any(k != "fit" for k in ent.features) else None
        if feats is None:
            return 0.0
        Tm = Tw                                  # features are stored in the fitted frame; Tw takes it to the world
        y, p, a = dd["pose"][:3, 1], dd["pose"][:3, 3], dd["pose"][:3, 0]
        tipc = p + a * geo.ctx.H.gripper["tip_x"]
        bars = []                                # (axis point, axis dir, thickness)
        if near is not None:
            for pl in feats.get("planes", []):
                for b in pl.get("bumps", []):
                    if b.get("elongated"):
                        bars.append((np.array(b["center"]), np.array(b["long_dir"]), max(b["width"], 0.004)))
            for q in feats.get("parts", []):
                if q["length"] > 3 * min(q["size_xyz"]):
                    bars.append((np.array(q["top_center"]), np.array(q["long_dir"]), 0.012))
            for r in feats.get("rods", []):
                bars.append(((np.array(r["p0"]) + np.array(r["p1"])) / 2, np.array(r["dir"]), 2 * r["radius"]))
            near_w = np.asarray(near, dtype=float)
            bars = [b for b in bars if np.linalg.norm((Tm[:3, :3] @ b[0] + Tm[:3, 3]) - near_w) < 0.12]
        cyl = feats.get("cylinder")
        if cyl is not None and near is None:
            bars.append(((np.array(cyl["p0"]) + np.array(cyl["p1"])) / 2, np.array(cyl["axis_dir"]), 2 * cyl["radius"]))
        best = 0.0
        for c0, d0, thick in bars:
            c0, d0 = Tm[:3, :3] @ c0 + Tm[:3, 3], Tm[:3, :3] @ d0
            square = 1.0 - abs(float(y @ d0))                 # 1: closing axis square to the bar
            rel = tipc - c0
            off_axis = rel - (rel @ d0) * d0                  # fingertip centre relative to the bar's axis
            past = float(off_axis @ a)                        # > 0: the tips have gone past the axis
            side = abs(float(off_axis @ y))                   # axis off the middle of the pinch
            s = 0.8 * square - 0.5
            s += 0.4 if (past > -0.002 and side < 0.5 * thick + 0.004) else -0.6
            if dd["width"] > thick + 0.02:
                s -= 0.8                                      # closing on more than the bar itself
            best = max(best, s) if best else s
        return float(best)
    except Exception:
        return 0.0


@timed
def grasps(geo, entity, arm=None, approach=None, n=6, kinds=None, at=None, near=None, radius=0.06, _source=None,
           _guess=False):
    """Reachable parallel-jaw grasps on an entity, best first. Each has .pose, .pre (8 cm back),
    .arm, .width, .kind ('top'|'side'|'tilt'), .approach.
    approach: preferred approach direction (3-vector).  near=point, radius: only grasps around that
    spot (a handle, a knob).  at: 4x4 rigid motion applied to the entity first ("where would I grasp
    it if it stood there?")."""
    H, c = geo.ctx.H, geo.ctx
    ent = H.model.get(entity)
    if ent.missing:
        raise Stop(f"{ent.name} is missing. Inspect its last observed area and confirm its identity before a new grasp.")
    Tw = ent.T if at is None else np.asarray(at) @ ent.T
    arms = [arm] if isinstance(arm, str) else ([arm.name] if arm is not None else list(H.twin.ARMS))
    out = []
    com = (Tw @ np.r_[G.transform(G.inv(ent.T), ent.pts).mean(0), 1.0])[:3]
    carried = liftable(ent) and near is None      # something that will be lifted
    cands = []
    relaxed_kinds = False
    if kinds is None and carried and approach is None:
        kinds = ("top", "side")     # oblique pinches on a free object are the least predictable holds
        relaxed_kinds = True        # ... but better than none: allowed again below if these are out of reach
    mode = getattr(H, "grasp_source", "auto")      # "analytic" | "graspgen" | "auto" (analytic, and GraspGen when that is weak)
    src = _source or ("graspgen" if mode == "graspgen" and near is None and approach is None else "analytic")
    for d in _cands(geo, ent, approach, near, radius, source=src, guess=_guess):
        if kinds and d["kind"] not in kinds:
            continue
        dd = dict(d, pose=Tw @ d["pose"], pre=Tw @ d["pre"], approach=np.round(Tw[:3, :3] @ np.array(d["approach"]), 3).tolist())
        dd["lever"] = swing_lever(dd["pose"], com) if carried else 0.0
        # (how firmly it will hold is not guessed from a width: the fingers measure it when they close)
        dd["score"] = d["score"] - 12.0 * min(dd["lever"], 0.05) + _feature_fit(geo, ent, dd, near, Tw)
        cands.append(dd)
    cands.sort(key=lambda d: -d["score"])
    pool = []
    rej = {"unreachable": 0, "grasp_hits": {}, "pre_hits": {}}
    FLIP = np.diag([1.0, -1.0, -1.0, 1.0])     # the same pinch with the hand turned half a turn about its approach axis
    top = cands[:90]
    variants = [v for dd0 in top for v in (dd0, dict(dd0, pose=dd0["pose"] @ FLIP, pre=dd0["pre"] @ FLIP))]
    found = []
    for a in arms:
        pairs = H.twin.ik_pairs(a, [v["pose"] for v in variants], [v["pre"] for v in variants], c.q)
        done = set()
        for i, (qg, qp) in enumerate(pairs):
            if qg is not None and qp is not None and i // 2 not in done:
                done.add(i // 2)
                found.append((i // 2, a, variants[i], qg, qp))
        rej["unreachable"] += len(top) - len(done)
    found.sort(key=lambda t: t[0])
    pool = [(dd, a, qg, qp) for _, a, dd, qg, qp in found][: 4 * n]
    # the same collision test the motion planner will apply: at the grasp the arm may touch only
    # the entity itself; at the pre-pose it must be clear of everything
    if pool and at is None and ent.held_by is None and H.model.table is not None:
        keep = []
        c.set_scene([ent.name])
        pool = [(dd, a, H.twin.with_opening(a, qg, dd.get("open")), H.twin.with_opening(a, qp, dd.get("open")))
                for dd, a, qg, qp in pool]
        for x in pool:
            col = H.twin.state_collisions(x[1], x[2], env=True)
            if col:
                k = f"{col[0][1]} vs {col[0][2]}"
                rej["grasp_hits"][k] = rej["grasp_hits"].get(k, 0) + 1
            else:
                keep.append(x)
        pool, keep = keep, []
        c.set_scene([])
        for x in pool:
            col = H.twin.state_collisions(x[1], x[3], env=True)
            if col:
                k = f"{col[0][1]} vs {col[0][2]}"
                rej["pre_hits"][k] = rej["pre_hits"].get(k, 0) + 1
            else:
                keep.append(x)
        pool = keep
    geo.grasp_rejects = rej
    res = [GraspCandidate(dd, a) for dd, a, _, _ in pool[:n]]
    unseen = getattr(geo, "last_stats", {}).get("unseen", 0)
    geo.grasp_note = ""
    if unseen and (not res or all(g.depth < 0.02 for g in res)):
        geo.grasp_note = (f"{unseen} candidate grasps on {ent.name} were set aside because a finger would go into space no "
                           f"camera has seen (inside or behind it). Look at it with a wrist camera, inspect('{ent.name}') or "
                           f"inspect('{ent.name}', direction=[...]) from the hidden side, and ask again.")
        if not res:
            geo.why = [geo.grasp_note]
    why = geo.grasp_note or (f"{rej['unreachable']} candidate(s) out of reach for {'/'.join(arms)}; hand would hit: "
                              f"{dict(rej['grasp_hits'], **rej['pre_hits']) or 'nothing'}; {len(cands)} candidate pinches on {ent.name}"
                              + (f" near the given point" if near is not None else ""))
    # Look where it matters before grasping: when fingers were refused for unseen space, or when the best grasp
    # closes on a side no camera has seen past (the back of a body, the inside of a wall), a free hand's wrist
    # camera looks at it from that side, once, and the grasps are found again. Only what stays unseen is guessed.
    blind = [k for k in (0, 1) if res and res[0].sides_seen[k] is False]
    if (_source is None and at is None and ent.held_by is None and getattr(H, "auto_inspect", True) and carried
            and ent.name not in c.inspected and ((unseen >= 8 and (not res or all(g.depth < 0.02 for g in res))) or blind)):
        dirs = [None]
        if blind:
            yw = res[0].pose[:3, 1] * (1.0 if blind[0] == 1 else -1.0)      # toward the unseen side
            dirs = [G.unit(np.array([-yw[0], -yw[1], -1.2])), None]          # from that side and above, looking at it
        for dr in dirs:
            try:
                c.do_inspect(ent.name, direction=dr)
            except Stop as e:
                if "no free hand" in str(e) or "no hand can aim" in str(e) or "can aim its wrist camera" in str(e):
                    continue          # this view is out of reach: try the next, or go on with what is seen
                raise
            except Exception:
                break                 # looking is a help, not a requirement
            again = geo.grasps(entity, arm=arm, approach=approach, n=n, kinds=kinds, at=at, near=near, radius=radius)
            if not again and geo.last_stats.get("unseen", 0):
                # still hidden after looking: guess that what lies just behind it is the object's own shadow
                again = geo.grasps(entity, arm=arm, approach=approach, n=n, kinds=kinds, at=at, near=near, radius=radius,
                                    _guess=True)
            if not again and res:
                again = Found(res, f"grasp on {ent.name}", why)   # the look found nothing better: keep what was seen
            geo.grasp_note = (f"looked at {ent.name} with a wrist camera first ("
                               + ("the best grasp met a side no camera had seen past" if blind else f"{unseen} grasps had been set aside for unseen space")
                               + "). " + (geo.grasp_note or ""))
            return again
    if not res and unseen >= 8 and not _guess and _source is None and at is None and ent.held_by is None:
        # no look could be taken (or none helped): guess the hidden shadow rather than give up
        res2 = geo.grasps(entity, arm=arm, approach=approach, n=n, kinds=kinds, at=at, near=near, radius=radius, _guess=True)
        if res2:
            geo.grasp_note = (f"{unseen} grasps needed space no camera has seen; what lies just behind {ent.name} is "
                               f"guessed to be its own shadow. " + (geo.grasp_note or ""))
            return res2
    if not res and relaxed_kinds and _source is None:
        # nothing reachable from straight above or from the side (far from the shoulder, the hand cannot point
        # straight down): oblique approaches are the ones the arm can still make
        res = geo.grasps(entity, arm=arm, n=n, kinds=("top", "side", "tilt"), at=at, near=near, radius=radius, _source="analytic")
        if res:
            return res
    # a learned grasp generator as a second opinion, only where the geometric sampler has nothing steady to offer
    if (_source is None and mode == "auto" and carried and approach is None and ent.held_by is None and at is None
            and (not res or res[0].lever > 0.025 or res[0].depth < 0.015)):
        try:
            extra = geo.grasps(entity, arm=arm, n=n, kinds=kinds, _source="graspgen")
            res = sorted(list(res) + list(extra), key=lambda g: -g.score)[:n]
        except Exception as e:
            geo.grasp_note = (geo.grasp_note + " " if geo.grasp_note else "") + f"(grasp generator not consulted: {type(e).__name__})"
    c.planned.extend((g.arm, g.pose, g.width, g.width_known, g.pre) for g in res)
    c.openings.extend((g.arm, g.pose, g.pre, g.open_width) for g in res)
    return Found(res, f"grasp on {ent.name}", why)
