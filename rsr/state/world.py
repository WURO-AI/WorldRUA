"""World model: what the agent knows about the scene, with how well it knows it.

Entities are point sets with a tier, an uncertainty sigma (metres) and optional
parametric features. Everything here is built from RGB-D captures; nothing comes
from the simulator's state.

Tiers: 0 = periphery (seen from far, coarse), 1 = object proxy (segmented, OBB),
2 = fovea (parametric features fitted, or seen from close range).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..base import geom as G
from ..base.policy import RANGE_PERCENTILE

VOXEL = 0.003


def sensor_bias(z):
    """Range-dependent depth error of the cameras (from the camera data sheet)."""
    return 0.0004 + 0.0020 * np.asarray(z, dtype=float) ** 2


VIEWER = None       # set by the harness: where the head camera is (plane normals are reported facing it)
FREE_FN = None      # set by the harness: points (N,3) -> bool (N,), True where some camera has seen empty space
DESCRIBE = None     # set by rsr.perception: points -> parametric features (perception.features.describe)


_POINT_KEYS = {"center", "p0", "p1", "root", "tip", "hole_center", "top_center", "bottom_center", "floor_center", "open_top_center"}
_DIR_KEYS = {"axis_dir", "long_axis", "direction", "hole_axis", "bar_dir", "dir", "normal", "u_dir", "v_dir", "long_dir", "up"}


def _move_features(obj, T):
    """Features follow the object: points are moved by T, directions rotated."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in _POINT_KEYS and v is not None:
                out[k] = [round(float(x), 4) for x in (T[:3, :3] @ np.asarray(v, dtype=float) + T[:3, 3])]
            elif k in _DIR_KEYS and v is not None:
                out[k] = [round(float(x), 4) for x in (T[:3, :3] @ np.asarray(v, dtype=float))]
            else:
                out[k] = _move_features(v, T)
        return out
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        return [_move_features(v, T) for v in obj]
    return obj


class FeatureDict(dict):
    """Features of an entity. A missing key explains itself instead of raising a bare KeyError."""

    def __init__(self, d, name):
        super().__init__(d)
        self._name = name

    def __missing__(self, key):
        raise KeyError(f"{self._name} has no '{key}' feature as it is seen now; it has {sorted(self.keys())}. "
                       f"Features are refitted after every look: check with .f.get('{key}') or look/describe again "
                       f"(an object lying differently, or seen only in part, fits differently).")


BESIDE = 0.35      # how far beyond the table's edge things are taken into the model
_NO_DEFAULT = object()


class Entity:
    def __init__(self, eid: int, pts, cols, rng):
        self.id = eid
        self.name = f"e{eid}"
        self.pts = np.asarray(pts, dtype=np.float32)
        self.cols = np.asarray(cols, dtype=np.uint8)
        self.rng = np.asarray(rng, dtype=np.float32)  # closest range each point was seen from
        self.features: dict = {}
        self._feature_points = None
        self.sigma_touch = 0.0   # added by touches, removed by looks
        self.sigma_recall = 0.0  # scene memory (rsr/scene_memory): added when it comes from an earlier task in this
        #                          scene, removed by a look that sees it
        self.recalled = None     # scene memory: what this task's looks made of it (the agent's `memory:` mark)
        self.T = np.eye(4)       # where the object is now, relative to where it was when its features were fitted
        self.provenance = "seen"
        self.held_by = None
        self.missing = False
        self._tree = None

    # -- features, fitted on demand
    @property
    def f(self):
        """Parametric features of this entity (dict): obb, base, cylinder, protrusions, rods, planes."""
        if not any(k != "fit" for k in self.features):
            feats = DESCRIBE(self.pts, viewer=VIEWER, cols=self.cols if len(self.cols) == len(self.pts) else None)
            # a place to lower something in must have been SEEN to be empty all the way up: unseen is not free
            if FREE_FN is not None:
                for cav in feats.get("cavities", []):
                    keep = []
                    for sp in cav.get("drop_spots", []):
                        c = np.array(sp["center"])
                        zs = np.linspace(c[2] + 0.03, cav["rim_z"] + 0.12, 8)
                        ring = [(0, 0)] + [(0.6 * sp["clear_radius"] * np.cos(a), 0.6 * sp["clear_radius"] * np.sin(a)) for a in np.arange(0, 6.2, 1.57)]
                        col = np.array([[c[0] + dx, c[1] + dy, z] for z in zs for dx, dy in ring])
                        if float(np.mean(FREE_FN(col))) > 0.85:
                            keep.append(sp)
                    if cav.get("drop_spots") and not keep:
                        cav["note"] = ("no drop spot yet: no camera has seen the space above its floor to be empty; "
                                       "look into it from above with a wrist camera (inspect) to get them")
                    cav["drop_spots"] = keep
            self.features = dict(feats)
            self._feature_points = self.pts.copy()
            rm = [feats[k]["rmse"] for k in ("cylinder", "base") if k in feats]
            rm += [x["rmse"] for x in feats.get("planes", [])[:1]] + [x["rmse"] for x in feats.get("rods", [])[:1]]
            if rm:
                self.features["fit"] = {"rmse": float(min(rm)), "n_views": 1}
        feats = {k: v for k, v in self.features.items() if k != "fit"}
        if not np.allclose(self.T, np.eye(4), atol=1e-9):
            feats = _move_features(feats, self.T)
        return FeatureDict(feats, self.name)

    # -- geometry summaries
    @property
    def tree(self):
        if self._tree is None:
            self._tree = cKDTree(self.pts)
        return self._tree

    def set_points(self, pts, cols=None, rng=None):
        self.pts = np.asarray(pts, dtype=np.float32)
        if cols is not None:
            self.cols = np.asarray(cols, dtype=np.uint8)
        if rng is not None:
            self.rng = np.asarray(rng, dtype=np.float32)
        self._tree = None

    def update_observation(self, points, colors, ranges, point_tree=None):
        """Reuse fitted features only when the new cloud confirms the same surface."""
        retain = self._confirms_current_features(points, point_tree)
        if retain and self._feature_points is None:
            self._feature_points = self.pts.copy()
        self.set_points(points, colors, ranges)
        self.missing = False
        self.sigma_touch = 0.0
        if not retain:
            self.features = {}
            self._feature_points = None
        self.T = np.eye(4)

    def _confirms_current_features(self, points, point_tree):
        reference = self.pts if self._feature_points is None else self._feature_points
        if (not self.features or self.missing or self.sigma_touch
                or not np.allclose(self.T, np.eye(4), atol=1e-9)
                or abs(len(points) - len(reference)) > .045 * len(reference)):
            return False
        if np.array_equal(points, reference):
            return True
        if (np.max(np.abs(points.min(0) - reference.min(0))) > .003
                or np.max(np.abs(points.max(0) - reference.max(0))) > .003):
            return False
        previous_tree = self.tree if reference is self.pts else cKDTree(reference)
        previous_distances = previous_tree.query(points, distance_upper_bound=.003)[0]
        if not np.isfinite(previous_distances).all():
            return False
        tree = cKDTree(points) if point_tree is None else point_tree
        return bool(np.isfinite(tree.query(reference, distance_upper_bound=.003)[0]).all())

    @property
    def center(self):
        return (self.pts.min(0) + self.pts.max(0)) / 2

    @property
    def size(self):
        return self.pts.max(0) - self.pts.min(0)

    @property
    def min_range(self):
        return float(np.percentile(self.rng, RANGE_PERCENTILE)) if len(self.rng) else 9.9

    @property
    def tier(self):
        if self.features.get("fit"):
            return 2
        return 2 if self.min_range < 0.45 else 1

    @property
    def sigma(self):
        """Bound on surface position error: sensor bias at the best viewing range, the residual
        of the parametric fit when there is one, plus whatever touches have added, plus what a memory from
        an earlier task leaves until a look has checked it."""
        s = float(sensor_bias(self.min_range))
        fit = self.features.get("fit")
        if fit and fit.get("rmse") is not None:
            s = float(np.hypot(s * 0.5, fit["rmse"] / max(1.0, np.sqrt(fit.get("n_views", 1)))))
        return s + self.sigma_touch + self.sigma_recall

    @property
    def color(self):
        """Dominant colour as a word, from the median of the more saturated half of the points."""
        if len(self.cols) != len(self.pts) or len(self.cols) < 5:
            return None
        import colorsys
        c = self.cols.astype(float) / 255.0
        sat = c.max(1) - c.min(1)
        c = c[sat >= np.median(sat)]
        r, g, b = np.median(c, axis=0)
        h, sv, v = colorsys.rgb_to_hsv(r, g, b)
        if sv < 0.18:
            return "black" if v < 0.25 else ("white" if v > 0.8 else "grey")
        if v < 0.2:
            return "black"
        h *= 360
        for lim, nm in ((15, "red"), (40, "orange" if v > 0.55 else "brown"), (70, "yellow"), (165, "green"),
                        (200, "cyan"), (260, "blue"), (300, "purple"), (340, "pink"), (361, "red")):
            if h < lim:
                return nm

    def summary(self):
        c, sz = self.center, self.size
        out = {
            "color": self.color,
            "id": self.id, "name": self.name, "tier": self.tier, "points": int(len(self.pts)),
            "center": [round(float(v), 4) for v in c], "size": [round(float(v), 4) for v in sz],
            "top_z": round(float(self.pts[:, 2].max()), 4),
            "sigma_mm": round(self.sigma * 1000, 2), "closest_view_m": round(self.min_range, 3),
            "held_by": self.held_by, "missing": self.missing, "touching": list(getattr(self, "touching", []) or []),
            "features": sorted(k for k in self.features if k != "fit"),
        }
        if self.recalled:        # only with scene memory (runner --scene)
            out["memory"] = self.recalled
        return out


class WorldModel:
    def __init__(self):
        self.entities: dict[int, Entity] = {}
        self.table = None           # dict(z, bounds)
        self.cloud = np.zeros((0, 3), np.float32)   # fused, above-table, non-robot
        self.cols = np.zeros((0, 3), np.uint8)
        self.rng = np.zeros((0,), np.float32)
        self.version = 0
        self.robot_tree = None
        self.next_id = 1
        self.log: list = []

    # ------------------------------------------------------------------ access
    def get(self, key, default=_NO_DEFAULT):
        if isinstance(key, Entity):
            return key
        if isinstance(key, (int, np.integer)) or (isinstance(key, str) and key.isdigit()):
            entity = self.entities.get(int(key))
        else:
            entity = next((e for e in self.entities.values() if e.name == key), None)
            if entity is None and isinstance(key, str) and key.startswith("e") and key[1:].isdigit():
                entity = self.entities.get(int(key[1:]))
        if entity is not None:
            return entity
        if default is not _NO_DEFAULT:
            return default
        raise KeyError(f"no entity named {key!r}; known: {[e.name for e in self.entities.values()]}")

    __getitem__ = get

    def names(self):
        return [e.name for e in self.entities.values()]

    keys = names

    def items(self):
        return [(e.name, e) for e in self.entities.values()]

    def values(self):
        return list(self.entities.values())

    def __iter__(self):
        return iter(self.names())

    def __len__(self):
        return len(self.entities)

    def summary(self):
        return {"version": self.version, "table_z": None if self.table is None else round(self.table["z"], 4),
                "entities": [e.summary() for e in self.entities.values() if not e.missing]}

    # ------------------------------------------------------------------ fusion

    # ------------------------------------------------------------------ one object seen as several
    def merge(self, a, b):
        """Two entities are one object (the image says so): join them, and remember, so that later looks
        which again see its parts apart keep them together."""
        ea, eb = self.get(a), self.get(b)
        if ea is eb:
            return ea
        named = [e for e in (ea, eb) if e.name != f"e{e.id}"]
        keep = named[0] if named else max((ea, eb), key=lambda e: len(e.pts))
        other = eb if keep is ea else ea
        same = len(keep.cols) == len(keep.pts) and len(other.cols) == len(other.pts)
        keep.set_points(np.concatenate([keep.pts, other.pts]),
                        np.concatenate([keep.cols, other.cols]) if same else None,
                        np.concatenate([keep.rng, other.rng]) if len(keep.rng) == len(keep.pts) and len(other.rng) == len(other.pts) else None)
        keep.features = {}
        keep.joined = True
        del self.entities[other.id]
        self.version += 1
        return keep

    # ------------------------------------------------------------------ touches
    def hold(self, ent: Entity, arm: str, sigma_touch: float):
        ent.held_by = arm
        ent.handled = True      # the robot has moved it: it is an object of its own from now on
        ent.sigma_touch += sigma_touch
        ent.sigma_recall = 0.0  # from now on the robot's own touches account for where it is, not scene memory
        if len(self.cloud) and len(ent.pts):
            d, _ = ent.tree.query(self.cloud, k=1, distance_upper_bound=0.01)
            keep = d > 0.006
            self.cloud, self.cols, self.rng = self.cloud[keep], self.cols[keep], self.rng[keep]
        self.version += 1

    def release(self, ent: Entity, pts_world: np.ndarray, sigma_touch: float):
        ent.held_by = None
        ent.sigma_touch += sigma_touch
        ent.set_points(pts_world)
        ent.features = {}
        ent.T = np.eye(4)        # features are refitted where it now rests: that is its new reference pose
        self.cloud = np.concatenate([self.cloud, ent.pts])
        self.cols = np.concatenate([self.cols, ent.cols if len(ent.cols) == len(ent.pts) else np.zeros((len(ent.pts), 3), np.uint8)])
        self.rng = np.concatenate([self.rng, ent.rng if len(ent.rng) == len(ent.pts) else np.full(len(ent.pts), 9.9, np.float32)])
        self.version += 1

    @staticmethod
    def part_at(P, at, ang=20.0):
        """The object at `at` (x, y) among points P that also hold what it rests on or in (an egg in a basket, a tool in
        a box, a mallet on its rest): grown from the highest point near `at` through neighbours where the surface is
        smooth or bends convexly, stopping at the concave creases where one thing meets another. Returns a mask, or
        None when no separate part is found (it grew over nearly everything, or it is a flat floor at the bottom)."""
        from scipy.spatial import cKDTree
        P = np.asarray(P, dtype=float)
        tree = cKDTree(P)
        dnn, idx = tree.query(P, k=min(16, len(P)))
        Q = P[idx] - P[idx].mean(1, keepdims=True)
        n = np.linalg.eigh(np.einsum("nki,nkj->nij", Q, Q))[1][:, :, 0]          # local surface normals
        view = VIEWER if VIEWER is not None else np.array([0.0, 0.0, 2.0])
        n *= np.where(np.einsum("ni,ni->n", n, view - P) < 0, -1.0, 1.0)[:, None]   # facing the cameras
        r = float(np.clip(2.5 * np.median(dnn[:, 1]), 0.004, 0.012))
        d = np.linalg.norm(P[:, :2] - np.asarray(at, dtype=float)[:2], axis=1)
        near = np.where(d < 0.025)[0]
        seed = int(near[np.argmax(P[near, 2])]) if len(near) else int(np.argmin(d))
        cos_t = np.cos(np.radians(ang))
        m = np.zeros(len(P), bool)
        m[seed] = True
        front = [seed]
        while front:
            nxt = []
            for p in front:
                for q in tree.query_ball_point(P[p], r):
                    if m[q]:
                        continue
                    dv, dn = P[q] - P[p], n[q] - n[p]
                    if float(n[p] @ n[q]) > cos_t or float(dn @ dv) > 0.15 * float(np.linalg.norm(dv) * np.linalg.norm(dn)):
                        m[q] = True
                        nxt.append(q)
            front = nxt
        k = int(m.sum())
        if k < 30 or len(P) - k < 30 or k > 0.85 * len(P):
            return None
        flat = float(np.mean(np.abs(n[m, 2]) > 0.9)) > 0.8 and float(np.ptp(P[m, 2])) < 0.015
        if flat and float(P[m, 2].min()) < float(P[:, 2].min()) + 0.008:
            return None          # the floor of a container or the top of a support, not a thing on it
        return m

    def split(self, key, at=None):
        """One entity is really two objects that touch. With `at` (a point on one of them), the one at that point is
        taken out of what it rests on or in, or touches (part_at: an egg out of a basket, a tool out of a box); where no
        such part is found, and without `at`, its points are divided into two groups side by side (2-means on x, y).
        Both are kept apart from now on (both count as handled, so later looks do not join them again).
        Returns (the old one, the new one)."""
        e = self.get(key)
        P = np.asarray(e.pts, dtype=float)
        if len(P) < 80:
            raise ValueError(f"{e.name} has too few points to split")
        m = self.part_at(P, at) if at is not None else None
        if m is None:
            xy = P[:, :2]
            if at is not None:
                i0 = int(np.argmin(np.linalg.norm(xy - np.asarray(at, dtype=float)[:2], axis=1)))
            else:
                i0 = int(np.argmax(np.linalg.norm(xy - xy.mean(0), axis=1)))
            i1 = int(np.argmax(np.linalg.norm(xy - xy[i0], axis=1)))
            c = np.stack([xy[i0], xy[i1]])
            for _ in range(25):
                lab = np.argmin(np.linalg.norm(xy[:, None, :] - c[None], axis=2), axis=1)
                for k in (0, 1):
                    if np.any(lab == k):
                        c[k] = xy[lab == k].mean(0)
            m = lab == 1
        if m.sum() < 30 or (~m).sum() < 30:
            raise ValueError(f"{e.name} does not divide into two parts side by side")
        cols_ok = len(e.cols) == len(P)
        rng_ok = len(e.rng) == len(P)
        new = Entity(self.next_id, P[m], e.cols[m] if cols_ok else np.zeros((int(m.sum()), 3), np.uint8),
                     e.rng[m] if rng_ok else np.full(int(m.sum()), 9.9, np.float32))
        self.next_id += 1
        e.set_points(P[~m], e.cols[~m] if cols_ok else None, e.rng[~m] if rng_ok else None)
        e.features, new.features = {}, {}
        e.handled = new.handled = True
        e.joined = False
        self.entities[new.id] = new
        self.version += 1
        return e, new

    def supported(self, ent: Entity, gap=0.04) -> bool:
        """Is something seen right under this entity to hold it up (the table, or another thing's points)?"""
        P = np.asarray(ent.pts, dtype=float)
        if not len(P):
            return True
        z_low = float(P[:, 2].min())
        foot = P[P[:, 2] < z_low + 0.015]
        lo, hi = foot[:, :2].min(0) - 0.01, foot[:, :2].max(0) + 0.01
        b, tz = self.table["bounds"], self.table["z"]
        c = foot[:, :2].mean(0)
        if b[0] <= c[0] <= b[1] and b[2] <= c[1] <= b[3] and z_low - tz < gap:
            return True
        for e in self.entities.values():
            if e is ent or e.missing or e.held_by is not None or not len(e.pts):
                continue
            Q = e.pts
            m = (Q[:, 0] > lo[0]) & (Q[:, 0] < hi[0]) & (Q[:, 1] > lo[1]) & (Q[:, 1] < hi[1]) & \
                (Q[:, 2] > z_low - gap) & (Q[:, 2] < z_low + 0.02)
            if m.sum() >= 10:
                return True
            # resting against or hanging on something: another thing's points touch it anywhere
            box = np.all((Q > P.min(0) - 0.02) & (Q < P.max(0) + 0.02), axis=1)
            if box.sum() >= 5 and float(ent.tree.query(Q[box], k=1)[0].min()) < 0.012:
                return True
        return False

    def fell(self, ent: Entity):
        """Let go above nothing seen to hold it: it has fallen somewhere. It leaves the model (no ghost left in the air)
        until a look finds it again."""
        self.forget(ent)
        ent.held_by = None
        ent.missing = True
        self.version += 1

    def forget(self, key):
        """Drop what the model holds of an entity: it has been moved by the robot in a way the cameras cannot correct
        (a drawer pulled out leaves its old front hidden behind the new one). The next look rebuilds it from what is
        seen now."""
        e = self.get(key)
        if len(self.cloud) and len(e.pts):
            d, _ = e.tree.query(self.cloud, k=1, distance_upper_bound=0.01)
            keep = d > 0.006
            self.cloud, self.cols, self.rng = self.cloud[keep], self.cols[keep], self.rng[keep]
        e.features = {}
        self.version += 1

    # ------------------------------------------------------------------ collision views
    def _ids(self, names):
        """ids of the named entities that still exist (a name can outlive its entity when segments are rebuilt)"""
        out = set()
        for x in names:
            if x == "table":
                continue
            try:
                out.add(self.get(x).id)
            except KeyError:
                pass
        return out

    def static_points(self, exclude=()):
        ex = self._ids(exclude)
        chunks = [e.pts for e in self.entities.values() if e.id not in ex and e.held_by is None and not e.missing]
        return np.concatenate(chunks) if chunks else np.zeros((0, 3), np.float32)

    def table_points(self, step=0.02):
        b, z = self.table["bounds"], self.table["z"]
        xs, ys = np.arange(b[0], b[1], step), np.arange(b[2], b[3], step)
        gx, gy = np.meshgrid(xs, ys)
        return np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)], axis=1)

    def trees(self, exclude=()):
        ex = self._ids(exclude)
        out = {e.name: e.tree for e in self.entities.values()
               if e.id not in ex and e.held_by is None and not e.missing and len(e.pts)}
        if "table" not in exclude:
            if getattr(self, "_table_tree", None) is None:
                self._table_tree = cKDTree(self.table_points(0.01))
            out["table"] = self._table_tree
        return out


def liftable(ent):
    """Something a hand lifts and carries (not a fixture worked by a handle): small in at least two of its three
    extents. A tall bottle or a long tool counts; a basket, a plate or a cabinet does not."""
    return float(sorted(np.asarray(ent.size, dtype=float))[1]) < 0.16
