"""The context of one run of a program: the state the steps share and the parts that work on it."""
from __future__ import annotations

from rsr.base.policy import SIGMA_LOOK
from rsr.base.errors import Stop
from rsr.execution import grip as _x_grip
from rsr.motion import judge as _x_judge
from rsr.execution import move as _x_move
from rsr.motion import scene as _x_scene
from rsr.runtime import steps as _x_steps
import numpy as np
from rsr.base.policy import policy


# Set by rsr.sdk, which holds the classes a program sees: the arms, geo and skills of a context, and the
# namespace its program runs in.
FACADES = None


NAMESPACE = None


class Ctx:
    def __init__(self, H, mode, horizon=None, *, commit_preview=False):
        self.H, self.mode, self.horizon = H, mode, horizon
        self.commit_preview = commit_preview
        self.q = H.real.qpos().copy()
        self.gap = {a: H.real.finger_gap(a) for a in H.twin.ARMS}
        self.trace: list = []
        self.search_stats = {"find_path_calls": 0, "find_path_found": 0, "batches": {}}
        self.i = 0
        self.arms, self.geo, self.skills = FACADES(self)      # what a program sees of this context (rsr.sdk)
        self.prints: list = []
        self.env_key = None
        self.just_released = {}
        self.last_touch = {}
        self.protected_surfaces = set()
        self.contact_remainders = {}
        self.guided_contact = None
        self.movement_certificates = ()
        self.certificate_model_version = None
        self.movement_checks = {}
        self.fine_region = None
        self.fine_model_version = None
        self.observed_sigmas = {}
        self.env_clouds = None
        self.slots = {}            # what the modules above the runtime keep for the length of this run
        self.observed_line_labels = set()    # labels of moves that may fall back to a line through seen free space
        self.inspected = set()     # entities a wrist camera has been aimed at in this program
        self.planned = []          # (arm, TCP pose, width, width known) of every grasp the solvers returned in this program
        self.openings = []         # (arm, TCP pose, pre-pose, finger opening or None) of the same grasps
        # A weak measured grip still limits carrying speed in the next program.
        self.hold_gap = {a: gap for a, gap in self.gap.items() if H.twin.held(a) is not None}
        self.looked = False      # real run: a look has brought knowledge the rehearsal did not have

    # ------------------------------------------------------------------ helpers
    def entity_names(self, x):
        return _x_scene.entity_names(self, x)

    def opening_geometry(self, points):
        return _x_scene.opening_geometry(self, points)

    def contact_collision_points(self, exclude):
        return _x_scene.contact_collision_points(self, exclude)

    def collision_surface_pair(self, failure):
        return _x_scene.collision_surface_pair(self, failure)

    def scene_trees(self, exclude=()):
        return _x_scene.scene_trees(self, exclude)

    def set_scene(self, exclude):
        return _x_scene.set_scene(self, exclude)

    def use_detailed_opening(self, target):
        # Keep the usual conservative grid outside the observed aperture.
        return _x_scene.use_detailed_opening(self, target)

    def search(self, choices, check, *args, deadline=None, first=True):
        """Evaluate independent paths, preserving preference order."""
        from rsr.runtime.search import search
        return search(self, choices, check, args, deadline, first)

    def save_certificates(self, routes):
        return _x_judge.save_certificates(self, routes)

    def try_observed_line(self, arm, T, q, speed, judge, *, deadline=None):
        return _x_judge.try_observed_line(self, arm, T, q, speed, judge, deadline=deadline)

    def reuse_movement(self, arm, target, linear, speed, judge):
        return _x_judge.reuse_movement(self, arm, target, linear, speed, judge)

    def judge_motion(self, arm, q, path_pos, trees, protected):
        return _x_judge.judge_motion(self, arm, q, path_pos, trees, protected)

    def gate_step(self):
        # Steps certified in rehearsal run. Past that point a step runs only if a look inside the program
        # has since brought new knowledge; it is then judged on the spot, against what is known now.
        return _x_steps.gate_step(self)

    def step_caption(self, text):
        return _x_steps.step_caption(self, text)

    def record_step(self, rec):
        return _x_steps.record_step(self, rec)

    # ------------------------------------------------------------------ actions
    def do_move(self, arm, T, linear, touch, ignore, speed, guard, label, partial=False, probe=False):
        return _x_move.do_move(self, arm, T, linear, touch, ignore, speed, guard, label, partial, probe)

    def do_grip(self, arm, val, label, attach=None, thin=False, width=None, checked_release=False):
        return _x_grip.do_grip(self, arm, val, label, attach, thin, width, checked_release)

    def do_look(self, cams):
        self.gate_step()
        rec = {"op": "look", "cams": cams, "verdict": "FEASIBLE"}
        if self.mode == "real":
            r = self.H.look(cams, annotate=False)
            rec["notes"] = r.get("notes", [])
            self.looked = True
        else:
            # what a look is expected to do: take back the uncertainty that touches have added, and that a memory
            # from an earlier task carries until a look checks it (the real look decides both)
            for e in self.H.model.entities.values():
                e.sigma_touch = min(e.sigma_touch, SIGMA_LOOK)
                e.sigma_recall = min(e.sigma_recall, SIGMA_LOOK)
            self.H.model.version += 1
            self.H.forecast_look(cams)
        self.env_key = None
        return self.record_step(rec)

    def ensure_planning_look(self):
        return _x_steps.ensure_planning_look(self)

    def defer_motion_forecast(self):
        return _x_steps.defer_motion_forecast(self)

    def do_inspect(self, target, arm=None, dist=0.25, direction=None, *, allow_holding=False,
                   favor_new_view=False):
        """Active look: aim the wrist camera of a free hand at an entity (by name) or a 3-D point from
        `dist` metres, capture and fuse. direction: viewing direction (default: from above and in front;
        several are tried). The hand stays there; send it home() when it is in the way."""
        H = self.H
        if not policy(H, "active_views"):
            return {"note": "Use current geometry; active inspection is disabled."}
        entity = None
        try:
            entity = H.model.get(target)
            point = entity.center.copy()
            point[2] += 0.25 * entity.size[2]
        except Exception:
            point = np.asarray(target, dtype=float)
        free = [a for a in H.twin.ARMS if H.twin.held(a) is None and a not in H.gripping]
        selected = arm if isinstance(arm, str) else getattr(arm, "name", None)
        if allow_holding and selected in H.twin.ARMS and selected not in H.gripping:
            if selected not in free:
                free.append(selected)
        order = ([selected] if selected in free else []) if arm is not None else sorted(
            free, key=lambda a: float(np.linalg.norm(point - H.twin.shoulder(a, self.q))))
        for a in order:
            T = self.geo.look_at(a, point, dist=dist, direction=direction, only_if_clear=True,
                                 favor_new_view=favor_new_view)
            if T is None:
                continue
            move = self.arms[a].move(T, guard=allow_holding, label=f"inspect with the {a} wrist camera")
            if move.get("stopped_on_contact") or move.get("partial"):
                raise Stop("wrist inspection stopped before its checked viewpoint")
            result = self.do_look([H.wrist_cam[a]])
            if entity is not None:
                self.inspected.add(entity.name)
            return result
        raise Stop(f"inspect: no {'free ' if arm is None else ''}hand can aim its wrist camera at {np.round(point, 3).tolist()} "
                   f"from {dist} m" + ("" if direction is None else " along that direction")
                   + ("; both hands are busy" if arm is None and not free else "; try another dist or direction"))

    # ------------------------------------------------------------------ program namespace
    def namespace(self):
        return NAMESPACE(self)
