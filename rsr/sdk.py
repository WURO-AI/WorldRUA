"""Runtime for agent programs: the same program runs against the twin (rehearsal)
and against the real robot (commit).

One rule drives it: a touch adds uncertainty to the model, a look removes some, and a
program runs on the real robot only as far as its verdict is decided.
"""
from __future__ import annotations


import numpy as np

from .base import geom as G

from .base.errors import DeferToObservation, Found, Stop  # noqa: F401  (also the names other code takes from here)
from .base.policy import (DEFAULT_POLICY, K_CONF, PEN, SIGMA_LOOK, SIGMA_ROBOT, SIGMA_TOUCH,  # noqa: F401
                          policy)
from .motion import judge as _x_judge, scene as _x_scene
from .execution import grip as _x_grip, move as _x_move
from .runtime import steps as _x_steps
from .primitives import geo as _x_geo, observe as _x_observe, transfer as _x_transfer
from .primitives.arm import ArmPrimitives
from .runtime import ctx as _runtime_ctx
from .runtime.ctx import Ctx  # noqa: F401
from .runtime.program import run_program  # noqa: F401
from .skills.placement import solve as _x_solve, intent, backward


class Arm(ArmPrimitives):
    """An arm as a program sees it: the primitives, and the checked release of the placement family."""

    def close(self, attach=None, label=None, thin=False):
        intent.record_choice(self.ctx, self)
        return super().close(attach=attach, label=label, thin=thin)

    def release_at(self, entity, target, *cams):
        """Verify a held payload at a selected placement target, open, retreat and inspect."""
        from .skills.placement import gate
        return gate.release_at(self.ctx, self, entity, target, cams)

    def verify_place(self, entity, target=None, *cams):
        """Check again with a fresh target or the SDK's most recent checked release."""
        from .skills.placement import gate
        return gate.verify_place(self.ctx, entity, target, cams)


class Geo:
    """Geometry helpers available to programs as `geo`."""

    def __init__(self, ctx):
        self.ctx = ctx
        self.why = []
        self.grasp_note = ""     # what the last grasps() query has to say (agent/CLAUDE.md); empty until then
        self.spent = {}
        self.shallow_enclosures = {}
        for fn in ("unit", "make_T", "inv", "frame", "shift", "rot", "rotate_about", "arc", "transform",
                   "angle_between", "rot_angle"):
            setattr(self, fn, getattr(G, fn))

    def grasps(self, entity, arm=None, approach=None, n=6, kinds=None, at=None, near=None, radius=0.06, _source=None,
               _guess=False, *, into=None, handover_to=None, preserve=None, goal=None, entry=None, budget_s=6., regrasp_by=None):
        """Before picking, name the next constraint. Only forecast paths, never execute them."""
        args = dict(arm=arm, approach=approach, n=n, kinds=kinds, at=at, near=near, radius=radius,
                    _source=_source, _guess=_guess)
        return intent.grasps(self, entity, args, into, handover_to, preserve, goal, entry, budget_s, regrasp_by)

    def goal(self, *, through=None, above=None, align=None, at=None, along=None, axis_tol=None):
        """Match a hole to a bar, or a point and axis to a target. above=(high, low) uses current object points."""
        return backward.goal(through, above, align, at, along, axis_tol)

    def fit(self, src_point, src_axis, dst_point, dst_axis, *, along=None, back=.06, both_directions=False):
        """Build a goal for grasps(goal=...) or solve_place(entity, **goal) from measured features."""
        return dict(src_point=src_point, src_axis=src_axis, dst_point=dst_point, dst_axis=dst_axis,
                    along=along, back=back, both_directions=both_directions)

    def side_cavity(self, entity):
        return _x_geo.side_cavity(self, entity)

    def point(self, camera, u, v):
        return _x_geo.point(self, camera, u, v)

    def entry_routes(self,entity,target,*,arm=None,entry=None):
        return _x_solve.entry_routes(self, entity, target, arm=arm, entry=entry)

    def floor_target(self, support, floor, *, enclosure=None, entry=None):
        return _x_solve.floor_target(self, support, floor, enclosure=enclosure, entry=entry)

    def opening_target(self, support, floor, edge_u, edge_v, *, enclosure=None):
        return _x_solve.opening_target(self, support, floor, edge_u, edge_v, enclosure=enclosure)

    def placement_target(self, support, mode, *, xy=None, cavity=0, spot=0, enclosure=None, payload=None):
        target = _x_solve.placement_target(self, support, mode, xy=xy, cavity=cavity, spot=spot, enclosure=enclosure)
        if payload is not None:
            intent.bind(self.ctx, payload, target)
        return target

    def solve_side_place(self, entity, appliance, *, back=0.18, n=5, budget_s=20,
                         grasp_kinds=("side", "tilt", "top")):
        return _x_solve.solve_side_place(self, entity, appliance, back=back, n=n, budget_s=budget_s, grasp_kinds=grasp_kinds)

    def solve_place(self, entity, src_point, src_axis, dst_point, dst_axis, arms=None, back=0.06, n_spin=18,
                    both_directions=True, at=None, max_grasps=10, n=5, axis_tol=0.0,
                    approach_axis=None, grasp_kinds=None, budget_s=None, side_cavity=None,
                    *, entry_rise=0.0, grasp_candidates=None, preferred_wrist_axis=None, along=None, above=None, through=None):
        options = _x_transfer.solve_place(self, entity, src_point, src_axis, dst_point, dst_axis, arms, back, n_spin, both_directions, at, max_grasps, n, axis_tol, approach_axis, grasp_kinds, budget_s, side_cavity, entry_rise=entry_rise, grasp_candidates=grasp_candidates, preferred_wrist_axis=preferred_wrist_axis, along=along, above=above, through=through)
        if (through is not None or above is not None) and self.ctx.H.model.get(entity).held_by:
            best = options[0] if options else None
            self.ctx.search_stats.setdefault("terminal", []).append(dict(
                count=len(options), rise_m=getattr(best, "rise", None),
                tilt_rad=float(best.tilt) if best else None, back_m=float(back)))
        return options

    def solve_tilt(self, arm, angle, at=None, n_axes=12, steps=5):
        return _x_transfer.solve_tilt(self, arm, angle, at, n_axes, steps)

    def put_down_pose(self, arm, xy, yaw=0.0):
        return _x_transfer.put_down_pose(self, arm, xy, yaw)

    def solve_handover(self, entity, giver, taker, src_point=None, src_axis=None, dst_point=None, dst_axis=None, back=0.06,
                       xs=(0.0, -0.08, 0.08, 0.16, -0.16), ys=(-0.12, -0.04, -0.2, 0.04), n_yaw=8, *, goal=None, budget_s=10.):
        """After lifting, plan a set-down for the next grip with goal=geo.goal(...) or explicit matching constraints."""
        if goal is not None:
            if any(v is not None for v in (src_point, src_axis, dst_point, dst_axis)):
                raise ValueError("pass only goal or the four matching features")
            return backward.held(self, entity, giver, taker, goal, xs, ys, n_yaw, budget_s)
        return _x_transfer.solve_handover(self, entity, giver, taker, src_point, src_axis, dst_point, dst_axis, back, xs, ys, n_yaw)

    def look_at(self, arm, point, dist=0.25, direction=None, only_if_clear=False, *, favor_new_view=False):
        return _x_observe.look_at(self, arm, point, dist, direction, only_if_clear, favor_new_view=favor_new_view)

    def find_path(self, arm, paths, *, linear=False, budget_s=10.):
        return _x_geo.find_path(self, arm, paths, linear=linear, budget_s=budget_s)

    def reachable(self, arm, T):
        return _x_geo.reachable(self, arm, T)

    def align(self, T_tcp, src_point, src_axis, dst_point, dst_axis, spin=0.0):
        return _x_geo.align(self, T_tcp, src_point, src_axis, dst_point, dst_axis, spin)

    def hinge_from_planes(self, plane_before, plane_after):
        return _x_geo.hinge_from_planes(self, plane_before, plane_after)

    def held_points(self, arm):
        return _x_geo.held_points(self, arm)


class Skills:
    """Placement procedures available to programs as `skills`: each plans, moves and checks on its own, built from
    the contact primitives (arm.guide), observed targets (geo.*_target) and the release gate (arm.release_at)."""

    def __init__(self, ctx):
        self.ctx = ctx

    def _hand(self, entity, arm):
        """The named arm (an Arm or its name); without one, the arm holding `entity`, else the only arm."""
        arms = self.ctx.arms
        if arm is not None:
            if isinstance(arm, str):
                if arm not in arms:
                    raise Stop(f"no arm named {arm!r}; arms: {sorted(arms)}")
                return arms[arm]
            return arm
        holding = [hand for hand in arms.values() if hand.holding() == entity]
        if holding:
            return holding[0]
        if len(arms) == 1:
            return next(iter(arms.values()))
        raise Stop("name the arm")

    def place_contained(self, entity, support, *, cavity=0, arm=None, budget_s=40):
        """Pick and seat an object in an observed open cavity with a checked route before pickup and after lift."""
        from .skills import container

        return container.place(self.ctx, entity, support, cavity, arm, budget_s)

    def place_shallow(self, entity, support, *, xy=None, cavity=0, arm=None, budget_s=None, enclosure=None,
                      short_steps=None, entry_first=True):
        """Find a verified low release. With a named enclosure, check drawer access before pickup."""
        from .skills import container

        if budget_s is None:
            budget_s = container.SHALLOW_PLANNING_BUDGET_S
        if short_steps is None:
            short_steps = True
        # the enclosure named here is what geo.placement_target uses for a shallow target on this support meanwhile
        previous = self.ctx.geo.shallow_enclosures.get(support)
        if enclosure is not None:
            self.ctx.geo.shallow_enclosures[support] = enclosure
        try:
            return container.place(self.ctx, entity, support, cavity, arm, budget_s,
                                   mode="shallow_drop", xy=xy, enclosure=enclosure, short_steps=short_steps,
                                   entry_first=entry_first)
        finally:
            if previous is None:
                self.ctx.geo.shallow_enclosures.pop(support, None)
            else:
                self.ctx.geo.shallow_enclosures[support] = previous

    def close_drawer(self, drawer, payload, outward=None, *, enclosure=None, contact=None, stroke=.20, arm=None):
        """Push the observed low drawer front along its rail with inclined fingers."""
        from .skills import drawer as drawer_skill

        return drawer_skill.close_drawer(self.ctx, drawer, payload, outward, contact, stroke, arm, enclosure)

    def extend_drawer(self, drawer, enclosure, *, xy=None, stroke=.055, arm=None, observe_for_replan=False):
        """Reveal more of the observed drawer floor with a guarded pull before picking up the payload."""
        from .skills import drawer as drawer_skill

        return drawer_skill.extend_drawer(self.ctx, drawer, enclosure, xy=xy, stroke=stroke, arm=arm,
                                          observe_for_replan=observe_for_replan)

    def seat(self, entity, target, *, arm=None):
        """Seat a held payload at an observed opening with guarded contact, then release it there."""
        from .skills.seating import seat
        return seat(self.ctx,self._hand(entity, arm),entity,target)

    def handover(self, entity, to, *, at=None):
        """Take a new look at the offered object, then transfer it to the other hand."""
        return intent.handover(self.ctx, entity, to, at)

    def insert(self, entity, target, entry=None, *, arm=None):
        """Carry a held payload into a side opening along a fitted entry route, then release it."""
        from .skills.side_opening import insert
        return insert(self.ctx,self._hand(entity, arm),entity,target,entry)

    def advance_on_support(self, entity, target, *, arm=None):
        """Push a load left supported at a side mouth further in with empty fingers."""
        from .skills.side_opening import advance_on_support
        return advance_on_support(self.ctx,self._hand(entity, arm),entity,target)


def namespace(ctx):
    H = ctx.H

    def look(*cams):
        """Capture with the given cameras and fuse; with none given, every fixed camera of this platform.
        In rehearsal this only marks where the look happens."""
        return ctx.do_look(list(cams) or list(H.fixed_cams))

    def log(*a):
        ctx.prints.append(" ".join(str(x) for x in a))

    def inspect(target, arm=None, dist=0.25, direction=None):
        """Active look: aim the wrist camera of a free hand at an entity (by name) or a 3-D point from
        `dist` metres, capture and fuse. direction: viewing direction (default: from above and in front;
        several are tried). The hand stays there; send it home() when it is in the way."""
        return ctx.do_inspect(target, arm, dist, direction)

    return {"np": np, "point":ctx.geo.point, **ctx.arms, "arms": dict(ctx.arms), "M": H.model, "geo": ctx.geo,
            "skills": ctx.skills, "look": look, "inspect": inspect, "print": log, "log": log, "Stop": Stop, "MODE": ctx.mode,
            "table_z": H.model.table["z"] if H.model.table else None, "gripper": dict(H.gripper)}


_runtime_ctx.FACADES = lambda ctx: ({a: Arm(ctx, a) for a in ctx.H.twin.ARMS}, Geo(ctx), Skills(ctx))
_runtime_ctx.NAMESPACE = namespace
