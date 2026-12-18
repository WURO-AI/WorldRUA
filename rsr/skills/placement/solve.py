"""Placement targets and side-entry solutions as a program asks for them (geo.placement_target and its
relatives). The functions take the program's geo object."""
from __future__ import annotations

from rsr.base.errors import Found
from rsr.base import geom as G
from rsr.base.errors import Stop
import numpy as np
from rsr.skills.placement import geometry as placement
from rsr.skills.placement import spec as _spec


def entry_routes(geo,entity,target,*,arm=None,entry=None):
    from rsr.skills.side_opening import entry_routes
    name=arm or geo.ctx.H.model.get(entity).held_by
    if name not in geo.ctx.arms:
        raise Stop("observe a held payload before fitting entry poses")
    return entry_routes(geo.ctx,geo.ctx.arms[name],entity,target,entry)


def floor_target(geo, support, floor, *, enclosure=None, entry=None):
    from rsr.skills.placement.targets import floor_target
    return floor_target(geo.ctx,support,floor,enclosure,entry)


def opening_target(geo, support, floor, edge_u, edge_v, *, enclosure=None):
    from rsr.skills.placement.targets import opening_target
    return opening_target(geo.ctx,support,floor,edge_u,edge_v,enclosure)


def placement_target(geo, support, mode, *, xy=None, cavity=0, spot=0, enclosure=None):
    """Select from surface, contained, drop, and side using observed geometry."""
    from rsr.skills.placement import observation as placement_observation

    try:
        H = geo.ctx.H
        ent = H.model.get(support) if mode == "shallow_drop" else None
        if ent is not None and ent.missing:
            candidate = placement.shallow_target(ent, xy, cavity)
            anchors = placement_observation.support_anchors(H.model, candidate)
            reference = placement_observation.ReleaseObservation(ent.name, np.empty((0, 3)),
                                                                 np.empty((0, 3)), anchors)
            placement_observation.confirm_support(H, candidate, reference, ())
            selected = candidate
        else:
            selected = placement.target(H.model, geo.side_cavity, support, mode, xy, cavity, spot)
        if mode == "shallow_drop":
            enclosure = enclosure if enclosure is not None else geo.shallow_enclosures.get(support)
            if enclosure is not None:
                cabinet = H.model.get(enclosure, None)
                if cabinet is not None and not cabinet.missing and cabinet.held_by is None:
                    observed = cabinet.pts if cabinet is ent else np.concatenate((cabinet.pts, ent.pts))
                    selected = placement.with_closure_headroom(selected, observed)
    except (KeyError, placement.PlacementError) as exc:
        raise Stop(str(exc)) from exc
    if mode in ("side", "contained", "drop", "shallow_drop"):
        geo.ctx.protected_surfaces.add(selected.support)
    return _spec.issue_target(geo.ctx, selected)


def solve_side_place(geo, entity, appliance, *, back=0.18, n=5, budget_s=20,
                     grasp_kinds=("side", "tilt", "top")):
    """Find pre-entry and insertion poses for an upright object at an observed appliance mouth."""
    c = geo.ctx
    cavity = geo.side_cavity(appliance)
    if cavity["status"] != "confirmed":
        geo.why = [cavity["status"]]
        return Found([], f"side placement of {entity}", geo.why)
    obj = c.H.model.get(entity)
    bottom = np.asarray(obj.f["obb"]["bottom_center"])
    outward = np.asarray(cavity["outward"])
    dst = np.asarray(cavity["floor_target"]) + [0, 0, .020]
    actual_back = max(back, float((np.asarray(cavity["mouth_bottom"]) - dst) @ outward) + .10)
    placements = geo.solve_place(obj, bottom, [0, 0, 1], dst, [0, 0, 1],
                                  back=actual_back, approach_axis=-outward, both_directions=False,
                                  max_grasps=16, n_spin=16, n=n, grasp_kinds=grasp_kinds,
                                  budget_s=budget_s, side_cavity=cavity)
    for s in placements:
        s.lower = G.shift(s.final, 0, 0, -.009)
    if not placements and obj.held_by is not None:
        geo.why=list(geo.why)+["The complete side-placement search found no route. Fit staged "
                                "entry and seated poses from the actual grasp with skills.insert(entity,target)."]
    return placements
