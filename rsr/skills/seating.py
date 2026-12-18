"""Guarded seating of a held payload at an observed opening."""
from dataclasses import replace

import numpy as np

from ..base import geom as G
from ..execution.contact import guide
from ..base.errors import Stop
from rsr.skills.placement import spec as _spec


def seat(ctx, hand, entity, token):
    spec=_spec.spec_of(ctx, token)
    if spec.mode not in ("contained","shallow_drop","side"):
        raise Stop("choose an observed opening for seating")
    if hand.holding()!=entity:
        raise Stop("grasp the payload before seating it")
    spec=replace(spec,guided=True)
    token=_spec.issue_target(ctx, spec)
    ctx.do_look(list(ctx.H.fixed_cams))
    points=ctx.H.twin.held_points(hand.name,ctx.q)
    lo,hi=np.quantile(points,[.02,.98],axis=0)
    shift=np.r_[np.asarray(spec.floor)[:2]-(lo[:2]+hi[:2])/2.,0.]
    outward=np.asarray(spec.mouth[1]) if spec.mouth else (
        np.asarray(spec.withdraw_axis) if spec.withdraw_axis is not None else None)
    if outward is not None and np.linalg.norm(outward[:2])>.75:
        outside=np.linalg.norm(shift)>.11
        if spec.mouth:
            mouth=np.asarray(spec.mouth[0])
            outside = outside or np.quantile((points-mouth)@outward,.98)>.008
        elif -shift @ outward > .055:
            outside=True
        if outside:
            from .side_opening import insert
            return insert(ctx,hand,entity,token)
    if np.linalg.norm(shift)>.11:
        raise Stop("transport or insert the held payload closer to the observed floor first")
    if np.linalg.norm(shift)>.004:
        rec=guide(ctx,hand,G.shift(hand.pose(),*shift),spec.support,label="centre payload over observed floor")
        if rec.get("contact_frontier"):
            raise Stop("alignment stopped on contact; change orientation or centre from a fresh observation")
    points=ctx.H.twin.held_points(hand.name,ctx.q)
    down=np.quantile(points[:,2],.02)-spec.floor[2]-.009
    if down>.18:
        raise Stop("bring the payload closer before the final descent")
    if down>.002:
        guide(ctx,hand,G.shift(hand.pose(),dz=-down),spec.support,label="guarded seating descent")
    return hand.release_at(entity,token)
