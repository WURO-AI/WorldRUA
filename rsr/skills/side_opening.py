"""Routes of a carried object into a side opening, fitted to the measured grasp and the observed passage; insertion
through it and a supported push of a load left at its mouth."""
from dataclasses import dataclass
from itertools import product

import numpy as np

from ..base import geom as G
from .placement import gate, geometry as placement
from ..base.errors import Stop
from ..motion.judge import plan_route
from rsr.state import memory as _memory
from rsr.skills.placement import spec as _spec


@dataclass
class EntryRoute:
    pre: np.ndarray
    inner: np.ndarray
    seat: np.ndarray
    clearance: float
    rank: float
    staged: bool = False


def entry_routes(ctx,hand,entity,target,entry=None):
    """Rank approach, insertion and release as a connected set for the current grasp."""
    spec=_spec.spec_of(ctx, target)
    if hand.holding()!=entity:
        raise Stop("pick and observe the actual grasp before fitting the insertion")
    pose=hand.pose()
    pts=ctx.H.twin.held_points(hand.name,ctx.q)
    local=G.transform(G.inv(pose),pts[::max(1,len(pts)//600)])
    if len(local)<18:raise Stop("the held geometry needs another view")
    ent=ctx.H.model.get(entity)
    candidates = fitted_routes(spec, entry, ent, pose, local)
    if not candidates:raise Stop("no measured orientation of this grasp fits the accessible section; regrasp")
    poses=[T for c in candidates for T in (c.pre,c.inner,c.seat)]
    qs=ctx.H.twin.ik_batch(hand.name,poses,ctx.q)
    valid=[]
    for i,route in enumerate(candidates):
        joint=qs[i*3:i*3+3]
        if all(q is not None for q in joint):
            route.rank-=.01*np.linalg.norm(joint[0]-ctx.q)
            valid.append(route)
    if not valid:raise Stop("entry and seated poses have no common reachable hand orientation for this grasp")
    return sorted(valid,key=lambda c:c.rank,reverse=True)


def _approach(ctx, option, deadline, arm, entity):
    route, path = option
    motions, reason = plan_route(ctx, path, deadline, arm, [entity], .65, 2.5)
    if not motions:
        return None, reason
    # Screen continuity from this exact arrival configuration. These two
    # predictions never authorize contact. Observe again before guided motion.
    q = motions[-1][-1]["qpos_end"]
    for goal in (route.inner, route.seat):
        line = ctx.H.twin.plan(arm, goal, q, linear=True, check_env=False, deadline=deadline)
        if not line["ok"]:
            return None, "budget" if line.get("timed_out") else "entry"
        q = line["qpos_end"]
    return motions, None


def insert(ctx, hand, entity, target, entry=None):
    from dataclasses import replace
    from ..base.clock import PlanningClock
    clock=PlanningClock()
    spec=_spec.spec_of(ctx, target)
    if not spec.guided:
        spec=replace(spec,guided=True)
        target=_spec.issue_target(ctx, spec)
    ctx.ensure_planning_look()
    routes=entry_routes(ctx,hand,entity,target,entry)
    deadline=clock.monotonic()+24.
    ctx.set_scene([entity])
    # Keep both placement styles represented in the first wave of routes.
    full = [r for r in routes if not r.staged]
    staged = [r for r in routes if r.staged]
    choices = sorted(full[:6] + staged[:6], key=lambda r: r.rank, reverse=True)
    remaining = sorted(full[6:] + staged[6:], key=lambda r: r.rank, reverse=True)
    choices.extend(remaining[:16 - len(choices)])
    raised = G.shift(hand.pose(), dz=.14)

    def approaches(variant):
        for route in choices:
            outward = G.unit(route.pre[:3, 3] - route.inner[:3, 3])
            above = G.shift(route.pre, *(outward * .045 + [0., 0., .095]))
            outside = G.shift(route.pre, *(outward * .13))
            via = ((), (above,), (outside,), (raised, above))[variant]
            yield route, [(pose, False) for pose in via] + [(route.pre, bool(via))]

    blocked = tried = 0
    certified = None
    for variant in range(4):
        checks = ctx.search(approaches(variant), _approach, hand.name, entity, deadline=deadline)
        for (route, _), (certified, reason) in checks:
            if certified:
                break
            if reason not in ("path search budget reached", "budget"):
                tried += 1
                blocked += reason == "entry"
        if certified or clock.monotonic() >= deadline:
            break
    if not certified:
        detail = f"{tried} rejected approaches, {blocked} at the straight entry or lowering stage. "
        if clock.monotonic() >= deadline:
            detail += "Search budget reached. Some approaches may be untested. "
        action = ("Change the grasp or arrival posture." if blocked else
                  "Inspect the obstruction or change the outside staging pose.")
        raise Stop(detail + action + " Then retry skills.insert with fresh geometry.")
    ctx.save_certificates(certified)
    for _,pose,_,linear,_,_ in certified:
        m=hand.move(pose,linear=linear,guard=True,speed=.65,label="transport to observed passage")
        if m.get("stopped_on_contact") or m.get("partial"):
            raise Stop("pre-entry transport stopped; reobserve the payload before entering")
    held_before=ctx.H.twin.held_points(hand.name,ctx.q)
    ctx.do_look(list(ctx.H.fixed_cams))
    measured=ctx.H.twin.held_points(hand.name,ctx.q)
    if measured is None:raise Stop("load is no longer held at entry")
    correction=np.median(held_before,axis=0)-np.median(measured,axis=0)
    if np.linalg.norm(correction)>.035:
        raise Stop("held offset changed before insertion; refit from this measured grasp")
    r=hand.guide(G.shift(route.inner,*correction),spec.support,label="insert load through measured passage")
    if r.get("contact_frontier"):
        raise Stop("insertion met an early contact; use the measured frontier for a new approach")
    hand.guide(G.shift(route.seat,*correction),spec.support,label="lower inside measured passage")
    if route.staged:
        temporary=_spec.issue_target(ctx, replace(spec,mouth_staging=True))
        hand.release_at(entity,temporary)
        return advance_on_support(ctx,hand,entity,target)
    return hand.release_at(entity,target)


def advance_on_support(ctx, hand, entity, target):
    """Move a supported load clear of a side entrance using the measured exterior face."""
    from dataclasses import replace
    from .placement import observation as placement_observation
    spec=_spec.spec_of(ctx, target)
    if not spec.mouth or hand.holding() is not None:
        raise Stop("an observed side mouth and empty hand are needed for a supported push")
    origin,outward,across,width,height,depth=spec.mouth
    outward,across,origin=map(np.asarray,(outward,across,origin))
    staging=replace(spec,mouth_staging=True)
    cams=list(ctx.H.fixed_cams)
    if hand.name in ctx.H.wrist_cam:cams.append(ctx.H.wrist_cam[hand.name])
    previous=None
    for _ in range(3):
        ctx.do_look(cams)
        ctx.defer_motion_forecast()
        if ctx.mode!="real":
            return ctx.record_step(dict(op="supported_push",verdict="FEASIBLE",label=spec.support,
                                    note="forecast; select contact from fresh depth after settling"))
        witness=_memory.of(ctx.H).get("_release_observations",{}).get(entity)
        try:
            placement_observation.confirm_support(ctx.H,spec,witness,cams)
            points,_=gate.placement_points(ctx,entity,staging,cams)
        except (KeyError,placement.PlacementError) as err:
            raise Stop("observe the supported load at the entrance before pushing: "+str(err)) from err
        projection=(points-origin)@outward
        far=np.quantile(projection,.98)
        if far<-.003:
            return gate.verify_place(ctx,entity,target,cams)
        if previous is not None and previous-far<.004:
            raise Stop("no observed inward progress; change contact or regrasp")
        previous=far
        bottom,top=np.quantile(points[:,2],[.02,.98])
        low=points[(points[:,2]>=bottom+.15*(top-bottom))&(points[:,2]<=bottom+.52*(top-bottom))]
        if len(low)<12:raise Stop("too little depth on the lower exposed face for a push")
        axial=(low-origin)@outward
        face=low[axial>=np.quantile(axial,.80)]
        contact=np.median(face,axis=0)
        cross=np.median((points-origin)@across)
        contact+=across*(cross-(contact-origin)@across)
        axis=G.unit(-outward+[0.,0.,-.24])
        tcp=contact-ctx.H.gripper["tip_x"]*axis
        at=G.frame(tcp,axis,y_hint=across)
        pre=G.shift(at,*(.055*outward+[0.,0.,.006]))
        hand.move(pre,guard=True,label="approach exposed face after seating")
        hand.close(attach=False,label="prepare empty fingers for supported push")
        if hand.holding() or hand.name in ctx.H.gripping:
            raise Stop("move clear before closing fingers for a supported push")
        obj=ctx.H.model.get(entity,None)
        parts=[spec.support]+([obj.name] if obj is not None and not obj.missing else [])
        distance=float(np.clip(far+.018,.015,.065))
        hand.guide(G.shift(at,*(-outward*distance)),parts,label="advance supported load inward")
        hand.guide(pre,parts,label="clear supported load")
    return gate.verify_place(ctx,entity,target,cams)


def fitted_routes(spec, entry, ent, pose, local):
    """Use identical opening and seating geometry before pickup and after observing the hold."""
    if spec.mouth:
        origin,outward,across,width,height,depth=spec.mouth
        origin,outward,across=map(np.asarray,(origin,outward,across))
        span=width/2
    else:
        if entry is None and spec.withdraw_axis is None:
            raise Stop("provide a measured outside entry waypoint")
        floor=np.asarray(spec.floor)
        ray=np.asarray(entry)-floor if entry is not None else np.asarray(spec.withdraw_axis)
        # The lateral direction is read from the horizontal part of the ray from the floor to the waypoint, so that
        # part must be there: a ray within about 12 degrees of vertical (horizontal part under 0.2 of its length)
        # gives a direction decided by noise. Only the direction is used below, so a waypoint held well above the
        # floor is fine as long as it is also beside it.
        if np.linalg.norm(G.unit(ray)[:2])<.2:
            raise Stop("a lateral opening requires an outside waypoint horizontally separated from its floor")
        outward=G.unit(np.r_[ray[:2],0.])
        across=np.array([-outward[1],outward[0],0.])
        _,u,v,hu,hv=spec.bounds
        depth=2*(hu*abs(np.dot(u,outward))+hv*abs(np.dot(v,outward)))
        span=hu*abs(np.dot(u,across))+hv*abs(np.dot(v,across))
        origin=floor+outward*.5*depth
        height=(spec.closing_ceiling_z-floor[2]) if spec.closing_ceiling_z is not None else np.inf
    base=ent.f.get("base")
    up=G.unit(np.asarray(base["normal"])) if base else np.array([0.,0.,1.])
    if up[2]<0:up=-up
    align=np.cross(up,[0.,0.,1.])
    level=G.rot(G.unit(align),np.arccos(np.clip(up[2],-1.,1.))) if np.linalg.norm(align)>.001 else np.eye(3)
    frame=level@pose[:3,:3]
    candidates=[]
    for yaw,tilt in product((0.,.55,-.55,1.1,-1.1,1.65,-1.65,2.25,-2.25,np.pi),(0.,.28,-.28)):
        rotation=G.rot(across,tilt)@G.rot([0.,0.,1.],yaw)@frame
        shape=local@rotation.T
        along,lat,z=np.quantile(shape@outward,[.02,.98]),np.quantile(shape@across,[.02,.98]),np.quantile(shape[:,2],[.02,.98])
        if np.ptp(lat)>2*span-.002 or np.ptp(along)>depth-.001 or np.ptp(z)>height-.010:
            continue
        clearance=min(.028,max(.006,.4*(height-np.ptp(z)-.006)))
        insertion=max(.006,min(depth-np.ptp(along)-.002,.022))
        center=origin-outward*(along[1]+insertion)-across*np.mean(lat)
        center[2]=spec.floor[2]+.009-z[0]
        seat=G.make_T(center,rotation)
        inside=G.shift(seat,dz=clearance)
        # The complete footprint, not just the TCP, starts outside the mouth.
        pre=G.shift(inside,*(outward*(np.ptp(along)+insertion+.042)))
        hand_out=float((center-origin)@outward)
        rank=.8*hand_out-.025*abs(tilt)-.008*G.rot_angle(pose[:3,:3],rotation)
        candidates.append(EntryRoute(pre,inside,seat,clearance,rank))
        # A shallow supported deposit at a mouth can leave the hand outside a low ceiling.
        # The remaining inward translation will be done with an empty gripper after release.
        if spec.mouth:
            base_points=shape[shape[:,2]<=z[0]+max(.014,.22*np.ptp(z))]
            if len(base_points)>=8:
                outer_shift=min(.065, along[1]+insertion-max(np.quantile(base_points@outward,.69)+.005,
                                                               np.median(shape@outward)+.014))
                if outer_shift>.012:
                    delta=outward*outer_shift
                    candidates.append(EntryRoute(pre,G.shift(inside,*delta),G.shift(seat,*delta),
                                                 clearance,rank+.8*outer_shift-.042,True))
    return candidates
