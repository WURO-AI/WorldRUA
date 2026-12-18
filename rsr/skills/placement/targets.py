"""Placement targets selected from measured RGB-D points: an opening's floor and sides, a landing floor."""
import numpy as np
from scipy.spatial import cKDTree

from ...base import geom as G
from ...base.errors import Stop
from . import geometry as placement
from rsr.state import memory as _memory
from rsr.skills.placement import spec as _spec


def opening_target(ctx, support, floor, edge_u, edge_v, enclosure=None):
    """A floor centre and two adjacent side midpoints locate a measured open patch."""
    ent = ctx.H.model.get(support)
    vertices = np.asarray([floor, edge_u, edge_v], float)
    if vertices.shape != (3, 3) or not np.isfinite(vertices).all() or ent.held_by or ent.missing:
        raise Stop("select three visible points on a stationary opening")
    clouds = [ent.pts]
    for cap in ctx.H.last_caps.values():
        if "xyz" in cap:
            clouds.append(cap["xyz"][cap["valid"]])
    for point in vertices:
        if not any(len(c) and np.any(np.sum((c-point)**2, axis=1) < .018**2) for c in clouds):
            raise Stop("opening point has no supporting RGB-D measurement")
    # every one of the three points must lie on the named fixture (one point near it is not enough)
    if not len(ent.pts) or np.max(cKDTree(ent.pts).query(vertices)[0]) > .035:
        raise Stop("the selected points are separate from the named fixture")
    floor, a, b = vertices
    du, dv = a[:2]-floor[:2], b[:2]-floor[:2]
    hu = np.linalg.norm(du)
    if hu < .012:
        raise Stop("use the midpoint of a side, away from the floor centre")
    u = np.r_[du/hu, 0.]
    v = np.array([-u[1],u[0],0.])
    hv = abs(dv @ v[:2])
    if hv < .012 or max(hu,hv) > .30 or abs(dv @ u[:2]) > .65*hv:
        raise Stop("use midpoints of two adjacent, approximately perpendicular sides")
    rim_z = min(a[2], b[2])
    spec = placement.Target(ent.name,"shallow_drop",tuple(floor),
                            (tuple(floor),tuple(u),tuple(v),float(hu),float(hv)),
                            rim=float(rim_z) if rim_z > floor[2]+.012 else None,
                            support_center=tuple(ent.center), guided=True)
    if enclosure is not None:
        cabinet = ctx.H.model.get(enclosure)
        spec = placement.with_closure_headroom(spec,np.concatenate((ent.pts,cabinet.pts)))
    ctx.protected_surfaces.add(ent.name)
    return _spec.issue_target(ctx, spec)


def floor_target(ctx, support, position, enclosure=None, entry=None):
    """Fit a floor at a measured landmark; walls/labels can be fragmented or partly occluded."""
    from scipy.spatial import ConvexHull, QhullError
    point=np.asarray(position,dtype=float)
    if point.shape!=(3,) or not np.isfinite(point).all():
        raise Stop("choose the world xyz of the observed landing floor")
    fixture=ctx.H.model.get(support)
    if fixture.held_by or not len(fixture.pts):
        raise Stop("observe the fixture first")
    cache=_memory.of(ctx.H).setdefault("_observed_landing_patches",{})
    withdraw=None
    if entry is not None:
        direction=np.asarray(entry,float)-point
        if direction.shape!=(3,) or not np.isfinite(direction).all() or np.linalg.norm(direction)<.02:
            raise Stop("choose a visible entry waypoint outside the landing area")
        withdraw=tuple(G.unit(direction))
    prior=cache.get(fixture.name)
    if (prior is not None and np.linalg.norm(np.asarray(prior[0].floor)-point)<.015
            and np.linalg.norm(np.asarray(prior[0].support_center)-fixture.center)<.03
            and prior[1]==enclosure and prior[0].withdraw_axis==withdraw):
        return _spec.issue_target(ctx, prior[0])
    clips=[fixture.pts]
    for cap in ctx.H.last_caps.values():
        if "xyz" in cap:
            clips.append(cap["xyz"][cap["valid"]])
    local=[]
    for cloud in clips:
        mask=(np.abs(cloud[:,2]-point[2])<=.012)&(np.linalg.norm(cloud[:,:2]-point[:2],axis=1)<=.13)
        local.append(cloud[mask])
    points=np.concatenate(local)
    if len(points)<18:
        raise Stop("observe the floor in front of the payload before seating")
    held=[ctx.H.twin.held_points(a,ctx.q) for a in ctx.H.twin.ARMS if ctx.H.twin.held(a)]
    if held and len(points):
        points=points[cKDTree(np.concatenate(held)).query(points)[0]>.009]
    if len(points)<18 or np.min(np.linalg.norm(points-point,axis=1))>.027:
        raise Stop("the specified point needs a visible supporting patch")
    # Keep the connected layer. This avoids a separate shelf or compartment being counted as floor.
    pitch=.007
    cell=np.rint((points[:,:2]-point[:2])/pitch).astype(int)
    unique=np.unique(cell,axis=0)
    start=tuple(unique[np.argmin(np.sum(unique*unique,axis=1))])
    available=set(map(tuple,unique));stack=[start];joined={start}
    while stack:
        x,y=stack.pop()
        for dx,dy in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(1,-1),(-1,1)):
            key=(x+dx,y+dy)
            if key in available and key not in joined:
                joined.add(key);stack.append(key)
    patch=np.asarray(sorted(joined))*pitch
    if len(patch)<8:
        raise Stop("too little contiguous landing surface; use a clearer floor point")
    try:
        hull=ConvexHull(patch)
    except QhullError as exc:
        raise Stop("floor landmarks are collinear") from exc
    # Measure spans along the locally observed axes, preserving the requested landing centre.
    _,axes=np.linalg.eigh(np.cov(patch.T));coords=patch @ axes
    low,high=coords.min(0)-pitch,coords.max(0)+pitch
    floor=point.copy(); floor[2]=np.median(points[:,2])
    mid=floor.copy();mid[:2]+=(.5*(low+high))@axes.T
    half=.5*(high-low)
    if min(half)<.012 or cKDTree(fixture.pts).query(floor)[0]>.14:
        raise Stop("floor must be a measured patch belonging to the selected fixture")
    boundary=patch[hull.vertices]+floor[:2]
    spec=placement.Target(fixture.name,"shallow_drop",tuple(floor),
                          (tuple(mid),tuple(np.r_[axes[:,0],0.]),tuple(np.r_[axes[:,1],0.]),*half),
                          guided=True,support_center=tuple(fixture.center),
                          floor_polygon=tuple(map(tuple,boundary)),withdraw_axis=withdraw)
    if enclosure is not None:
        enc=ctx.H.model.get(enclosure)
        spec=placement.with_closure_headroom(spec,np.concatenate((fixture.pts,enc.pts)))
    if ctx.mode=="real":
        cache[fixture.name]=(spec,enclosure)
    ctx.protected_surfaces.add(fixture.name)
    return _spec.issue_target(ctx, spec)
