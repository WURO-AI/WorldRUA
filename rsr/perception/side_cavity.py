"""RGB-D fitting for a rigid, upright appliance with a rectangular side opening: the fitted aperture, a
ray-observed passage when the frame is only partly seen, and re-confirmation of a remembered opening."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .features import obb


CELL = 0.01


def _surface_patch(xy, lower, upper):
    """Find a dense two-dimensional patch; single strips on the shell are not floors."""
    shape = np.maximum(1, np.ceil((upper - lower) / CELL).astype(int))
    if len(xy) < 80 or np.any(shape > 150):
        return None
    cells = np.floor((xy - lower) / CELL).astype(int).clip(0, shape - 1)
    count = np.zeros(tuple(shape), dtype=int)
    np.add.at(count, tuple(cells.T), 1)
    mask = ndimage.binary_opening(count >= 2, np.ones((3, 3), dtype=bool))
    labels, n = ndimage.label(mask)
    if not n:
        return None
    counts = np.bincount(labels.ravel())
    counts[0] = 0
    label = counts.argmax()
    ij = np.argwhere(labels == label)
    if len(ij) < 35 or np.min(np.ptp(ij, axis=0)) < 5:
        return None
    return lower + CELL * (ij.min(0) + 0.5), lower + CELL * (ij.max(0) + 0.5), len(ij)


def ray_passage(lo, hi, basis, floor_z, roof, directions, observe):
    """A partially seen frame can still enclose an independently ray-observed free corridor."""
    if observe is None:
        return None
    height = min(.22, roof-floor_z-.015)
    if height < .065:
        return None
    candidates=[]
    for outward in directions:
        axis=outward@basis
        side=np.array([-axis[1],axis[0]])
        corner=np.asarray([[x,y] for x in (lo[0],hi[0]) for y in (lo[1],hi[1])])@basis
        extent=corner@axis
        width_extent=corner@side
        plane=float(max(extent))
        depth=float(np.ptp(extent))
        if depth<.065 or np.ptp(width_extent)<.07:
            continue
        u=np.arange(min(width_extent)+.004,max(width_extent)-.003,.011)
        z=np.arange(.012,height+.001,.011)
        if len(u)<6 or len(z)<6:
            continue
        depth_slices=np.array([-.012,.010,.035,min(.065,.65*depth)])
        along,across,above=np.meshgrid(depth_slices,u,z,indexing="ij")
        xy=(plane-along.ravel())[:,None]*axis+across.ravel()[:,None]*side
        points=np.column_stack((xy,floor_z+above.ravel()))
        ref=np.r_[plane*axis+np.median(u)*side,floor_z]
        clear,_=observe(points,outward=np.r_[axis,0.],plane_point=ref)
        clear=clear.reshape(along.shape)
        # Use complete horizontal spans over several depth planes. Missing rays shrink the usable span.
        reliable=(clear.mean(axis=0)>=.75)&clear[1]
        for top in range(5,len(z)):
            usable=((reliable[:,:top+1].mean(axis=1)>=.86) & reliable[:,top] & reliable[:,top-1]
                    & (reliable[:,1:4].sum(axis=1)>=2))
            edges=np.flatnonzero(np.diff(np.r_[False,usable,False].astype(int)))
            for a,b in edges.reshape(-1,2):
                if b-a<6:continue
                width=float(u[b-1]-u[a]+.006)
                h=float(z[top])
                cross=.5*(u[a]+u[b-1])
                bottom=np.r_[plane*axis+cross*side,floor_z]
                aim=bottom-np.r_[axis,0.]*min(.10,.55*depth)
                support_samples=aim+np.array([[x,y,0.] for x in (-.01,0.,.01) for y in (-.01,0.,.01)])
                if np.mean(observe(support_samples)[1])<.33:
                    continue
                score=width*h
                candidates.append((score,dict(status="confirmed",evidence="depth-bounded free passage",
                    mouth_bottom=bottom.round(4).tolist(),outward=np.r_[axis,0.].round(4).tolist(),
                    width_axis=np.r_[side,0.].round(4).tolist(),width=round(width,4),height=round(h,4),
                    observed_floor_depth=round(depth,4),floor_target=aim.round(4).tolist(),
                    opening_depth_fraction=round(float(clear[:,a:b,:top+1].mean()),2))))
    return max(candidates,key=lambda c:c[0])[1] if candidates else None


def fit_side_cavity(points, observe=None, *, observe_access=None):
    """Return viewing suggestions and, when measured, an aperture and its interior floor.

    observe(world_points, outward=None, plane_point=None) -> (wrist ray sees free space, wrist depth hits the surface).
    Fused geometry proposes features. Raw wrist depth verifies them independently.
    """
    pts = np.asarray(points, dtype=float)
    if len(pts) < 200:
        return {"status": "need appliance point cloud", "views": []}
    box = obb(pts)
    u = np.array(box["long_axis"][:2])
    xy_basis = np.array([u, [-u[1], u[0]]])
    local = pts[:, :2] @ xy_basis.T
    low, high = np.percentile(local, [0.3, 99.7], axis=0)
    z = pts[:, 2]
    base, roof = np.percentile(z, [1, 99])
    if not 0.08 < roof - base < 0.8:
        return {"status": "need an upright appliance proxy", "views": []}
    top = _surface_patch(local[z > roof - 0.012], low, high)
    center = (top[0] + top[1]) / 2 if top else (low + high) / 2
    directions = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    directions = sorted(directions, key=lambda v: tuple(v @ xy_basis), reverse=True)

    def world(xy, height):
        xy = np.atleast_2d(xy) @ xy_basis
        return np.column_stack([xy, np.broadcast_to(height, len(xy))])

    def values(a):
        return np.round(a, 4).tolist()

    views = []
    for d in directions:
        inset = np.clip(.28 * ((high - low) @ abs(d)), .075, .12)
        target = world(center - inset * d, base + .24 * (roof - base))[0]
        views.append({"point": values(target), "direction": values(np.r_[-d @ xy_basis, -.8]), "distance": .28})
    result = {"status": "need wrist evidence of a floor inside the shell", "views": views}
    floors = []
    for height in np.arange(base + .012, base + .43 * (roof - base), .003):
        sel = np.abs(z - height) < .0035
        patch = _surface_patch(local[sel], low, high)
        if patch is not None:
            lo, hi, area = patch
            if (hi - lo).min() >= .075 and np.prod(hi - lo) < .78 * np.prod(high - low):
                floors.append((area, lo, hi, float(np.median(z[sel & (local >= lo).all(1) & (local <= hi).all(1)]))))
    if not floors:
        return result
    _, lo, hi, floor_z = max(floors, key=lambda p: p[0])
    grid = np.stack(np.meshgrid(*[np.linspace(a + .008, b - .008, 5) for a, b in zip(lo, hi)]), axis=-1).reshape(-1, 2)
    floor_grid = world(grid, floor_z)
    floor_fraction = float(observe(floor_grid)[1].mean()) if observe else 0.0
    result.update(status="need wrist depth hits on the candidate floor", floor_z=round(floor_z, 4),
                  floor_wrist_fraction=round(floor_fraction, 2))
    alternative = None
    if observe_access is not None:
        access_fraction = float(observe_access(floor_grid)[1].mean())
        result["floor_depth_fraction"] = round(access_fraction,2)
        if access_fraction >= .24:
            result["observed_floor_center"] = values(world((lo+hi)/2,floor_z)[0])
            alternative=ray_passage(lo,hi,xy_basis,floor_z,roof,directions,observe_access)
    if floor_fraction < .24:
        if alternative is not None:
            result.update(alternative)
        return result

    result["status"] = "floor confirmed; need both jambs, lintel and wrist free-space rays at the opening"
    apertures = []
    for outward in directions:
        side = np.roll(abs(outward), 1)
        across = local @ side
        a, b = lo @ side, hi @ side
        along = local @ outward
        edge = max(lo @ outward, hi @ outward)
        z_band = np.linspace(floor_z + .025, roof - .033, 9)
        for plane in np.arange(edge - .014, edge + .036, .006):
            slab = np.abs(along - plane) < .008
            jamb_bounds = ((across > a - .027) & (across < a + .014),
                           (across > b - .014) & (across < b + .028))
            jambs = [float(np.mean([np.count_nonzero(slab & bound & (np.abs(z - h) < .007)) >= 3
                                   for h in z_band])) for bound in jamb_bounds]
            if min(jambs) < .55:
                continue
            widths = np.linspace(a + .012, b - .012, 9)
            top_z = next((t for t in np.arange(floor_z + .075, roof - .008, .004)
                          if np.mean([np.count_nonzero(slab & (abs(across - w) < .008) &
                                                       (abs(z - t) < .005)) >= 4 for w in widths]) >= .66), None)
            if top_z is None:
                continue
            mid_heights = np.linspace(floor_z + .022, top_z - .018, 5)
            samples = world(np.repeat((plane - .012) * outward + widths[:, None] * side, 5, axis=0),
                            np.tile(mid_heights, len(widths)))
            free, _ = observe(samples, outward=np.r_[outward @ xy_basis, 0.], plane_point=world(plane * outward, floor_z)[0])
            free = free.reshape(len(widths), -1)
            if free.mean() < .73 or free[len(widths) // 2].mean() < .8:
                continue
            # Restrict the usable width to the central run of columns seen through the face.
            ok = free.mean(axis=1) >= .8
            mid = len(widths) // 2
            left = next((j + 1 for j in range(mid - 1, -1, -1) if not ok[j]), 0)
            right = next((j - 1 for j in range(mid + 1, len(widths)) if not ok[j]), len(widths) - 1)
            left_edge = a + .004 if left == 0 else widths[left]
            right_edge = b - .004 if right == len(widths) - 1 else widths[right]
            width = right_edge - left_edge
            if width < .065:
                continue
            cross = (left_edge + right_edge) / 2
            bottom = world(plane * outward + cross * side, floor_z)[0]
            back = min(lo @ outward, hi @ outward)
            depth = plane - back
            if depth < .06:
                continue
            aim = world((plane - min(.09, depth * .53)) * outward + cross * side, floor_z)[0]
            score = (float(free.mean()) + .15 * sum(jambs) - 2. * abs(plane - edge))
            apertures.append((score, {"status": "confirmed", "mouth_bottom": values(bottom),
                             "outward": values(np.r_[outward @ xy_basis, 0.]),
                             "width_axis": values(np.r_[side @ xy_basis, 0.]),
                             "width": round(width, 4), "height": round(float(top_z - floor_z), 4),
                             "observed_floor_depth": round(depth, 4), "floor_target": values(aim),
                             "opening_wrist_fraction": round(float(free.mean()), 2)}))
    if apertures:
        result.update(max(apertures, key=lambda item: item[0])[1])
    elif alternative is not None:
        result.update(alternative)
    return result


def shell_witness(points, passage):
    origin=np.asarray(passage["mouth_bottom"])
    outward,across=np.asarray(passage["outward"]),np.asarray(passage["width_axis"])
    delta=points-origin
    u=delta@outward;v=np.abs(delta@across);z=delta[:,2]
    half=passage["width"]/2;top=passage["height"]
    border=((np.abs(v-half)<.035)&(z>-.012)&(z<top+.025))|((np.abs(z)<.015)&(v<half))
    patch=points[(np.abs(u)<.055)&border]
    return patch[::max(1,len(patch)//400)].copy()


def still_open(h, passage, anchors):
    """Register the previously observed edges and recheck part of the mouth from current depth."""
    if len(anchors)<35:return False
    fresh=[cap['xyz'][cap['valid']] for cap in h.last_caps.values()
           if 'xyz' in cap and cap.get('observed_tick')==h.tick]
    if not fresh:return False
    origin=np.asarray(passage["mouth_bottom"])
    out=np.asarray(passage["outward"]);side=np.asarray(passage["width_axis"])
    hgt,wid=passage["height"],passage["width"]
    measured=np.concatenate(fresh)
    delta=measured-origin
    measured=measured[(np.abs(delta@out)<.07)&(np.abs(delta@side)<wid*.5+.045)
                      &(delta[:,2]>-.018)&(delta[:,2]<hgt+.04)]
    if len(measured)<35:return False
    from scipy.spatial import cKDTree
    matched=cKDTree(measured).query(anchors,distance_upper_bound=.008)[0]<.008
    if matched.mean()<.34 or matched.sum()<24:return False
    if np.ptp((anchors[matched]-origin)@side)<min(.045,.45*wid):return False
    x,z=np.meshgrid(np.linspace(-.42*wid,.42*wid,9),np.linspace(.14*hgt,.84*hgt,6))
    samples=origin + x.ravel()[:,None]*side + z.ravel()[:,None]*np.array([0.,0.,1.])-.012*out
    vote=np.zeros(len(samples),bool)
    for cap in h.last_caps.values():
        if cap.get('observed_tick')!=h.tick or (cap["cam2world"][:3,3]-origin)@out<.035:continue
        u,v,d=h.project(cap,samples);u,v=np.rint(u).astype(int),np.rint(v).astype(int)
        hh,ww=cap['depth'].shape
        i=np.flatnonzero((d>.03)&(u>=0)&(u<ww)&(v>=0)&(v<hh))
        vote[i]|=cap['valid'][v[i],u[i]]&(cap['depth'][v[i],u[i]]>d[i]+.012)
    return vote.mean()>=.28
