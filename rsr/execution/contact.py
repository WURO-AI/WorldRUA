"""Contact primitives: guarded, depth-guided hand motion against an observed fixture."""
from contextlib import contextmanager
import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..base import geom as G
from ..base.errors import Stop


def hand_cloud(ctx, arm):
    h=ctx.H
    frames=h.twin.fk_all(ctx.q)
    names=h.spec["arms"][arm]["finger_links"]
    parts=[G.transform(frames[n],h.twin.link_pts[n]) for n in names if n in h.twin.link_pts]
    palm=h.twin.arm_links[arm]
    if palm in h.twin.link_pts:
        mesh=G.transform(frames[palm],h.twin.link_pts[palm])
        parts.append(mesh[np.linalg.norm(mesh-h.twin.tcp(arm,ctx.q)[:3,3],axis=1)<.075])
    payload=h.twin.held_points(arm,ctx.q)
    if payload is not None:
        parts.append(payload)
    if not parts:
        raise Stop("no measured finger or payload geometry")
    return np.concatenate(parts)


@contextmanager
def local_contact(ctx, hand, support, goal):
    """Permit wall contact in the short swept finger/load band, retaining the rest of the fixture."""
    names=ctx.entity_names(support)
    if not 1<=len(names)<=4:
        raise Stop("name the local parts of the receiving fixture")
    start=hand.pose()
    cloud=hand_cloud(ctx,hand.name)
    end=G.transform(goal @ G.inv(start),cloud)
    sweep=cKDTree(np.concatenate([cloud,(cloud+end)/2.,end]))
    originals={}
    remainders={}
    clouds=[]
    for name in names:
        if name=="table":
            pts=ctx.H.model.table_points(.012)
        else:
            ent=ctx.H.model.get(name)
            if ent.held_by or ent.missing or len(ent.pts)<15:
                raise Stop("contact requires visible fixture geometry")
            pts=ent.pts
        old=ctx.contact_remainders.get(name)
        originals[name]=old
        near=sweep.query(pts,distance_upper_bound=.027)[0]<.027
        remainders[name]=pts[~near] if old is None else np.concatenate((old,pts[~near]))
        clouds.append(pts)
    previous=ctx.guided_contact
    saved_region=(ctx.fine_model_version,ctx.fine_region,ctx.observed_sigmas)
    centre=np.median(sweep.data,axis=0)
    region=tuple(np.r_[centre[:2],np.quantile(sweep.data[:,2],.03)])
    ctx.fine_model_version=ctx.H.model.version
    ctx.fine_region=region
    ctx.observed_sigmas={}
    ctx.guided_contact=(frozenset(names),cKDTree(np.concatenate(clouds)))
    ctx.contact_remainders.update(remainders)
    ctx.env_key=None
    try:
        yield names
    finally:
        ctx.guided_contact=previous
        ctx.fine_model_version,ctx.fine_region,ctx.observed_sigmas=saved_region
        for name,old in originals.items():
            if old is None:
                ctx.contact_remainders.pop(name,None)
            else:
                ctx.contact_remainders[name]=old
        ctx.env_key=None


def clear_proximal(ctx, arm, q, path, tree):
    tw=ctx.H.twin
    fingertips=set(ctx.H.spec["arms"][arm]["finger_links"])
    links=[n for n in tw.arm_link_names[arm] if n in tw.link_pts and n not in fingertips]
    for k in np.unique(np.linspace(0,len(path)-1,min(len(path),5)).astype(int)):
        sample=q.copy()
        sample[tw.arm_idx[arm]]=path[k]
        frames=tw.fk_all(sample)
        for n in links:
            pts=G.transform(frames[n],tw.link_pts[n])
            if n==tw.arm_links[arm]:
                pts=pts[np.linalg.norm(pts-tw.tcp(arm,sample)[:3,3],axis=1)>=.075]
            if len(pts) and np.isfinite(tree.query(pts,distance_upper_bound=.002)[0]).any():
                return False
    return True


def guide(ctx, hand, target, support, label="guarded fixture contact"):
    """Follow measured poses in short increments, refreshing FK after each executed segment."""
    start=hand.pose()
    goal=np.asarray(target,dtype=float)
    if goal.shape==(3,):
        goal=G.make_T(goal,start[:3,:3])
    if goal.shape!=(4,4) or not np.isfinite(goal).all():
        raise ValueError("target must be xyz or a 4x4 TCP pose")
    delta=goal[:3,3]-start[:3,3]
    rv=Rotation.from_matrix(goal[:3,:3] @ start[:3,:3].T).as_rotvec()
    dist=np.linalg.norm(delta)
    angle=np.linalg.norm(rv)
    if dist>.23 or angle>1.05:
        raise Stop("use a transport waypoint before the local contact motion")
    count=max(1,math.ceil(dist/.025),math.ceil(angle/.14))
    last={}
    for i in range(1,count+1):
        f=i/count
        pose=G.make_T(start[:3,3]+f*delta,Rotation.from_rotvec(f*rv).as_matrix() @ start[:3,:3])
        with local_contact(ctx,hand,support,pose) as name:
            last=hand.move(pose,linear=True,guard=True,speed=.32,touch=name,label=label)
        if last.get("stopped_on_contact") or last.get("reached_err_mm",0)>8.:
            return dict(last,contact_frontier=True)
    return last


def compliant_path(twin,arm,start,target,speed):
    """Robot-only differential IK for a short segment, with a self-collision check on its trajectory."""
    idx=twin.arm_idx[arm]
    q=start.copy()
    path=[q[idx].copy()]
    for _ in range(35):
        pose=twin.tcp(arm,q)
        translation=target[:3,3]-pose[:3,3]
        angle=Rotation.from_matrix(target[:3,:3]@pose[:3,:3].T).as_rotvec()
        if np.linalg.norm(translation)<.0035 and np.linalg.norm(angle)<.04:
            break
        J=np.empty((6,len(idx)))
        for i,j in enumerate(idx):
            at=q.copy();at[j]+=.0001
            t=twin.tcp(arm,at)
            J[:3,i]=(t[:3,3]-pose[:3,3])/.0001
            J[3:,i]=Rotation.from_matrix(t[:3,:3]@pose[:3,:3].T).as_rotvec()/.0001
        dq=J.T @ np.linalg.solve(J@J.T+.00035*np.eye(6),np.r_[translation,angle])
        q[idx]=np.clip(q[idx]+np.clip(dq,-.05,.05),twin.qmin[idx]+.003,twin.qmax[idx]-.003)
        path.append(q[idx].copy())
    else:
        return None
    if len(path)==1:
        path.append(path[0].copy())
    joint_path=np.asarray(path)
    hit,_=twin.check_path(arm,start,joint_path,env=False)
    if hit:
        return None
    result=twin.toppra(arm,joint_path,speed)
    result.update(ok=True,kind="guarded local IK",qpos_end=q,duration=len(result["position"])*.004)
    return result
