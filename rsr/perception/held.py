"""Re-registration of what a hand holds, from the frames of a look."""
from __future__ import annotations

from rsr.base import geom as G
from rsr.base.media import cam_name
import numpy as np
from rsr.state import memory as _memory
from rsr.perception import evidence as _evidence


def _refresh_held(harness, cap, seen, cams=()):
    """A look at a held object: compare where the model says it is with what the cameras see,
    and correct its pose in the hand. This is how a look removes what the grasp added."""
    import open3d as o3d
    reg_mod = o3d.pipelines.registration
    notes = []
    views = "+".join(cams) if cams else cam_name(cap)
    for a in harness.twin.ARMS:
        att = harness.twin.held(a)
        if att is None:
            continue
        ent = harness.model.get(att["name"])
        pred = harness.twin.held_points(a, cap["qpos"])
        obs = seen[0] if seen is not None else np.zeros((0, 3))
        distinct=False
        isolate=_memory.of(harness).get("held_fit_isolate")     # set with the observer by whoever wants the fits
        if (_memory.of(harness).get("held_fit_observer")==a and seen is not None and len(seen)>1
                and isolate is not None):
            obs,distinct=isolate(harness.model,ent,pred,obs,seen[1])
        if len(obs) < 40:
            notes.append(f"held {ent.name}: not seen near the {a} gripper in the {views} view "
                         f"(occluded, out of view, or no longer in the hand)")
            continue
        src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pred[:: max(1, len(pred) // 2500)].astype(np.float64)))
        dst = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(obs[:: max(1, len(obs) // 2500)].astype(np.float64)))
        # A pinched object pivots about the closing axis of the fingers (and can slide along them):
        # search that one degree of freedom widely before refining, so a large swing is still found.
        T_tcp = harness.twin.tcp(a, cap["qpos"])
        piv_p, piv_ax = T_tcp[:3, 3], T_tcp[:3, 1]
        src_c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pred[:: max(1, len(pred) // 700)].astype(np.float64)))
        dst_c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(obs[:: max(1, len(obs) // 700)].astype(np.float64)))
        best = None
        for deg in (0, -20, 20, -40, 40, -60, 60, -80, 80, -100, 100, -125, 125, -150, 150, 180):
            Rc = np.eye(4)
            Rc[:3, :3] = G.rot(piv_ax, np.radians(deg))
            Rc[:3, 3] = piv_p - Rc[:3, :3] @ piv_p          # model -> observation guess
            r = reg_mod.registration_icp(dst_c, src_c, 0.02, np.linalg.inv(Rc),
                                         reg_mod.TransformationEstimationPointToPoint(),
                                         reg_mod.ICPConvergenceCriteria(max_iteration=40))
            sc = r.fitness - r.inlier_rmse / 0.01
            if best is None or sc > best[0] + (0.03 if deg != 0 else 0):
                best = (sc, r.transformation)
        T_acc = best[1]
        reg = None
        for thr, iters in ((0.012, 60), (0.006, 80), (0.004, 60)):   # coarse to fine: observation onto model
            reg = reg_mod.registration_icp(dst, src, thr, T_acc, reg_mod.TransformationEstimationPointToPoint(),
                                           reg_mod.ICPConvergenceCriteria(max_iteration=iters))
            T_acc = reg.transformation
        T = np.linalg.inv(T_acc)      # moves the predicted cloud onto the observation
        shift = float(np.linalg.norm(T[:3, 3] + (T[:3, :3] - np.eye(3)) @ pred.mean(0)))
        ang = float(np.degrees(G.rot_angle(np.eye(3), T[:3, :3])))
        if (_memory.of(harness).get("held_fit_observer")==a and _memory.of(harness).get("held_fits") is not None
                and len(obs)>=45 and reg.fitness>=.50 and reg.inlier_rmse<=.0038 and shift<.045):
            # Keep the measured fit separate from the persistent attachment until the release check.
            candidate=G.transform(T,pred)
            _memory.of(harness)["held_fits"].append(candidate)
        if reg.fitness < 0.4:
            att["pose_uncertain"] = True      # put down, it is not placed where the model would guess (see sdk)
            notes.append(f"held {ent.name}: only {reg.fitness:.0%} of what the cameras see near the gripper matches "
                         f"the model; its pose in the hand is uncertain")
            continue
        local_fit=(distinct and shift<.020 and ang<18. and reg.fitness>=.55 and reg.inlier_rmse<.004)
        if (shift < 0.09 and reg.fitness > 0.75) or local_fit:
            new_world = G.transform(T, pred)
            keep = _evidence._observed_held_extent(harness, new_world, cams)
            refined = not keep.all()
            if refined:
                new_world = new_world[keep]
                if len(ent.cols) == len(keep):
                    ent.cols = ent.cols[keep]
                if len(ent.rng) == len(keep):
                    ent.rng = ent.rng[keep]
            T_tcp_now = harness.twin.tcp(a, cap["qpos"])
            att["points_tcp"] = G.transform(G.inv(T_tcp_now), new_world)
            att["T_tcp_obj"] = G.inv(T_tcp_now) @ T @ T_tcp_now @ att["T_tcp_obj"]
            ent.sigma_touch = float(reg.inlier_rmse)   # what remains after the look: the registration residual
            att["pose_uncertain"] = False
            att["pose_observed"] = True
            att["last_fit_tcp"] = T_tcp_now.copy()
            att["last_fit_gap"] = float(harness.real.finger_gap(a))
            if refined or shift > .003 or ang > 4.:
                harness.twin.update_attached_collision(a, cap["qpos"])
                harness.model.version += 1
            notes.append(f"held {ent.name}: re-registered in the {a} hand from {views} "
                         f"(correction {shift * 1000:.1f} mm, {ang:.1f} deg; residual {reg.inlier_rmse * 1000:.1f} mm, "
                         f"{reg.fitness:.0%} of the seen points explained)."
                         + (" It has swung in the grip: plans made before this look no longer apply, solve again."
                            if ang > 12 else ""))
        else:
            att["pose_uncertain"] = True
            notes.append(f"held {ent.name}: seen {shift * 1000:.0f} mm / {ang:.0f} deg away from where the model "
                         f"holds it; not corrected automatically. Look again from closer, or put it down and regrasp.")
    return notes
