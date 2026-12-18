"""A move of an arm: planned, judged, and then carried out in the twin or on the robot.
The functions take the program context."""
from __future__ import annotations

from rsr.base import geom as G
from rsr.base.errors import Stop
from rsr.base.policy import is_fixture_surface
import numpy as np
from rsr.base.policy import fixture_rules
from rsr.base.policy import policy
from rsr.base.clock import PlanningClock
from rsr.state import memory as _memory
time = PlanningClock()


# how fast to move when the program does not say: grasping and carrying are done slowly
SPEED_CONTACT, SPEED_CARRY, SPEED_CARRY_WEAK = 0.35, 0.6, 0.4


def _speed(ctx, arm, held, gp, touch_n, linear, label):
    if held is not None or gp:
        g = ctx.hold_gap.get(arm)
        if g is not None and g < ctx.H.gripper.get("weak_below_m", 0.012):
            return SPEED_CARRY_WEAK, "carrying on a weak hold"
        return SPEED_CARRY, "carrying" if held is not None else "holding on to a part"
    if linear and label != "back_off" and any(n != "table" for n in touch_n):
        return SPEED_CONTACT, "moving into contact"
    return 1.0, ""


def do_move(ctx, arm, T, linear, touch, ignore, speed, guard, label, partial=False, probe=False):
    """probe=True: only plan and judge the move; returns its verdict, records and moves nothing."""
    ctx.gate_step()
    if not probe and _to_planned_grasp(ctx, arm.name, T) and ctx.H.twin.held(arm.name) is None \
            and arm.name not in ctx.H.gripping:
        want = _planned_opening(ctx, arm.name, T)
        if want is not None and abs(ctx.gap.get(arm.name, 1.0) - want) > 0.006:
            # a grasp between things: the fingers narrowed to the opening it was found with
            ctx.do_grip(arm, 1.0, f"open to {want * 1000:.0f} mm before grasping", width=want)
        elif want is None and ctx.gap.get(arm.name, 1.0) < 0.8 * ctx.H.gripper["max_gap"]:
            # going to a grasp (or its pre-pose) with the fingers closed would land them on the object: open first
            ctx.do_grip(arm, 1.0, "open before grasping")
    H, t0 = ctx.H, time.time()
    touch_n, ign_n = ctx.entity_names(touch), ctx.entity_names(ignore)
    # right after a release the fingers are still around what they let go of
    jr = ctx.just_released.get(arm.name) if probe else ctx.just_released.pop(arm.name, None)
    if jr and jr not in touch_n:
        touch_n.append(jr)
    gp = H.gripping.get(arm.name)   # the hand is holding on to part of this entity
    if gp and gp not in touch_n:
        touch_n.append(gp)
    if label == "back_off":       # leaving the way the hand came in: what that move touched is still around it
        for nm in ctx.last_touch.get(arm.name, []):
            if nm not in touch_n:
                touch_n.append(nm)
    else:
        if not probe:
            ctx.last_touch[arm.name] = list(touch_n)
    held = H.twin.held(arm.name)
    protected = set(ctx.protected_surfaces)
    rules = fixture_rules(H)
    if rules.get("strict_fixture_contact") and (held is not None or jr):
        protected.update(n for n in touch_n + ign_n if is_fixture_surface(n, rules))
    guided = getattr(ctx, "guided_contact", None)
    if guided is not None:
        protected.difference_update(guided[0])
    excluded = sorted(protected.intersection(touch_n + ign_n))
    touch_n = [n for n in touch_n if n not in protected]
    ign_n = [n for n in ign_n if n not in protected]
    if speed is None:
        speed, why_speed = _speed(ctx, arm.name, held, gp, touch_n, linear, label)
    else:
        why_speed = "as asked"
    ctx.set_scene([n for n in touch_n + ign_n if n != "table"])
    trees = ctx.scene_trees(exclude=touch_n + ign_n)
    def judge(path_pos):
        if guided is not None:
            from rsr.execution.contact import clear_proximal
            if not clear_proximal(ctx,arm.name,ctx.q,path_pos,guided[1]):
                return "INFEASIBLE", [], {}, "a proximal link approaches the contact fixture"
        return ctx.judge_motion(arm.name, ctx.q, path_pos, trees, protected)

    def score(path_pos):
        v = judge(path_pos)
        return {"FEASIBLE": 2, "UNDECIDED": 1, "INFEASIBLE": 0}[v[0]], v

    res = None if probe else ctx.reuse_movement(arm.name, T, linear, speed, judge)
    if res is None:
        res = H.twin.plan(arm.name, T, ctx.q, linear=linear, speed=speed, score=score, partial=partial and linear,
                          steady=held is not None, search=ctx.search if not linear and not probe else None)
    if not res["ok"] and guided is not None and linear and guard:
        from rsr.execution.contact import compliant_path
        option=compliant_path(H.twin,arm.name,ctx.q,T,speed)
        if option is not None and judge(option["position"])[0]=="FEASIBLE":
            res=option
    if (not res["ok"] and linear and guard and label in ctx.observed_line_labels and
            "scene_pcd_detail" in str(res.get("reason"))):
        observed = ctx.try_observed_line(arm.name, T, ctx.q, speed, judge)
        if observed is not None:
            res = observed
    rec = {"op": "move", "arm": arm.name, "label": label, "linear": bool(linear),
           "target": [round(float(v), 4) for v in T[:3, 3]]}
    if excluded:
        rec["note"] = f"collision checks retained for {', '.join(excluded)}"
    if speed != 1.0:
        rec["speed"] = f"{speed:.2f} ({why_speed})"
    if probe:
        return judge(res["position"])[0] if res["ok"] else "INFEASIBLE"
    if not res["ok"]:
        reason = res["reason"]
        if "scene_pcd" in reason:
            # say which entity is in the way, at the goal pose
            try:
                Tm = G.transform(T, np.array([[H.gripper["tip_x"], 0, 0], [0, 0, 0], [H.gripper["tip_x"] - 0.05, 0, 0]]))
                near = min(((float(t.query(Tm)[0].min()), nm) for nm, t in trees.items()), default=None)
                if near is not None:
                    model_name = f"the model (nearest: {near[1]}, {near[0] * 1000:.0f} mm from the hand at the goal)"
                    reason = reason.replace("scene_pcd_detail", model_name).replace("scene_pcd", model_name)
                    if near[1] in protected:
                        reason += " This surface stays in collision checks during placement. Change approach or obtain a fresh view."
                    else:
                        reason += (f" If touching {near[1]} is what this move is for, pass touch='{near[1]}' "
                                   "and make the last part a linear move from a pre-pose.")
            except Exception:
                pass
        rec.update(verdict="INFEASIBLE", reason=reason)
        return ctx.record_step(rec)
    path_check = ctx.movement_checks.get(label)
    if path_check is not None and not path_check(ctx.q, res["position"]):
        rec.update(verdict="INFEASIBLE", reason="moving payload meets the arm along the planned path")
        return ctx.record_step(rec)
    verdict, queries, detail, reason = judge(res["position"])
    if reason:
        rec["reason"] = reason
    rec.update(verdict=verdict, clearances=detail, duration_s=round(res["duration"], 2),
               plan_s=round(time.time() - t0, 2))
    if queries:
        rec["queries"] = queries
        if guided is not None and verdict == "FEASIBLE":
            rec["original_verdict"] = "UNDECIDED"
            rec["policy"] = "guarded_terminal_contact"
        if policy(H, "execute_undecided") and verdict == "FEASIBLE":
            rec["original_verdict"] = "UNDECIDED"
            rec["policy"] = "attempt_without_extra_observation"
    rec["path"] = res.get("kind")
    if res.get("reached", 1.0) < 0.999:
        rec["partial"] = f"went {res['reached']:.0%} of the way (the arm's limit along this line)"
        T = H.twin.tcp(arm.name, res["qpos_end"])
    if hasattr(H, "images") and ctx.mode == "twin":
        for idx in np.unique(np.linspace(0, len(res["position"])-1, 3).astype(int)):
            key_q = ctx.q.copy()
            key_q[H.twin.arm_idx[arm.name]] = res["position"][idx]
            H.images.model("rehearsal_path", key_q, step=ctx.i, label=label, path_index=int(idx), verdict=verdict)
    if verdict == "FEASIBLE" and ctx.mode == "real":
        if hasattr(H, "images"):
            H.images.raw("before_move", step=ctx.i, label=label)
        ctx.step_caption(f"{arm.name} {'line' if linear else 'move'} {label or ''}" + (f" (touch {', '.join(touch_n)})" if touch_n else ""))
        ex = H.real.execute({arm.name: res}, guard={"arm": arm.name, "err": .035 if guided is not None else .06} if guard else None)
        ctx.q = H.real.qpos().copy()
        if hasattr(H, "images"):
            H.images.raw("after_move", step=ctx.i, label=label)
        Tn = H.twin.tcp(arm.name, ctx.q)
        rec["executed"] = True
        if getattr(H, "rec", None) is not None:
            H.rec.action({"step": ctx.i, "op": "move", "arm": arm.name, "label": label, "linear": bool(linear),
                          "path": res.get("kind"), "tcp_target": [round(float(v), 4) for v in T[:3, 3]],
                          "stopped_on_contact": bool(ex["stopped"])}, res["position"])
        rec["reached_err_mm"] = round(float(np.linalg.norm(Tn[:3, 3] - T[:3, 3])) * 1000, 1)
        if held is None and touch_n:
            memory=_memory.of(H).get("_witnessed_passages",{})
            for fixture,(passage,_) in list(memory.items()):
                if fixture in touch_n or np.linalg.norm(Tn[:3,3]-passage["mouth_bottom"])<.25:
                    del memory[fixture]
        if rules.get("strict_fixture_contact") and any(is_fixture_surface(n, rules) for n in touch_n):
            H.cavity_wrist_caps.clear()
            H.cavity_cache.clear()
        if ex["stopped"]:
            rec["stopped_on_contact"] = True
            if (guided is None and rules.get("stop_on_short_guarded_carry") and held is not None
                    and rec["reached_err_mm"] > 15.0):
                rec["missed"] = f"guard stopped {rec['reached_err_mm']:.0f} mm short with the payload still held; look before proceeding"
                ctx.record_step(rec)
                raise Stop(rec["missed"])
        elif rec["reached_err_mm"] > 15.0 and partial:
            rec["partial"] = f"stopped {rec['reached_err_mm']:.0f} mm short (the arm's limit along this line)"
        elif rec["reached_err_mm"] > 15.0 and res.get("reached", 1.0) >= 0.999:
            rec["missed"] = (f"the {arm.name} hand ended {rec['reached_err_mm']:.0f} mm from where this move should have taken it: "
                             f"it was blocked by something or is at the edge of what the arm can do. Look before going on.")
            ctx.record_step(rec)
            raise Stop(rec["missed"])
        if held is not None or H.gripping.get(arm.name):
            gap_now = H.real.finger_gap(arm.name)
            if gap_now < 0.0025 and not _memory.of(H).get("thin_hold", {}).get(arm.name):
                what = held["name"] if held is not None else H.gripping.get(arm.name)
                if held is not None:
                    # it has fallen somewhere, not stayed at the hand: no ghost of it is left in the air there
                    # (it blocked the next grasps and placements); the next look finds where it is
                    ent = H.model.get(held["name"])
                    H.sync_held(ctx.q)
                    ent.held_by = None
                    ent.sigma_touch += 0.05
                    H.model.fell(ent)
                    H.twin.detach(arm.name)
                ctx.gap[arm.name] = gap_now
                ctx.hold_gap.pop(arm.name, None)
                H.gripping.pop(arm.name, None)
                ctx.env_key = None
                rec["slipped"] = (f"the fingers have closed completely: {what} slipped out of the {arm.name} hand "
                                  f"during this move. Where it is now is unknown; look to find it.")
                ctx.record_step(rec)
                raise Stop(rec["slipped"])
            ctx.gap[arm.name] = gap_now
    elif ctx.mode == "twin":
        ctx.q = res["qpos_end"]     # rehearsal goes on past an undecided step so that the rest is previewed
    if (held is not None or gp) and verdict == "FEASIBLE":
        H.touched(H.twin.tcp(arm.name, ctx.q)[:3, 3])     # what the hand carries or pulls has changed the scene there
        if gp and ctx.mode == "real" and rec.get("executed") and not rec.get("slipped"):
            # a part of something big was pulled or pushed (a drawer, a door): its old surfaces are now hidden behind
            # the new ones, where no camera can clear them. Rebuild it from what is seen now.
            H.model.forget(gp)
            rec["notes"] = [f"{gp} moved with the hand: its model was rebuilt from a fresh look"] + \
                H.look(list(H.fixed_cams), annotate=False).get("notes", [])
            ctx.env_key = None
    return ctx.record_step(rec)


def _planned_opening(ctx, arm, T):
    """the finger opening a planned grasp (or its pre-pose) at T was found with: None, fully open"""
    for a_, P_, pre, w in reversed(ctx.openings):
        if a_ == arm and any(float(np.linalg.norm(Q[:3, 3] - T[:3, 3])) < 0.008 and float(Q[:3, 0] @ T[:3, 0]) > 0.98
                             for Q in (P_, pre)):
            return w
    return None


def _to_planned_grasp(ctx, arm, T):
    for a_, P_, _w, _k, pre in ctx.planned:
        if a_ != arm:
            continue
        for Q in (P_, pre):
            if float(np.linalg.norm(Q[:3, 3] - T[:3, 3])) < 0.008 and float(Q[:3, 0] @ T[:3, 0]) > 0.98:
                return True
    return False
