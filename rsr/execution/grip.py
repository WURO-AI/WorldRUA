"""Closing and opening a hand, in the twin or on the robot, and what the model learns from it.
The functions take the program context."""
from __future__ import annotations

from rsr.base import geom as G
from rsr.base.policy import SIGMA_TOUCH
from rsr.base.errors import Stop
from rsr.state.world import liftable
import numpy as np
from rsr.state import memory as _memory


def _close(ctx, arm, width):
    """Close in one continuous motion at the gripper's own speed. The fingers stop where the object is, and where
    they stopped is the measurement. (Closing in small steps let the first finger to touch push a light or tall
    object away, or over, before the other finger arrived.)"""
    return ctx.H.real.gripper(arm, 0.0)


def do_grip(ctx, arm, val, label, attach=None, thin=False, width=None, checked_release=False):
    ctx.gate_step()
    H = ctx.H
    held = H.twin.held(arm.name)
    thin_hold = _memory.of(H).setdefault("thin_hold", {})      # arm -> closed on something too thin to measure
    if val >= 0.5:
        thin_hold.pop(arm.name, None)
    rec = {"op": "close" if val < 0.5 else "open", "arm": arm.name, "label": label, "verdict": "FEASIBLE"}
    if val < .5 and ctx.mode == "real" and hasattr(H, "images"):
        H.images.raw("before_close", step=ctx.i)
    H.touched(arm.pose()[:3, 3])        # frames taken before this no longer say what is empty around the hand
    ctx.step_caption(f"{arm.name} {'close' if val < 0.5 else 'open'}")
    if val < 0.5:  # ---- close: a touch
        T = arm.pose()
        best, best_n, width = None, 0, 0.0
        g = H.gripper
        frac = 0.0
        others = [a for a in H.twin.ARMS if a != arm.name]
        for e in H.model.entities.values():
            if e.held_by == arm.name or e.missing or len(e.pts) == 0:
                continue          # something in the other hand can be taken: that is a hand-over
            p = G.transform(G.inv(T), e.pts)
            inside = ((p[:, 0] > g["tip_x"] - g["finger_len"]) & (p[:, 0] < g["tip_x"] + 0.004) &
                      (np.abs(p[:, 1]) < g["max_gap"] / 2) & (np.abs(p[:, 2]) < g["finger_width"] / 2 + 0.004))
            if inside.sum() > best_n:
                best, best_n = e, int(inside.sum())
                width = float(np.ptp(p[inside, 1]))
                frac = float(inside.mean())
        if best is None or best_n < 8:
            rec["note"] = "nothing is between the fingers in the model"
            rec["seen_width_mm"] = 0.0
            if ctx.mode == "real":
                r = H.real.gripper(arm.name, 0.0)
                ctx.q = H.real.qpos().copy()
                ctx.gap[arm.name] = r["gap"]
                rec["measured_gap_mm"] = round(r["gap"] * 1000, 1)
            else:
                ctx.gap[arm.name] = 0.0
            return ctx.record_step(rec)
        # the width the planner meant, when the hand stands at one of the grasps it returned (the same pinch with the
        # hand turned half a turn counts): what lies between the open fingers may be more than the pads close on
        known = False
        for a_, P_, w_, k_, _pre in reversed(ctx.planned):
            if (a_ == arm.name and float(np.linalg.norm(P_[:3, 3] - T[:3, 3])) < 0.008
                    and float(P_[:3, 0] @ T[:3, 0]) > 0.98 and abs(float(P_[:3, 1] @ T[:3, 1])) > 0.98):
                width, known = float(w_), bool(k_)
                rec["planned_grasp"] = True
                break
        rec.update(grasped=best.name, seen_width_mm=round(width * 1000, 1))
        if not known:
            rec["seen_width_mm"] = f"{width * 1000:.0f} (not seen past both fingers)"
        if ctx.mode == "real" and best.held_by in others:
            # Taking something from the other hand: it hangs in a grip and may have been nudged on the way in.
            # Look once more and close only if it is still between these fingers; closing on air knocks it loose.
            H.look(list(H.fixed_cams), annotate=False)
            p2 = G.transform(G.inv(T), best.pts)
            still = ((p2[:, 0] > g["tip_x"] - g["finger_len"]) & (p2[:, 0] < g["tip_x"] + 0.004) &
                     (np.abs(p2[:, 1]) < g["max_gap"] / 2) & (np.abs(p2[:, 2]) < g["finger_width"] / 2 + 0.004)).sum()
            if still < max(8, 0.4 * best_n):
                rec["touch_failed"] = (f"{best.name} is no longer between the {arm.name} fingers (it moved in the other hand "
                                       f"while this hand came in); the fingers were not closed. Look, solve the grasp again "
                                       f"from where it is now, and come in more slowly")
                ctx.record_step(rec)
                raise Stop(rec["touch_failed"])
        if ctx.mode == "real":
            r = _close(ctx, arm.name, width)
            ctx.q = H.real.qpos().copy()
            ctx.gap[arm.name] = r["gap"]
            rec["measured_gap_mm"] = round(r["gap"] * 1000, 1)
            if getattr(H, "rec", None) is not None:
                H.rec.action({"step": ctx.i, "op": "close", "arm": arm.name, "gap_m": round(r["gap"], 4)})
            if r["gap"] < 0.0025 and thin:
                thin_hold[arm.name] = True
                rec["hold"] = "thin"
                rec["note"] = ("the fingers met: what they hold is thinner than they can measure. The hand stays closed; "
                               "lift a little and look to see that it came along")
            elif r["gap"] < 0.0025:
                # nothing caught: open again, so that the next attempt does not come in with closed fingers
                r2 = H.real.gripper(arm.name, 1.0)
                ctx.q = H.real.qpos().copy()
                ctx.gap[arm.name] = r2["gap"]
                rec["touch_failed"] = f"fingers closed completely: {best.name} is not in the hand (the hand has opened again)"
                ctx.record_step(rec)
                raise Stop(rec["touch_failed"])
            will_carry = attach if attach is not None else (liftable(best) or frac > 0.08)
            # The fingers are the gauge: they stop where the object is. Only where the cameras saw past both pads
            # (the width was known) does stopping far short of it mean something: the fingers caught an edge or a lip
            # instead of the body, and carrying it ends in a slip. Let go while it still rests where it was.
            if (will_carry and best.held_by is None and known and width >= 0.03 and r["gap"] < 0.4 * width
                    and not thin):
                rec["touch_failed"] = (f"the fingers closed to {r['gap'] * 1000:.0f} mm on a part seen to be {width * 1000:.0f} mm "
                                       f"wide: they caught an edge of {best.name}, not its body. The hand has opened again; "
                                       f"look, then choose another grasp")
                r2 = H.real.gripper(arm.name, 1.0)
                ctx.q = H.real.qpos().copy()
                ctx.gap[arm.name] = r2["gap"]
                ctx.record_step(rec)
                raise Stop(rec["touch_failed"])
            if will_carry and best.held_by is None and not thin_hold.get(arm.name):
                g, gw = r["gap"], H.gripper
                rec["hold"] = ("weak" if g < gw.get("weak_below_m", 0.012) else
                               ("firm" if g >= gw.get("firm_from_m", 0.025) else "medium"))
                if rec["hold"] == "weak":
                    rec["note"] = (f"weak hold: the fingers stopped at {g * 1000:.0f} mm, so they squeeze lightly. It is "
                                   f"carried slowly; if it must be tilted, swung or handed over, a deeper or wider grasp holds better")
        else:
            ctx.gap[arm.name] = width
        ctx.hold_gap[arm.name] = ctx.gap[arm.name]
        carry = attach if attach is not None else (liftable(best) or frac > 0.08)
        if best.held_by in others:
            other = best.held_by
            H.gripping[arm.name] = best.name
            rec["grasped"] = (f"{best.name} (both hands hold it now; it becomes the {arm.name} hand's when the "
                              f"{other} hand opens)")
        elif carry:
            pts = best.pts.copy()
            H.model.hold(best, arm.name, SIGMA_TOUCH["grasp"])
            H.twin.attach(arm.name, best.name, pts, ctx.q, T_obj=best.T)
            rec["sigma_after_touch_mm"] = round(best.sigma * 1000, 2)
        else:
            H.gripping[arm.name] = best.name
            rec["grasped"] = f"{best.name} (gripped by a part; not carried)"
        ctx.env_key = None
    else:          # ---- open: a touch if something is held
        ctx.hold_gap.pop(arm.name, None)
        held = H.twin.held(arm.name)
        if H.gripping.pop(arm.name, None):
            rec["let_go"] = True
        if held is not None:
            H.sync_held(ctx.q)
            pts = H.twin.held_points(arm.name, ctx.q)
            ent = H.model.get(held["name"])
            other = next((a for a in H.twin.ARMS if a != arm.name and H.gripping.get(a) == ent.name), None)
            if other is not None:                      # another hand already has it: hand-over
                H.gripping.pop(other)
                H.twin.detach(arm.name)
                H.twin.attach(other, ent.name, pts, ctx.q, T_obj=ent.T)
                ent.held_by = other
                ent.sigma_touch += SIGMA_TOUCH["grasp"]
                H.model.version += 1
                rec["handed_over"] = f"{ent.name} is now held by the {other} hand"
            elif held.get("pose_uncertain"):
                # a look found it elsewhere in the hand than the model holds it (it swung or slid): its points put
                # down at the model's pose would be a ghost where it is not, blocking plans; the next look finds it
                H.twin.detach(arm.name)
                H.model.fell(ent)
                rec["released"] = ent.name
                rec["note"] = (f"{ent.name} was let go while its pose in the hand was uncertain (it had moved in the "
                               f"grip): the model does not guess where it landed. A look shows where it is")
            else:
                H.model.release(ent, pts, SIGMA_TOUCH["release"])
                H.twin.detach(arm.name)
                rec["released"] = ent.name
                if not H.model.supported(ent):
                    H.model.fell(ent)
                    rec["note"] = (f"{ent.name} was let go above nothing seen to hold it up, so it has fallen: the model "
                                   f"no longer places it in the air. A look shows where it is (inside a container below, "
                                   f"or elsewhere)")
            ctx.env_key = None
            ctx.just_released[arm.name] = ent.name
        if width is not None:
            width = float(np.clip(width, 0.0, H.gripper["max_gap"]))
            rec["open_width_mm"] = round(width * 1000, 1)
        if ctx.mode == "real":
            if hasattr(H, "images"):
                H.images.raw("before_open", step=ctx.i)
            r = H.real.gripper(arm.name, 1.0 if width is None else H.real.gripper_value(arm.name, width))
            ctx.q = H.real.qpos().copy()
            if hasattr(H, "images"):
                H.images.raw("after_open", step=ctx.i)
            ctx.gap[arm.name] = r["gap"]
            if width is not None:
                rec["measured_gap_mm"] = round(r["gap"] * 1000, 1)
            elif r["gap"] < H.gripper["max_gap"] - 0.003:
                # A full opening that stops short was stopped by something beside a finger. No check made before
                # opening can promise otherwise where contact with the surroundings is allowed, so the fingers,
                # which are the gauge, say it afterwards.
                rec["measured_gap_mm"] = round(r["gap"] * 1000, 1)
                short = (f"the fingers opened to {r['gap'] * 1000:.0f} mm, not the full {H.gripper['max_gap'] * 1000:.0f} mm: "
                         f"something beside them stopped the opening. Look before moving the hand sideways")
                rec["note"] = f"{rec['note']} Also: {short}" if rec.get("note") else short
            if getattr(H, "rec", None) is not None:
                H.rec.action({"step": ctx.i, "op": "open", "arm": arm.name, "gap_m": round(r["gap"], 4)})
        else:
            ctx.gap[arm.name] = H.gripper["max_gap"] if width is None else width
            if width is not None:
                ctx.q = H.twin.with_opening(arm.name, ctx.q, width)
    return ctx.record_step(rec)
