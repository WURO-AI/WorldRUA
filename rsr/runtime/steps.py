"""The steps of a program: which may run for real, what each leaves in the trace, and where the
rehearsal hands over to observation. The functions take the program context."""
from __future__ import annotations

from rsr.base.errors import DeferToObservation
from rsr.base.errors import Stop
import numpy as np
from rsr.base.clock import PlanningClock
time = PlanningClock()


def gate_step(ctx):
    # Steps certified in rehearsal run. Past that point a step runs only if a look inside the program
    # has since brought new knowledge; it is then judged on the spot, against what is known now.
    if ctx.mode == "real" and ctx.horizon is not None and ctx.i >= ctx.horizon and not ctx.looked:
        raise Stop(f"commit horizon reached before step {ctx.i}")


def step_caption(ctx, text):
    if ctx.mode == "real" and getattr(ctx.H, "rec", None) is not None:
        ctx.H.rec.caption = f"#{ctx.i} {text}"


def record_step(ctx, rec):
    if rec.get("op") == "close" and ctx.mode == "real" and hasattr(ctx.H, "images"):
        ctx.H.images.raw("after_close", step=ctx.i)
    ctx.H.sync_held(ctx.q)
    rec["i"] = ctx.i
    if ctx.mode == "real" and getattr(ctx.H, "rec", None) is not None:
        bits = [f"#{ctx.i}", rec.get("op", ""), rec.get("arm") or "", rec.get("label") or "", rec.get("verdict", "")]
        for k in ("grasped", "released", "handed_over", "reason", "slipped", "missed", "touch_failed"):
            if rec.get(k):
                bits.append(f"{k}: {rec[k]}")
        ctx.H.rec.event(" ".join(str(b) for b in bits if b),
                         level="INFO" if rec.get("verdict") == "FEASIBLE" and not rec.get("slipped") else "WARN")
    if ctx.mode == "twin" and hasattr(ctx.H, "images"):
        ctx.H.images.model("rehearsal", ctx.q, step=ctx.i, op=rec["op"], label=rec.get("label"),
                            target=rec.get("target"), verdict=rec.get("verdict"), reason=rec.get("reason"))
    ctx.trace.append(rec)
    ctx.i += 1
    if rec.get("verdict") == "INFEASIBLE":
        raise Stop(f"step {rec['i']} is infeasible: {rec.get('reason')}")
    if ctx.mode == "real" and rec.get("verdict") == "UNDECIDED":
        raise Stop(f"step {rec['i']} is undecided on the real state")
    return rec


def ensure_planning_look(ctx):
    H = ctx.H
    cams = list(H.fixed_cams)
    now = time.monotonic()
    if ctx.mode == "real" and cams and all(
        cam in H.last_caps
        and now - H.last_caps[cam].get("captured_at", -np.inf) <= 12.
        and H.last_caps[cam].get("tick") == H.tick
        and np.max(np.abs(np.asarray(H.last_caps[cam]["qpos"]) - ctx.q)) <= .003
        for cam in cams
    ):
        ctx.gate_step()
        ctx.looked = True
        return ctx.record_step({"op": "look", "cams": cams, "verdict": "FEASIBLE",
                             "note": "reused a fresh observation at the same unchanged robot state"})
    return ctx.do_look(cams)


def defer_motion_forecast(ctx):
    if (ctx.mode == "twin" and ctx.commit_preview and ctx.trace
            and ctx.trace[-1].get("op") == "look"
            and all(step["verdict"] == "FEASIBLE" for step in ctx.trace)):
        raise DeferToObservation("plan the remaining manipulation after the committed observation")
