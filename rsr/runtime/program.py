"""A program runs twice: rehearsed in the twin, then for real as far as its verdict is decided."""
from __future__ import annotations

from rsr.runtime.ctx import Ctx
from rsr.base.errors import DeferToObservation
from rsr.base.errors import Stop
from rsr.base.clock import PlanningClock
time = PlanningClock()
import traceback


def program_error(code: str):
    """What an exception in a program is reported as: (for the agent, for the record).
    The agent can change only its own program and cannot read the harness, so it is told the lines of its program
    the error came through, with their text, and the error itself. The whole call chain, however deep, is kept
    beside it in the reply (`traceback`), which the agent's command does not print."""
    import sys
    kind, exc, tb = sys.exc_info()
    lines = code.splitlines()
    mine = [f.lineno for f in traceback.extract_tb(tb) if f.filename == "<program>"]
    if not mine and isinstance(exc, SyntaxError) and exc.filename == "<program>" and exc.lineno:
        mine = [exc.lineno]
    shown = [f"line {n} of the program: {lines[n - 1].strip() if 0 < n <= len(lines) else ''}" for n in mine]
    return "\n".join(shown + [f"{kind.__name__}: {exc}"]), traceback.format_exc()[-6000:]


def run_program(H, code: str, commit: bool):
    """Rehearse the program in the twin; if asked and the verdict allows, run it for real."""
    out = {"rehearsal": None, "executed": None}
    t_reh0 = time.time()
    snap = H.snapshot()
    ctx = Ctx(H, "twin", commit_preview=commit)
    err = None
    full = None
    deferred = None
    try:
        exec(compile(code, "<program>", "exec"), ctx.namespace())
    except DeferToObservation as e:
        deferred = str(e)
    except Stop as e:
        err = str(e)
    except SystemExit:
        # the program ended itself (exit(), sys.exit(), raise SystemExit): that ends the program, not the harness
        ctx.prints.append("program ended by SystemExit")
    except Exception:
        err, full = program_error(code)
    finally:
        if hasattr(H, "images"):
            H.images.model("rehearsal_end", ctx.q, commit=commit, stopped=err, deferred=deferred)
        H.restore(snap)
    verdicts = [r.get("verdict") for r in ctx.trace]
    horizon = next((i for i, v in enumerate(verdicts) if v != "FEASIBLE"), len(verdicts))
    overall = "INFEASIBLE" if "INFEASIBLE" in verdicts else ("UNDECIDED" if "UNDECIDED" in verdicts else "FEASIBLE")
    if err and overall == "FEASIBLE":
        overall = "ERROR"
    # everything rehearsed after a look() is a forecast: the look itself will decide it on the real robot
    first_look = next((i for i, r in enumerate(ctx.trace) if r["op"] == "look"), None)
    for r in ctx.trace:
        if first_look is not None and r["i"] > first_look:
            r["forecast"] = True
    first_inf = next((i for i, v in enumerate(verdicts) if v == "INFEASIBLE"), None)
    if first_inf is None and err is not None:
        first_inf = len(verdicts)            # the program itself broke after its last recorded step
    bad_before_look = first_inf is not None and (first_look is None or first_inf <= first_look)
    out["rehearsal"] = {"verdict": overall, "steps": ctx.trace, "commit_horizon": horizon,
                        "stopped": err, "log": ctx.prints, "first_look": first_look,
                        "path_search": ctx.search_stats}
    if full:
        out["rehearsal"]["traceback"] = full
    if deferred:
        out["rehearsal"]["deferred"] = deferred
    if not commit:
        return out
    if bad_before_look or horizon == 0:
        out["executed"] = {"ran_steps": 0, "why": "nothing was certified; fix the program or the model first"}
        return out
    t_reh = time.time() - t_reh0
    t_real0 = time.time()
    ctx2 = Ctx(H, "real", horizon=horizon)
    err2 = None
    full2 = None
    try:
        exec(compile(code, "<program>", "exec"), ctx2.namespace())
    except Stop as e:
        err2 = str(e)
    except SystemExit:
        ctx2.prints.append("program ended by SystemExit")
    except Exception:
        err2, full2 = program_error(code)
    spent = {"rehearsal_s": round(t_reh, 2), "real_s": round(time.time() - t_real0, 2),
             "solvers_rehearsal": dict(ctx.geo.spent), "solvers_real": dict(ctx2.geo.spent),
             "planning_real_s": round(sum(r.get("plan_s") or 0 for r in ctx2.trace), 2),
             "motion_real_s": round(sum(r.get("duration_s") or 0 for r in ctx2.trace if r.get("executed")), 2)}
    out["executed"] = {"ran_steps": sum(1 for r in ctx2.trace if r.get("executed") or r["op"] != "move"),
                       "steps": ctx2.trace, "stopped": err2, "log": ctx2.prints, "spent": spent,
                       "path_search": ctx2.search_stats,
                       "certified_steps": horizon, "program_steps": len(verdicts)}
    if full2:
        out["executed"]["traceback"] = full2
    return out
