"""Run policy and uncertainty settings, read once when the harness starts."""

import math
import os

# Run policy: what the harness does on its own beyond what a program asks. A harness may carry its own choice as
# H.policy (a dict); one without it runs with DEFAULT_POLICY, the full system.
DEFAULT_POLICY = {
    "active_views": True,              # wrist-camera views may be planned and taken (inspect, look_at, held-pose views)
    "execute_undecided": False,        # a motion judged UNDECIDED runs as FEASIBLE, without an extra observation
    "guided_release": True,            # contained, side and shallow releases are seated with guarded fixture contact
    "guided_surface_release": True,    # surface releases also register the seated hold and accept a low partial view
}


def policy(H, flag):
    """One switch of the harness's run policy (H.policy, else DEFAULT_POLICY)."""
    chosen = getattr(H, "policy", None)
    return (chosen if isinstance(chosen, dict) else DEFAULT_POLICY).get(flag, DEFAULT_POLICY[flag])


def _number(name, default, *, percentile=False):
    raw = os.environ.get(name, str(default))
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number, got {raw!r}") from None
    if percentile:
        if not 0 <= value <= 100:
            raise ValueError(f"{name} must be in [0, 100], got {raw!r}")
    elif not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {raw!r}")
    return value


# Recommended planner defaults. The paper uses k=2 (see docs/SETTINGS.md).
# Environment distances are in millimetres. Geometry and motion use metres.
K_CONF = _number("RSR_K_CONF", 1.0)
SIGMA_ROBOT = _number("RSR_SIGMA_ROBOT_MM", 1.5) / 1000
PEN = _number("RSR_PEN_MM", 1.5) / 1000
RANGE_PERCENTILE = _number("RSR_RANGE_PERCENTILE", 10.0, percentile=True)
QUERY_SIGMA = os.environ.get("RSR_QUERY_SIGMA", "combined")
if QUERY_SIGMA not in ("combined", "entity"):
    raise ValueError(f"RSR_QUERY_SIGMA must be combined or entity, got {QUERY_SIGMA!r}")


def uncertainty_settings():
    """Effective values on the daemon, in the same units as local.env."""
    return {"RSR_K_CONF": K_CONF, "RSR_SIGMA_ROBOT_MM": SIGMA_ROBOT * 1000,
            "RSR_PEN_MM": PEN * 1000, "RSR_RANGE_PERCENTILE": RANGE_PERCENTILE,
            "RSR_QUERY_SIGMA": QUERY_SIGMA}


SIGMA_TOUCH = {"grasp": 0.004, "release": 0.003}  # default outcome uncertainty per kind of touch
SIGMA_LOOK = 0.0015     # what a look is expected to leave of a touch's uncertainty (typical registration residual)


def fixture_rules(harness):
    """What the platform declares about placement fixtures (its spec()["placement"]); empty when it declares nothing."""
    spec = getattr(harness, "spec", None)
    rules = spec.get("placement") if isinstance(spec, dict) else None
    return rules if isinstance(rules, dict) else {}


def is_enclosed_fixture(name, rules):
    """A side-opening appliance by the platform's naming (rules["appliance_keywords"])."""
    return any(word in str(name).lower() for word in rules.get("appliance_keywords", ()))


def is_fixture_surface(name, rules):
    """The appliance itself or one of its moving panels (rules["panel_keywords"])."""
    return is_enclosed_fixture(name, rules) or any(word in name.lower() for word in rules.get("panel_keywords", ()))
