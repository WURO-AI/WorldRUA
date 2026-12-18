"""The placement targets a program has been issued, and what has been corroborated about them. Both live for the
length of one run of a program, in the slots the runtime offers the modules above it (ctx.slots)."""
import copy

from ...base.errors import Stop


def _issued(ctx):
    return ctx.slots.setdefault("placement_targets", {})


def issue_target(ctx, spec):
    target = copy.copy(spec)
    _issued(ctx)[id(target)] = (target, spec)
    return target


def spec_of(ctx, target):
    issued = _issued(ctx).get(id(target))
    if issued is None or issued[0] is not target:
        raise Stop("select observed geometry with geo.placement_target in this program")
    return issued[1]


def corroborated(ctx):
    """id(target) -> the anchors of its supporting rim that fresh frames have corroborated in this program."""
    return ctx.slots.setdefault("corroborated_targets", {})
