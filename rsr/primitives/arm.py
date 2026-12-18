"""An arm as every program uses it: where it is, moving it, opening and closing its hand."""
from __future__ import annotations

from rsr.base import geom as G
import numpy as np


class ArmPrimitives:
    def __init__(self, ctx, name):
        self.ctx, self.name = ctx, name

    # -- state
    def pose(self):
        """Current TCP pose (4x4)."""
        return self.ctx.H.twin.tcp(self.name, self.ctx.q)

    def gap(self):
        """Finger opening in metres (measured on the real robot, predicted in the twin)."""
        return self.ctx.gap[self.name]

    def holding(self):
        h = self.ctx.H.twin.held(self.name)
        return None if h is None else h["name"]

    def reachable(self, T):
        return self.ctx.geo.reachable(self.name, T)

    # -- motion
    def move(self, T, linear=False, touch=None, ignore=(), speed=None, guard=False, label=None, partial=False):
        """Move the TCP to pose T.
        linear: straight-line Cartesian motion (use for approach/retreat/insertion).
        touch:  name(s) of entities this motion is meant to contact; they are left out of the
                clearance test (everything else must stay clear).
        guard:  stop when the arm meets resistance (real robot); use for moves into imagined space.
        speed:  fraction of full speed. By default the harness chooses: slow into contact, moderate while carrying
                or holding on to something, slower still on a weak hold, full otherwise."""
        target=np.asarray(T,dtype=float)
        if target.shape==(3,):
            target=G.make_T(target,self.pose()[:3,:3])
        return self.ctx.do_move(self,target,linear,touch,ignore,speed,guard,label,partial)

    def lift(self, dz=0.10, **kw):
        """Straight up by dz, or as far up as the arm can go if that is less (at least 40% of it)."""
        kw.setdefault("label", "lift")
        return self.move(G.shift(self.pose(), dz=dz), linear=True, partial=True, **kw)

    def move_rel(self, dx=0.0, dy=0.0, dz=0.0, local=False, **kw):
        """Straight-line move by an offset (world axes, or the TCP's own axes with local=True)."""
        kw.setdefault("linear", True)
        return self.move(G.shift(self.pose(), dx, dy, dz, local=local), **kw)

    def back_off(self, dist=0.08, **kw):
        """After letting go (or to clear a spot): a straight move away from where the hand is, as far as the
        arm can go up to dist: up if it can, otherwise back along its own approach axis, otherwise a mix. If
        there is no room in any of these directions the hand stays where it is; that is reported, not an error."""
        c = self.ctx
        kw.setdefault("label", "back_off")
        T0 = self.pose()
        for d in (dist, 0.5 * dist):
            for T in (G.shift(T0, dz=d), G.shift(T0, dx=-d, local=True), G.shift(G.shift(T0, dx=-0.7 * d, local=True), dz=0.7 * d)):
                if c.H.twin.plan(self.name, T, c.q, linear=True, check_env=False, partial=True)["ok"]:
                    return self.move(T, linear=True, partial=True, **kw)
        return c.record_step({"op": "move", "arm": self.name, "label": kw["label"], "verdict": "FEASIBLE", "linear": True,
                          "target": [round(float(v), 4) for v in T0[:3, 3]],
                          "partial": "did not move: the arm has no room to back off upward or along its approach axis here"})

    def home(self, **kw):
        """Go back to where this arm started: out of the other arm's way and out of the cameras' view."""
        kw.setdefault("label", "home")
        return self.move(self.ctx.H.twin.tcp(self.name, self.ctx.H.home_q), **kw)

    def follow(self, poses, touch=None, guard=False, label=None):
        """Straight-line moves through a list of poses (e.g. an arc from geo.arc)."""
        out = None
        for i, T in enumerate(poses):
            out = self.move(T, linear=True, touch=touch, guard=guard, label=f"{label or 'follow'}[{i}]")
        return out

    def open(self, width=None, label=None):
        """Open the fingers: fully, or to width (m) apart, to come in between things where fully open fingers would not
        fit. Lets go of what the hand holds."""
        return self.ctx.do_grip(self, 1.0, label, width=width)

    def guide(self, T, support, label="guarded fixture contact"):
        from rsr.execution.contact import guide
        return guide(self.ctx,self,T,support,label)

    def close(self, attach=None, label=None, thin=False):
        """Close the fingers. This is a touch. A small free object between the fingers becomes held and
        is carried along. A handle or edge of something big or fixed is only gripped: the hand holds on
        to it, the model does not assume the whole thing comes along. attach=True/False overrides.
        thin=True: what the fingers close on is thinner than they can measure (cloth, paper, a card): the hand
        stays closed even when the fingers meet, and the robot does not take a closed hand for an empty one
        until it is opened again. Whether it came along shows when the hand moves: lift a little and look."""
        return self.ctx.do_grip(self, 0.0, label, attach, thin=thin)
