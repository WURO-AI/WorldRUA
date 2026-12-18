"""The time a solver takes, kept on the object that offers it (geo.spent)."""
from __future__ import annotations

from rsr.base.clock import PlanningClock
time = PlanningClock()


def timed(fn):
    import functools

    @functools.wraps(fn)
    def wrap(self, *a, **k):
        t0 = time.time()
        try:
            return fn(self, *a, **k)
        finally:
            self.spent[fn.__name__] = round(self.spent.get(fn.__name__, 0.0) + time.time() - t0, 2)
    return wrap
