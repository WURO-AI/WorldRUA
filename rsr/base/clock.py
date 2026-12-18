"""Planning clock: wall time less the time spent in excluded() blocks.

Planners read their budgets and deadlines from PlanningClock (a drop-in for the time module); the daemon's task clock
subtracts excluded_s() too. The research images (rsr.images) and the recorder (rsr.record) wrap their own work in
excluded(), so neither uses a planning budget nor counts on the task clock.

A platform may itself report part of such a block as time a robot would not have spent (sim_overhead_s: a capture on
a simulator whose rendering it leaves out). The task clock subtracts that already, so excluded(already=...) keeps it
out of excluded_s(): no second is taken off the task clock twice.
"""
from contextlib import contextmanager
import time

_excluded = 0.              # seconds spent in excluded() blocks
_counted_elsewhere = 0.     # the part of them a platform reports as its own overhead


class PlanningClock:
    def monotonic(self):
        return time.monotonic() - _excluded

    def __getattr__(self, name):
        return getattr(time, name)


@contextmanager
def excluded(already=None):
    """already: a callable giving the seconds another account leaves out of the task clock so far (a platform's
    sim_overhead_s). What it gains during the block stays out of excluded_s()."""
    global _excluded, _counted_elsewhere
    start = time.monotonic()
    before = _read(already)
    try:
        yield
    finally:
        took = time.monotonic() - start
        _excluded += took
        _counted_elsewhere += min(took, max(0.0, _read(already) - before))


def _read(already):
    if already is None:
        return 0.0
    try:
        return float(already())
    except Exception:
        return 0.0


def excluded_s():
    """Seconds spent in excluded() blocks so far that nothing else leaves out of the task clock."""
    return _excluded - _counted_elsewhere


def planning_excluded_s():
    """Seconds the planning clock leaves out so far: every excluded() block, whatever else also accounts for it.
    PlanningClock subtracts these, and a search worker is set to the same value (sync_worker)."""
    return _excluded


def sync_worker(seconds):
    """Align absolute deadlines in a search worker with the daemon's planning clock (seconds: the daemon's
    planning_excluded_s())."""
    global _excluded, _counted_elsewhere
    _excluded = seconds
    _counted_elsewhere = 0.
