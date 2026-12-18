"""What ends a program early, and what a solver returns."""


class Stop(Exception):
    """Raised inside a program to end it early (commit horizon reached, or a touch failed)."""


class DeferToObservation(Exception):
    """A commit will plan the remaining manipulation after a fresh observation."""


class Found(list):
    """What a solver returns: a list, best first. Taking an item from an empty one stops the program with
    the solver's own explanation instead of a bare IndexError."""

    def __init__(self, items=(), what="solution", why=None):
        super().__init__(items)
        self.what, self.why = what, why

    def __getitem__(self, i):
        if not len(self) and isinstance(i, int):
            w = self.why() if callable(self.why) else self.why
            raise Stop(f"no {self.what} found. " + ("; ".join(w) if isinstance(w, (list, tuple)) else str(w or "")))
        r = super().__getitem__(i)
        return Found(r, self.what, self.why) if isinstance(i, slice) else r
