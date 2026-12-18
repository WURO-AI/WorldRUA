"""What a harness remembers within an episode beyond the world model: the caches of solvers, the receipts of
checked releases, what has been witnessed. It is one dict per harness, made on first use; a name in it belongs to
the module that writes it. A rehearsal does not roll it back (as before, when these were keys of H.__dict__)."""


def of(harness):
    """The episode memory of a harness."""
    memory = getattr(harness, "episode_memory", None)
    if memory is None:
        memory = harness.episode_memory = {}
    return memory
