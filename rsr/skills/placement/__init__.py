"""Core acceptance of deliberate releases.

    geometry     placement targets and the checks a held or released payload must pass (pure geometry)
    observation  what fresh RGB-D says about a release: the supporting surface, the settled payload, and the held
                 pose just before letting go
    targets      placement targets selected from measured RGB-D points
    gate         the release protocol: check the held pose, open, withdraw, verify

Import the module you need (e.g. `from rsr.skills.placement import geometry as placement`); this package re-exports nothing,
so that patching a module attribute reaches every caller.
"""
