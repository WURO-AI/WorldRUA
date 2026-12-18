"""WorldRUA: a robot-use agent with a built-in world model. A coding agent operates a robot through programs that
are rehearsed in the agent's own model of the scene before they run.

The package is laid out in layers (docs/ARCHITECTURE.md); `tools/check_structure.py --strict` keeps them apart.
Importing `rsr` loads nothing heavy: the thin client (`rsr.cli`) must start fast.
"""

__version__ = "2.2.0"
