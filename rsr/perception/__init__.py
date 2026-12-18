"""Looking: frames become the world model, and the frames already taken answer questions."""
from ..state import world as _world
from . import features as _features

_world.DESCRIBE = _features.describe      # how an entity gets its parametric features (Entity.f)
