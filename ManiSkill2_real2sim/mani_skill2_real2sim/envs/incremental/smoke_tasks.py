"""Minimal registration used to validate incremental-task isolation.

This class intentionally changes no task behavior.  It proves that a new,
uniquely named environment can reuse an existing implementation without
replacing or monkey-patching the original registration.
"""

from mani_skill2_real2sim.envs.custom_scenes.put_on_in_scene import (
    PutCarrotOnPlateInScene,
)
from mani_skill2_real2sim.utils.registration import register_env


@register_env("IncrementalPutCarrotOnPlateSmoke-v0", max_episode_steps=60)
class IncrementalPutCarrotOnPlateSmoke(PutCarrotOnPlateInScene):
    """Behavior-identical alias reserved for registry-isolation testing."""

