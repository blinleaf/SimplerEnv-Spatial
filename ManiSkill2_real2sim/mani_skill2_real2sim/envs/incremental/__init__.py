"""Opt-in environment registrations for locally added tasks.

Do not import this package from :mod:`mani_skill2_real2sim.envs`.  Keeping the
import explicit guarantees that legacy evaluation processes only see the
upstream registry unless they intentionally enable incremental tasks.
"""

from . import smoke_tasks
from . import google_spatial_reasoning
from . import fractal_qa21
from . import fractal_qa21_calibration
from . import spatial_reasoning
from . import spatial_references
from . import widowx_layout_calibration
from . import widowx_layout_round2
from . import widowx_nearest_round2b
from . import widowx_layout_round3
from . import widowx_stack_round4
from . import widowx_stack_round5
from . import google_count_ood
from . import google_diversity
from . import google_compact_qa21
from . import google_vmva24
from . import google_vmva24_v2
from . import google_vmva24_v3
from . import google_qa21_v2
from . import google_count_ood_v2
from . import google_qa21_objects
from . import widowx_robot_frame
from . import widowx_robot_frame_diagnostic

__all__ = [
    "google_spatial_reasoning",
    "smoke_tasks",
    "spatial_reasoning",
    "spatial_references",
]
