"""Dataset adapters converting source formats into the unified schema.

Importing this package registers all adapters in ``ADAPTERS``.
"""

from .base import ADAPTERS, SYNTHETIC_MARKER, DatasetAdapter, get_adapter_class, register  # noqa: F401
from . import vqa_rad  # noqa: F401  (registration side effects)
from . import slake  # noqa: F401
from . import pmc_vqa  # noqa: F401
from . import mimic_cxr_jpg  # noqa: F401
from . import chest_imagenome  # noqa: F401
from . import rexval  # noqa: F401
from . import vindr_cxr  # noqa: F401
from . import medvh  # noqa: F401
from . import mimic_ext_mimic_cxr_vqa  # noqa: F401
