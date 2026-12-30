"""DCP codec catalogue.

The codec implementations are split into two internal subpackages for
maintainability; every public class is re-exported here under the same
``dcp.entities.codes`` path used by DCP-Java.
"""

from dcp.entities.codes.dictionary import *  # noqa: F403
from dcp.entities.codes.statistical import *  # noqa: F403
