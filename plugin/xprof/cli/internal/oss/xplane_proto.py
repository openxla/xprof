"""The XSpace proto class, built from a descriptor set shipped with xprof.

The xprof wheel ships no generated xplane_pb2 module, so the class is built
at run time from the FileDescriptorSet of xplane.proto, in a private
DescriptorPool.
"""

import functools
from typing import Any

from . import descriptor_sets

# FileDescriptorSet of xplane.proto, generated at build time and shipped as
# package data next to this module.
_XPLANE_DESCRIPTOR_SET_FILENAME = "xplane_descriptor_set.pb"
_XSPACE_MESSAGE = "tensorflow.profiler.XSpace"


@functools.cache
def xspace_class() -> type[Any]:
  """Returns the XSpace message class built from a private pool.

  The descriptor set is read and the class is built only once.

  Raises:
    FileNotFoundError: If the descriptor set is missing.
  """
  return descriptor_sets.message_class(
      descriptor_sets.read_descriptor_set(
          __package__, _XPLANE_DESCRIPTOR_SET_FILENAME
      ),
      _XSPACE_MESSAGE,
  )
