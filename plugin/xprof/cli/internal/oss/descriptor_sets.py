"""Proto message classes built from descriptor sets shipped with xprof.

The xprof wheel ships some protos only as FileDescriptorSet package data, not
as generated *_pb2 modules. This module reads such a set and builds a message
class in a private DescriptorPool.
"""

import importlib.resources
from typing import Any

from google.protobuf import descriptor_pb2
from google.protobuf import descriptor_pool
from google.protobuf import message_factory


def read_descriptor_set(package: str | None, filename: str) -> bytes:
  """Reads a descriptor set shipped as package data.

  Uses importlib.resources so that it also works when the package is loaded
  from a zip archive rather than from the filesystem.

  Args:
    package: The package that holds the file, for example `__package__`. None
      raises FileNotFoundError.
    filename: The file name of the serialized FileDescriptorSet.

  Returns:
    The serialized FileDescriptorSet.

  Raises:
    FileNotFoundError: If the descriptor set is missing.
  """
  try:
    if package is None:
      raise TypeError("No package.")
    return importlib.resources.files(package).joinpath(filename).read_bytes()
  except (OSError, ModuleNotFoundError, TypeError) as e:
    raise FileNotFoundError(f"Missing {filename} in package {package}.") from e


def message_class(descriptor_set: bytes, message_name: str) -> type[Any]:
  """Returns a message class built from a descriptor set in a private pool.

  A private DescriptorPool keeps the class out of the global protobuf pool, so
  it does not conflict with another package (for example TensorFlow) that
  ships its own copy of the same protos.

  Args:
    descriptor_set: A serialized FileDescriptorSet. The files can be in any
      order.
    message_name: The full name of the message, for example `xla.HloProto`.

  Returns:
    The message class.
  """
  fds = descriptor_pb2.FileDescriptorSet.FromString(  # pyrefly: ignore[missing-attribute]
      descriptor_set
  )
  pool = descriptor_pool.DescriptorPool()
  pending = {fd.name: fd for fd in fds.file}

  def _add(name: str) -> None:
    # Add each file after its imports, independent of the order in the set.
    fd = pending.pop(name, None)
    if fd is None:
      return
    for dep in fd.dependency:
      _add(dep)
    pool.AddSerializedFile(fd.SerializeToString())

  for name in list(pending):
    _add(name)
  desc = pool.FindMessageTypeByName(message_name)
  get_message_class = getattr(message_factory, "GetMessageClass", None)
  if get_message_class is not None:  # protobuf >= 4.22
    return get_message_class(desc)
  # Older protobuf releases only provide MessageFactory.GetPrototype.
  return message_factory.MessageFactory(pool).GetPrototype(desc)  # pyrefly: ignore[missing-attribute]
