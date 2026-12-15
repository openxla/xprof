# Copyright 2026 The XProf Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Loading and saving XLoop benchmark items.

Supported formats:

===========  ========================================================
`.json`      A single `XLoopItem`, or an `XLoopItems` batch, in proto3
             JSON. Field names may be snake_case or lowerCamelCase.
`.jsonl`     One `XLoopItem` per line.
`.txtpb`     An `XLoopItems` batch (or a single `XLoopItem`) in text
             format.
`.pb`        An `XLoopItems` batch (or a single `XLoopItem`) in binary
             wire format.
===========  ========================================================

JSON and text inputs written with older names still load, with a warning: the
enum values `KERNEL_TYPE_*` and `CODE_STATUS_*`, and in JSON the per-sample
time fields with a `_sec` suffix (their values are seconds, and are converted
to microseconds).
"""

from __future__ import annotations

import collections.abc
import dataclasses
import functools
import json
import logging
import math
import os
import re
import types
from typing import Any

from google.protobuf import descriptor
from google.protobuf import descriptor_pb2
from google.protobuf import json_format
from google.protobuf import message as protobuf_message
from google.protobuf import text_format

from xprof.protobuf import xloop_item_pb2

# Conventional implementation roles, in the order they are reported.
#
# `reference` is the correctness oracle and the denominator for speedups;
# `custom` is the implementation under test; `optimized` is a known-good
# implementation used to measure how much headroom is left.
REFERENCE_ROLE = "reference"
CUSTOM_ROLE = "custom"
OPTIMIZED_ROLE = "optimized"
ROLES: tuple[str, ...] = (REFERENCE_ROLE, CUSTOM_ROLE, OPTIMIZED_ROLE)

# Fallback comparison tolerance, used when neither the item nor the
# input-generation module specifies one.
DEFAULT_ATOL = 1e-5
DEFAULT_RTOL = 1e-5

Sequence = collections.abc.Sequence

_JSON_EXTS = frozenset({".json"})
_JSONL_EXTS = frozenset({".jsonl"})
_TEXTPROTO_EXTS = frozenset({".txtpb", ".textproto", ".pbtxt"})
_BINARY_EXTS = frozenset({".pb", ".binarypb"})
# A record file holds framed records, not one wire-format message, so parsing
# it as one message gives garbage or a misleading error. A sharded or
# compressed record file has more after the record extension, e.g.
# "items.recordio-00000-of-00004" or "items.tfrecord.gz".
_RECORD_NAME = re.compile(r"\.(?:recordio|riegeli|tfrecords?)(?:$|[-@.])")
_COMPRESSED_EXTS = frozenset({".gz", ".bz2", ".xz", ".zst", ".zstd", ".lz4"})

# Older enum value names. A name with one of these prefixes maps to the name
# without it, except for the names in `_OLD_ENUM_RENAMES`.
_OLD_ENUM_PREFIXES = ("KERNEL_TYPE_", "CODE_STATUS_")
_OLD_ENUM_RENAMES = types.MappingProxyType({
    "KERNEL_TYPE_UNSPECIFIED": "UNKNOWN_TYPE",
    "CODE_STATUS_UNSPECIFIED": "UNKNOWN_STATUS",
})

# Field names that another schema for the same item uses, mapped to the names
# in this one. The binary form is the same in both.
_ALTERNATE_KEYS = types.MappingProxyType({
})

# The enum types whose values may use an older name in JSON.
_OLD_ENUM_TYPES = frozenset(
    {"xprof.xloop.CodeStatus", "xprof.xloop.KernelType"}
)

# Older time field names end with one of these suffixes. Their values are in
# seconds. The current fields, named without the suffix, are in microseconds.
_SECONDS_SUFFIXES = ("_sec", "Sec")
_SECONDS_BASE_SUFFIXES = (
    "_execution_time",
    "_execution_times",
    "ExecutionTime",
    "ExecutionTimes",
)
_US_PER_SEC = 1e6

# The tag of `XLoopItems.items`: field 1, length-delimited wire type.
_ITEMS_TAG = (1 << 3) | 2
_MAX_VARINT_BYTES = 10

# A quoted string or a comment in text format. Older names inside one are not
# replaced.
_TEXT_LITERAL = re.compile(
    r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'|#[^\n]*'
)

# An enum field set to an older value name in text format, e.g.
# `kernel_type: KERNEL_TYPE_JAX`.
_OLD_ENUM_TEXT = re.compile(
    r"\b(kernel_type|\w*status)(\s*:\s*)((?:KERNEL_TYPE|CODE_STATUS)_\w+)\b"
)

logger = logging.getLogger(__name__)


class InputError(ValueError):
  """An input file that cannot be parsed into items."""


def code_for_role(item: xloop_item_pb2.XLoopItem, role: str) -> str:
  """Returns the source code for `role`.

  Args:
    item: Item to read.
    role: One of `ROLES`.

  Returns:
    The source text, empty if the item does not define that role.

  Raises:
    KeyError: If `role` is not a known role.
  """
  _check_role(role)
  return getattr(item, f"{role}_code")


def auxiliary_modules_for_role(
    item: xloop_item_pb2.XLoopItem, role: str
) -> dict[str, str]:
  """Returns the auxiliary module sources for `role`, keyed by module name.

  Args:
    item: Item to read.
    role: One of `ROLES`.

  Returns:
    Mapping of fully qualified module name to source text.

  Raises:
    KeyError: If `role` is not a known role.
  """
  _check_role(role)
  return dict(getattr(item, f"{role}_auxiliary_modules").modules)


def present_roles(item: xloop_item_pb2.XLoopItem) -> tuple[str, ...]:
  """Returns the roles for which `item` actually carries code."""
  return tuple(r for r in ROLES if code_for_role(item, r))


def role_import_roots(item: xloop_item_pb2.XLoopItem) -> dict[str, str]:
  """Returns the import root of each role from `TorchOptions.role_import_roots`.

  Args:
    item: Item to read. Only a PyTorch item has import roots.

  Returns:
    Mapping of role name to an absolute directory path. Empty for an item of
    another kernel type.

  Raises:
    ValueError: If a key is not a role, or a path is empty or not absolute.
  """
  if item.kernel_type != xloop_item_pb2.KernelType.TORCH:
    return {}
  roots = dict(item.torch_options.role_import_roots)
  for role, path in roots.items():
    if role not in ROLES:
      raise ValueError(
          f"torch_options.role_import_roots names unknown role {role!r},"
          f" expected one of {ROLES}"
      )
    if not path or not os.path.isabs(path):
      raise ValueError(
          f"torch_options.role_import_roots[{role!r}] must be an absolute"
          f" path, got {path!r}"
      )
  return roots


def role_result(
    result: xloop_item_pb2.ExecutionResult, role: str
) -> xloop_item_pb2.RoleResult | None:
  """Returns the result of one role of a config.

  Args:
    result: The config's result.
    role: One of `ROLES`.

  Returns:
    The role's result, or None when the config has no result for the role.

  Raises:
    KeyError: If `role` is not a known role.
  """
  _check_role(role)
  field = f"{role}_role_result"
  return getattr(result, field) if result.HasField(field) else None


def tolerances(
    config: xloop_item_pb2.InputGenerationConfig,
) -> tuple[float | None, float | None]:
  """Returns `(atol, rtol)` for a config, `None` where unset.

  An unset tolerance means "defer to the input-generation module's
  `get_atol()` / `get_rtol()`". Only if those are also absent does the engine
  fall back to `DEFAULT_ATOL` / `DEFAULT_RTOL`.

  Args:
    config: Config to read.

  Returns:
    Tuple of optional absolute and relative tolerance.
  """
  atol = config.atol if config.HasField("atol") else None
  rtol = config.rtol if config.HasField("rtol") else None
  return atol, rtol


def _check_role(role: str) -> None:
  if role not in ROLES:
    raise KeyError(f"unknown role {role!r}, expected one of {ROLES}")


def _new_enum_name(old: str) -> str:
  """Returns the current name of an older enum value name."""
  if old in _OLD_ENUM_RENAMES:
    return _OLD_ENUM_RENAMES[old]
  for prefix in _OLD_ENUM_PREFIXES:
    if old.startswith(prefix):
      return old[len(prefix) :]
  return old


@functools.cache
def _reserved_names(
    message_descriptor: descriptor.Descriptor,
) -> frozenset[str]:
  """Returns the field names that a message reserves.

  The schema reserves the names of fields that another schema for the same
  item has and this one cannot carry. JSON and text that set them load
  without them.

  Args:
    message_descriptor: A message descriptor.
  """
  # The type checker sees no `DescriptorProto` in the `descriptor_pb2` module,
  # whose message classes are only made when the module is imported.
  proto = descriptor_pb2.DescriptorProto()  # pyrefly: ignore[missing-attribute]
  message_descriptor.CopyToProto(proto)
  names = frozenset(proto.reserved_name)
  return names | frozenset(_lower_camel(name) for name in names)


def _lower_camel(name: str) -> str:
  """Returns the proto3 JSON name of a snake_case field name."""
  head, *rest = name.split("_")
  return head + "".join(part[:1].upper() + part[1:] for part in rest)


@dataclasses.dataclass
class _Upgrades:
  """What the loader changed in an input, for one warning.

  Attributes:
    renamed: A description of each kind of older name that was replaced.
    dropped: Each field that the input sets and this schema does not carry, as
      `Message.field`.
  """

  renamed: set[str] = dataclasses.field(default_factory=set)
  dropped: set[str] = dataclasses.field(default_factory=set)

  def warn(self, source: str) -> None:
    """Logs one warning for each kind of change, if there was any."""
    if self.renamed:
      logger.warning(
          "%s: read older names, which a later release may reject: %s",
          source,
          ", ".join(sorted(self.renamed)),
      )
    if self.dropped:
      logger.warning(
          "%s: dropped fields of another schema that this one does not"
          " carry: %s",
          source,
          ", ".join(sorted(self.dropped)),
      )


def _json_field(
    message_descriptor: descriptor.Descriptor, key: str
) -> descriptor.FieldDescriptor | None:
  """Returns the field that a JSON key names, by proto or JSON name."""
  field = message_descriptor.fields_by_name.get(key)
  if field is not None:
    return field
  for candidate in message_descriptor.fields:
    if candidate.json_name == key:
      return candidate
  return None


def _holds_floats(field: descriptor.FieldDescriptor) -> bool:
  """Whether a field holds floating-point values, directly or as map values."""
  if _is_map(field):
    field = field.message_type.fields_by_name["value"]
  return field.cpp_type in (
      descriptor.FieldDescriptor.CPPTYPE_FLOAT,
      descriptor.FieldDescriptor.CPPTYPE_DOUBLE,
  )


def _is_map(field: descriptor.FieldDescriptor) -> bool:
  return (
      field.message_type is not None
      and field.message_type.GetOptions().map_entry
  )


def is_repeated(field: Any) -> bool:
  """Whether a protobuf field descriptor is repeated.

  Newer protobuf releases remove `FieldDescriptor.label` and offer
  `is_repeated` instead. Older ones have only `label`.

  Args:
    field: A field descriptor.

  Returns:
    True if the field is repeated.
  """
  repeated = getattr(field, "is_repeated", None)
  if repeated is not None:
    return bool(repeated)
  return field.label == field.LABEL_REPEATED


def _upgrade_json(
    value: dict[str, Any],
    message_descriptor: descriptor.Descriptor,
    upgrades: _Upgrades,
) -> dict[str, Any]:
  """Returns a JSON object with older names replaced by the current ones.

  The schema decides what is rewritten: only keys of this message, only
  values of `CodeStatus` and `KernelType` fields, and only old time fields
  that hold floats. Keys and values of maps, such as source code or user
  metadata, are never rewritten. A key that names a reserved field of
  another schema is dropped.

  Args:
    value: A decoded JSON object for `message_descriptor`.
    message_descriptor: The message type of `value`.
    upgrades: Receives what was changed.

  Returns:
    A copy of `value` that the current schema parses.
  """
  upgraded: dict[str, Any] = {}
  for key, element in value.items():
    new_key = key
    seconds = False
    field = _json_field(message_descriptor, key)
    if field is None:
      alternate = _ALTERNATE_KEYS.get(key)
      base = _seconds_time_base(key)
      base_field = _json_field(message_descriptor, base) if base else None
      if (
          alternate is not None
          and alternate in message_descriptor.fields_by_name
      ):
        new_key = alternate
        field = message_descriptor.fields_by_name[alternate]
        upgrades.renamed.add(f"field {key}")
      elif base_field is not None and _holds_floats(base_field):
        new_key = base
        field = base_field
        seconds = True
        upgrades.renamed.add(f"field {key} (seconds)")
      elif key in _reserved_names(message_descriptor):
        upgrades.dropped.add(f"{message_descriptor.name}.{key}")
        continue
    if field is not None:
      element = _upgrade_json_field(field, element, upgrades, seconds)
    upgraded[new_key] = element
  return upgraded


def _upgrade_json_field(
    field: descriptor.FieldDescriptor,
    value: Any,
    upgrades: _Upgrades,
    seconds: bool,
) -> Any:
  """Upgrades the JSON value of one field: a map, a list or a single value."""
  if _is_map(field):
    if not isinstance(value, dict):
      return value
    value_field = field.message_type.fields_by_name["value"]
    return {
        k: _upgrade_json_value(value_field, v, upgrades, seconds)
        for k, v in value.items()
    }
  if is_repeated(field) and isinstance(value, list):
    return [_upgrade_json_value(field, v, upgrades, seconds) for v in value]
  return _upgrade_json_value(field, value, upgrades, seconds)


def _upgrade_json_value(
    field: descriptor.FieldDescriptor,
    value: Any,
    upgrades: _Upgrades,
    seconds: bool,
) -> Any:
  """Upgrades one JSON value of a field."""
  if field.message_type is not None:
    if isinstance(value, dict):
      return _upgrade_json(value, field.message_type, upgrades)
    return value
  if (
      field.enum_type is not None
      and field.enum_type.full_name in _OLD_ENUM_TYPES
      and isinstance(value, str)
      and value.startswith(_OLD_ENUM_PREFIXES)
  ):
    upgrades.renamed.add(f"enum value {value}")
    return _new_enum_name(value)
  if seconds:
    return _seconds_to_us(value)
  return value


def _seconds_time_base(key: str) -> str:
  """Returns the current name of an older time field name in seconds.

  Args:
    key: A JSON key.

  Returns:
    `key` without its seconds suffix if it is an older per-sample time field,
    else an empty string.
  """
  for suffix in _SECONDS_SUFFIXES:
    if key.endswith(suffix):
      base = key[: -len(suffix)]
      if base.endswith(_SECONDS_BASE_SUFFIXES):
        return base
  return ""


def _seconds_to_us(value: Any) -> Any:
  """Converts a time in seconds to microseconds.

  Args:
    value: A JSON number, or a number as a string, as proto3 JSON allows. The
      strings "NaN", "Infinity" and "-Infinity" stay as they are.

  Returns:
    The time in microseconds, or `value` unchanged if it is not a number.
  """
  if isinstance(value, bool):
    return value
  if isinstance(value, (int, float)):
    return value * _US_PER_SEC
  if isinstance(value, str):
    try:
      number = float(value)
    except ValueError:
      return value
    if math.isfinite(number):
      return number * _US_PER_SEC
  return value


def _item_from_json_obj(
    raw: Any, source: str
) -> list[xloop_item_pb2.XLoopItem]:
  """Parses a decoded JSON value as either a batch or a single item.

  An object with an `items` key is a batch, because a single item has no such
  field. Any other object is a single item.

  Args:
    raw: The decoded JSON value.
    source: Where it came from, for messages.

  Returns:
    The items.

  Raises:
    InputError: If `raw` does not parse.
  """
  if not isinstance(raw, dict):
    raise InputError(
        f"{source}: expected a JSON object, got {type(raw).__name__}"
    )
  is_batch = "items" in raw
  message_class = (
      xloop_item_pb2.XLoopItems if is_batch else xloop_item_pb2.XLoopItem
  )
  upgrades = _Upgrades()
  raw = _upgrade_json(raw, message_class.DESCRIPTOR, upgrades)
  upgrades.warn(source)
  try:
    parsed = json_format.ParseDict(raw, message_class())
  except json_format.ParseError as e:
    raise InputError(f"{source}: {e}") from e
  if isinstance(parsed, xloop_item_pb2.XLoopItems):
    return list(parsed.items)
  return [parsed]


def _load_json(path: str) -> list[xloop_item_pb2.XLoopItem]:
  with open(path, "rt", encoding="utf-8") as f:
    try:
      raw = json.load(f)
    except json.JSONDecodeError as e:
      raise InputError(f"{path}: not valid JSON: {e}") from e
  return _item_from_json_obj(raw, path)


def _load_jsonl(path: str) -> list[xloop_item_pb2.XLoopItem]:
  """Loads one or more XLoopItems from a JSON Lines file."""
  items: list[xloop_item_pb2.XLoopItem] = []
  with open(path, "rt", encoding="utf-8") as f:
    for lineno, line in enumerate(f, start=1):
      line = line.strip()
      if not line:
        continue
      try:
        raw = json.loads(line)
      except json.JSONDecodeError as e:
        raise InputError(f"{path}:{lineno}: not valid JSON: {e}") from e
      items.extend(_item_from_json_obj(raw, f"{path}:{lineno}"))
  return items


def _upgrade_text(text: str, upgrades: _Upgrades) -> str:
  """Returns text-format `text` with older names replaced by current ones.

  Quoted strings and comments are left alone, so source code that happens to
  hold an older name is not changed.

  Args:
    text: The text-format input.
    upgrades: Receives what was changed.
  """
  parts: list[str] = []
  position = 0
  for literal in _TEXT_LITERAL.finditer(text):
    parts.append(
        _upgrade_text_outside_literals(
            text[position : literal.start()], upgrades
        )
    )
    parts.append(literal.group(0))
    position = literal.end()
  parts.append(_upgrade_text_outside_literals(text[position:], upgrades))
  return "".join(parts)


def _upgrade_text_outside_literals(text: str, upgrades: _Upgrades) -> str:
  """Replaces older names in text that holds no quoted string or comment."""
  for match in _OLD_ENUM_TEXT.finditer(text):
    upgrades.renamed.add(match.group(3))
  text = _OLD_ENUM_TEXT.sub(
      lambda m: m.group(1) + m.group(2) + _new_enum_name(m.group(3)), text
  )
  for old, new in _ALTERNATE_KEYS.items():
    pattern = re.compile(rf"\b{old}(?=\s*[:{{<])")
    if "_" in old and pattern.search(text):
      upgrades.renamed.add(old)
      text = pattern.sub(new, text)
  return text


def _raise_at_end(tokenizer: Any, expected: str) -> None:
  """Fails a token loop that reached the end of the input before `expected`.

  At the end of the input, the tokenizer's `NextToken` and `TryConsume` do
  nothing, so a loop that waits for a closing token would never end.

  Args:
    tokenizer: A `text_format.Tokenizer`.
    expected: The closing token that the loop waits for.

  Raises:
    text_format.ParseError: If the tokenizer is at the end of the input.
  """
  if tokenizer.AtEnd():
    raise text_format.ParseError(
        f"expected {expected!r} before the end of input"
    )


def _walk_text_message(
    tokenizer: Any,
    message_descriptor: descriptor.Descriptor | None,
    unknown: set[str],
    upgrades: _Upgrades,
    end: str = "",
) -> None:
  """Reads the fields of one text-format message, and checks their names.

  Args:
    tokenizer: A `text_format.Tokenizer` at the first field of the message.
    message_descriptor: The message type, or None to skip the message.
    unknown: Receives each field name that the message does not define and does
      not reserve, as `Message.field`.
    upgrades: Receives each reserved field name that the message sets.
    end: The token that closes the message, or "" at the top level.

  Raises:
    text_format.ParseError: If the text is not valid text format.
  """
  while not tokenizer.AtEnd():
    if end and tokenizer.TryConsume(end):
      return
    field = None
    if tokenizer.TryConsume("["):
      # An extension or a type URL. Its value is skipped.
      while not tokenizer.TryConsume("]"):
        _raise_at_end(tokenizer, "]")
        tokenizer.NextToken()
    else:
      name = tokenizer.ConsumeIdentifierOrNumber()
      if message_descriptor is not None:
        field = message_descriptor.fields_by_name.get(name)
        if field is None:
          where = f"{message_descriptor.name}.{name}"
          if name in _reserved_names(message_descriptor):
            upgrades.dropped.add(where)
          else:
            unknown.add(where)
    tokenizer.TryConsume(":")
    nested = field.message_type if field is not None else None
    _walk_text_value(tokenizer, nested, unknown, upgrades)
    if not tokenizer.TryConsume(","):
      tokenizer.TryConsume(";")
  if end:
    raise text_format.ParseError(f"expected {end!r} before the end of input")


def _walk_text_value(
    tokenizer: Any,
    message_descriptor: descriptor.Descriptor | None,
    unknown: set[str],
    upgrades: _Upgrades,
) -> None:
  """Reads one text-format value: a list, a message or a scalar."""
  if tokenizer.TryConsume("["):
    while not tokenizer.TryConsume("]"):
      _raise_at_end(tokenizer, "]")
      _walk_text_value(tokenizer, message_descriptor, unknown, upgrades)
      tokenizer.TryConsume(",")
    return
  for start, end in (("{", "}"), ("<", ">")):
    if tokenizer.TryConsume(start):
      _walk_text_message(tokenizer, message_descriptor, unknown, upgrades, end)
      return
  tokenizer.TryConsume("-")
  if tokenizer.token[:1] in ("'", '"'):
    # Adjacent strings are one value.
    while tokenizer.token[:1] in ("'", '"'):
      tokenizer.NextToken()
  else:
    tokenizer.NextToken()


def _load_textproto(path: str) -> list[xloop_item_pb2.XLoopItem]:
  """Loads an XLoopItem or XLoopItems batch from a textproto file.

  A file whose first field is `items` is a batch. Any other file is one item.
  Fields that another schema for the same item sets, and that this schema
  reserves, are dropped with a warning. Any other unknown field fails the
  load.

  Args:
    path: The file.

  Returns:
    The items.

  Raises:
    InputError: If the file does not parse.
  """
  with open(path, "rt", encoding="utf-8") as f:
    upgrades = _Upgrades()
    text = _upgrade_text(f.read(), upgrades)
  lines = text.splitlines()
  first = text_format.Tokenizer(lines)
  is_batch = first.AtEnd() or first.token == "items"
  message = (
      xloop_item_pb2.XLoopItems() if is_batch else xloop_item_pb2.XLoopItem()
  )
  unknown: set[str] = set()
  try:
    _walk_text_message(
        text_format.Tokenizer(lines), message.DESCRIPTOR, unknown, upgrades
    )
  except text_format.ParseError:
    # The parse below reports the error with its position.
    pass
  if unknown:
    raise InputError(
        f"{path}: not a valid {message.DESCRIPTOR.name} text proto: unknown"
        f" fields {', '.join(sorted(unknown))}"
    )
  upgrades.warn(path)
  try:
    text_format.Parse(text, message, allow_unknown_field=bool(upgrades.dropped))
  except text_format.ParseError as e:
    raise InputError(
        f"{path}: not a valid {message.DESCRIPTOR.name} text proto: {e}"
    ) from e
  if isinstance(message, xloop_item_pb2.XLoopItems):
    return list(message.items)
  return [message]


def _read_varint(data: bytes, position: int) -> tuple[int | None, int]:
  """Reads a base-128 varint.

  Args:
    data: Wire-format bytes.
    position: Offset of the varint.

  Returns:
    The value and the offset after it. The value is None if `data` ends
    inside the varint or the varint is too long.
  """
  value = 0
  for shift in range(0, 7 * _MAX_VARINT_BYTES, 7):
    if position >= len(data):
      return None, position
    byte = data[position]
    position += 1
    value |= (byte & 0x7F) << shift
    if not byte & 0x80:
      return value, position
  return None, position


def _has_batch_shape(data: bytes) -> bool:
  """Whether `data` holds an `XLoopItems` batch rather than one item.

  `XLoopItems.items` and `XLoopItem.id` are both field 1 with the
  length-delimited wire type. A batch has no other top-level field, and an
  item with more than an id does. An item with only an id is told apart from
  a batch of one item by its payload: an id is printable text, and a
  serialized item is not, because its tags and lengths are control bytes.

  Args:
    data: Wire-format bytes.

  Returns:
    True if every top-level field of `data` is field 1 with the
    length-delimited wire type, and the payloads parse as items and are not
    one printable string.
  """
  payloads: list[bytes] = []
  position = 0
  while position < len(data):
    tag, position = _read_varint(data, position)
    if tag != _ITEMS_TAG:
      return False
    length, position = _read_varint(data, position)
    if length is None or position + length > len(data):
      return False
    payloads.append(data[position : position + length])
    position += length
  if not payloads:
    return False
  if len(payloads) == 1 and _is_printable_text(payloads[0]):
    return False
  for payload in payloads:
    try:
      xloop_item_pb2.XLoopItem.FromString(payload)
    except Exception:  # pylint: disable=broad-exception-caught
      # The protobuf runtimes raise different types; any failure means "not
      # an item".
      return False
  return True


def _is_printable_text(payload: bytes) -> bool:
  """Whether `payload` is UTF-8 text without control characters."""
  try:
    return payload.decode("utf-8").isprintable()
  except UnicodeDecodeError:
    return False


def _load_binary(path: str) -> list[xloop_item_pb2.XLoopItem]:
  """Loads an XLoopItem or XLoopItems batch from a binary proto file.

  An empty file is an empty batch.

  Args:
    path: The file.

  Returns:
    The items.

  Raises:
    InputError: If the file does not parse.
  """
  with open(path, "rb") as f:
    data = f.read()
  if not data:
    return []
  try:
    if _has_batch_shape(data):
      return list(xloop_item_pb2.XLoopItems.FromString(data).items)
    return [xloop_item_pb2.XLoopItem.FromString(data)]
  # The pure-Python protobuf runtime raises UnicodeDecodeError for a string
  # field with bad UTF-8; the C runtimes raise DecodeError.
  except (protobuf_message.DecodeError, UnicodeDecodeError) as e:
    raise InputError(f"{path}: not a valid XLoopItem(s) wire proto: {e}") from e


def _check_supported(path: str) -> str:
  """Returns the lowercase extension of `path` if the engine can read it.

  Args:
    path: An input or output path.

  Raises:
    InputError: If `path` names a record file, sharded or not, or a
      compressed file.
  """
  name = os.path.basename(path).lower()
  ext = os.path.splitext(name)[1]
  if _RECORD_NAME.search(name):
    raise InputError(
        f"{path}: record files are not supported. Write the items as one"
        " XLoopItems message to a .pb file, or as .jsonl."
    )
  if ext in _COMPRESSED_EXTS:
    raise InputError(
        f"{path}: compressed files are not supported. Decompress it first."
    )
  return ext


def load_input_items(input_path: str) -> list[xloop_item_pb2.XLoopItem]:
  """Loads benchmark items from a file.

  Args:
    input_path: Path to a `.json`, `.jsonl`, `.txtpb` or `.pb` file. The format
      is chosen by extension; unrecognized extensions are tried as JSON and then
      as binary.

  Returns:
    The items in file order. May be empty if the file holds an empty batch.

  Raises:
    InputError: If the file is missing, is a record or compressed file, or
      cannot be parsed.
  """
  if not os.path.exists(input_path):
    raise InputError(f"no such input file: {input_path}")

  ext = _check_supported(input_path)
  if ext in _JSONL_EXTS:
    return _load_jsonl(input_path)
  if ext in _TEXTPROTO_EXTS:
    return _load_textproto(input_path)
  if ext in _BINARY_EXTS:
    return _load_binary(input_path)
  if ext in _JSON_EXTS:
    return _load_json(input_path)

  try:
    return _load_json(input_path)
  except (InputError, UnicodeDecodeError):
    return _load_binary(input_path)


def save_output_items(
    items: Sequence[xloop_item_pb2.XLoopItem], output_path: str
) -> None:
  """Writes items to a file, choosing the format by extension.

  Args:
    items: Items to write.
    output_path: Destination. Parent directories are created once the extension
      is known to be supported.

  Raises:
    InputError: If the extension is not a supported output format.
    OSError: If `output_path` is a symlink.
  """
  ext = _check_supported(output_path)
  if ext not in _JSONL_EXTS | _TEXTPROTO_EXTS | _BINARY_EXTS | _JSON_EXTS:
    raise InputError(
        f"unsupported output extension {ext!r} for {output_path}; expected one"
        " of .json, .jsonl, .txtpb, .pb"
    )
  parent = os.path.dirname(output_path)
  if parent:
    os.makedirs(parent, exist_ok=True)

  batch = xloop_item_pb2.XLoopItems(items=items)
  if ext in _BINARY_EXTS:
    with _open_no_follow(output_path, "wb") as f:
      f.write(batch.SerializeToString())
    return
  with _open_no_follow(output_path, "wt") as f:
    if ext in _JSONL_EXTS:
      for item in items:
        f.write(_to_json(item, indent=None) + "\n")
    elif ext in _TEXTPROTO_EXTS:
      f.write(text_format.MessageToString(batch))
    elif items:
      f.write(_to_json(batch, indent=2))
    else:
      # An empty batch prints as "{}", which reads back as one empty item.
      f.write(json.dumps({"items": []}, indent=2))


def _open_no_follow(path: str, mode: str) -> Any:
  """Opens `path` for writing, and refuses a symlink in its place.

  The engine's other writers refuse symlinks the same way, so that a link left
  in the output directory cannot make the engine overwrite another file.

  Args:
    path: The file to create or truncate.
    mode: "wb" or "wt". Text is UTF-8.

  Returns:
    The open file.

  Raises:
    OSError: If `path` is a symlink, or cannot be opened.
  """
  flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_CLOEXEC
  flags |= getattr(os, "O_NOFOLLOW", 0)
  fd = os.open(path, flags, 0o644)
  if mode == "wb":
    return os.fdopen(fd, mode)
  return os.fdopen(fd, mode, encoding="utf-8")


def _to_json(message: Any, *, indent: int | None) -> str:
  """Serializes a proto to JSON with snake_case field names.

  Snake_case matches the `.proto` field names, so hand-written and generated
  JSON look the same. Only arguments that every supported protobuf release
  accepts are passed: the keyword that prints fields without presence has
  another name before protobuf 5.26, and its default is what is needed here.

  Args:
    message: Proto message.
    indent: Indentation, or None for a single line.

  Returns:
    The JSON document.
  """
  return json_format.MessageToJson(
      message, indent=indent, preserving_proto_field_name=True
  )


def to_json(item: xloop_item_pb2.XLoopItem, *, indent: int | None = 2) -> str:
  """Serializes one item to proto3 JSON with snake_case field names."""
  return _to_json(item, indent=indent)


def mesh_device_count(mesh_spec: xloop_item_pb2.MeshSpec | None) -> int:
  """Returns the product of the axis sizes of a `MeshSpec`, or 1 if unset.

  The parent reads the mesh from the item proto, without running item code.
  An axis whose size is unset or 0 counts as one device, as the mesh that
  the worker builds has it.

  Args:
    mesh_spec: The `InputGenerationConfig.mesh` message, or None.

  Returns:
    The number of devices that the mesh uses, over all hosts and slices. At
    least 1.
  """
  if mesh_spec is None:
    return 1
  return math.prod(max(axis.size, 1) for axis in mesh_spec.axes)
