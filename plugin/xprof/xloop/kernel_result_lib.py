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
"""Requests, scoring policies and `KernelResult` files of the XLoop Engine.

A grader hands the engine one `XLoopRequest`: a pinned item file
(`item.xloop.json`, without candidate code), a candidate source file and an
optional `ScoringPolicy`, each named by URI and SHA-256. The engine runs the
item and writes one `KernelResult`: the request as received, the item with
its results, who is to blame for a failure, the integrity findings, and the
SHA-256 of every file it read.

Every file format here is proto3 JSON with sorted keys and field names as in
the `.proto` file, so that the same bytes give the same SHA-256 everywhere.
"""

from __future__ import annotations

import collections.abc
import contextlib
import dataclasses
import hashlib
import importlib
import json
import logging
import math
import os
import re
import tempfile
import types
from typing import Any
import urllib.parse

from google.protobuf import json_format
from google.protobuf import text_format

from xprof.protobuf import xloop_item_pb2
from xprof.xloop import input_utils
from xprof.xloop import summarize_results_lib

_Mapping = collections.abc.Mapping
_Sequence = collections.abc.Sequence

logger = logging.getLogger(__name__)

KERNEL_RESULT_SCHEMA = "kernel_result.v1"
REQUEST_SCHEMA = "xloop_request.v1"
KERNEL_RESULT_FILENAME = "kernel_result.json"
ITEM_FILE_SUFFIX = ".xloop.json"

# Default sample bounds of a policy that sets none (contract section 5).
DEFAULT_MIN_PAIRS = 10
DEFAULT_MAX_PAIRS = 100
DEFAULT_WARMUPS_PER_BLOCK = 2
# Fewer warmups per block than this leave the first timed sample of a block
# on a cold device.
MIN_WARMUPS_PER_BLOCK = 2

# A timeout is the candidate's fault only when the reference role, run under
# the same budget, needed at most this fraction of it.
REFERENCE_FRACTION_FOR_CANDIDATE_TIMEOUT = 0.25
# Longest integrity finding kept, in characters.
_MAX_FINDING_CHARS = 300

_Blame = xloop_item_pb2.KernelResult.Blame
BLAME_NONE = xloop_item_pb2.KernelResult.BLAME_NONE
BLAME_CANDIDATE = xloop_item_pb2.KernelResult.BLAME_CANDIDATE
BLAME_INFRA = xloop_item_pb2.KernelResult.BLAME_INFRA

_REPORT_ONLY = xloop_item_pb2.ConfigSelector.ROLE_REPORT_ONLY

# Item fields that hold results, or that describe the candidate. An
# `item.xloop.json` holds none of them.
_RESULT_AND_CANDIDATE_FIELDS = (
    "custom_code",
    "custom_auxiliary_modules",
    "custom_model_identifier",
    "model_server",
    "model_inference",
    "critique_inference",
    "critique_report",
    "execution_results",
    "execution_report",
    "execution_status",
    "reference_execution_times",
    "custom_execution_times",
    "optimized_execution_times",
    "reference_trace_matched_execution_times",
    "custom_trace_matched_execution_times",
    "optimized_trace_matched_execution_times",
    "custom_outputs_match_reference",
    "reference_code_status",
    "custom_code_status",
    "input_generation_code_status",
    "optimized_code_status",
    "reference_compile_error_message",
    "custom_compile_error_message",
    "optimized_compile_error_message",
    "input_generation_compile_error_message",
)

# Words in an error message that point at the host, not at the candidate.
# They are matched as whole words, and only in the first line of an error that
# names no role: that line is the harness's own text. After a `<role> block
# <n>: ` prefix comes the child's error text, which the candidate can write.
_INFRA_MARKERS = (
    "lease",
    "chip broker",
    "no chip",
    "busy",
    "backend",
    "sandbox",
    "unable to initialize",
    "failed to connect",
    "deadline exceeded",
    "unavailable",
    "no space left",
    "out of disk",
    "errno",
    "killed by signal",
    "the trace cannot be read",
    "host inputs",
    # An unsafe compile cache root of the host (see the worker's
    # `_tier2_root_problem`).
    "compile cache root",
)
_INFRA_PATTERN = re.compile(
    r"\b(?:" + "|".join(re.escape(m) for m in _INFRA_MARKERS) + r")\b",
    re.IGNORECASE,
)
# The prefix that an adaptive sample round adds to its error message. The
# number is the index of the round's `round_<n>` directory.
_ROUND_PREFIX = re.compile(r"round \d+: ")
# Roles whose code the grader trusts. A failure there is not the candidate's.
_TRUSTED_ROLES = (input_utils.REFERENCE_ROLE, input_utils.OPTIMIZED_ROLE)
# The finding, and the blame reason, for a baseline whose oracle error is NaN
# or infinite.
REFERENCE_GOLDEN_ERROR_NONFINITE = "reference_golden_error_nonfinite"


def candidate_role_results(
    result: xloop_item_pb2.ExecutionResult,
) -> list[tuple[str, xloop_item_pb2.RoleResult]]:
  """Returns the candidate roles that have a result, as (role, result) pairs.

  Args:
    result: The config's result.
  """
  roles = []
  for role in (input_utils.CUSTOM_ROLE, input_utils.OPTIMIZED_ROLE):
    role_result = input_utils.role_result(result, role)
    if role_result is not None:
      roles.append((role, role_result))
  return roles


class RequestError(ValueError):
  """A request, or a file it names, that cannot be used."""


@dataclasses.dataclass(frozen=True)
class SamplePlan:
  """How many paired samples a run takes, from a policy's sample bounds.

  Attributes:
    min_pairs: Paired samples of the first round.
    max_pairs: The run adds rounds until it has at least this many pairs.
    warmups_per_block: Warmup samples before each later block of a role.
    ci_target: Stop adding rounds once the relative half-width of the 95%
      interval on the median paired ratio is below this. None uses the noise
      band of the samples.
  """

  min_pairs: int
  max_pairs: int
  warmups_per_block: int
  ci_target: float | None


@dataclasses.dataclass(frozen=True)
class LoadedRequest:
  """A request with the files it names, read and checked.

  Attributes:
    request: The request as received.
    item: The pinned item with the candidate code set, and only the selected
      configs.
    item_sha256: SHA-256 of the item file bytes.
    candidate_sha256: SHA-256 of the candidate file bytes, or "".
    policy: The scoring policy, or None for the neutral default.
    policy_sha256: SHA-256 of the policy file bytes, or "".
    item_dir: The directory of the item file, for relative baseline URIs.
    request_dir: The directory of the request file. Relative URIs in the request
      are relative to it.
  """

  request: xloop_item_pb2.XLoopRequest
  item: xloop_item_pb2.XLoopItem
  item_sha256: str
  candidate_sha256: str
  policy: xloop_item_pb2.ScoringPolicy | None
  policy_sha256: str
  item_dir: str
  request_dir: str = ""


def sha256_hex(data: bytes) -> str:
  """Returns the hex SHA-256 of `data`."""
  return hashlib.sha256(data).hexdigest()


def message_json(message: Any) -> str:
  """Returns a message as proto3 JSON with sorted keys and proto field names.

  Args:
    message: A proto message.

  Returns:
    The JSON text, ending with a newline.
  """
  return (
      json_format.MessageToJson(
          message,
          preserving_proto_field_name=True,
          sort_keys=True,
          indent=2,
      )
      + "\n"
  )


def local_path(uri: str, base_dir: str = "") -> str:
  """Turns a local path or `file://` URI into a path.

  Args:
    uri: A path or a `file://` URI.
    base_dir: The directory that a relative path is relative to. Empty means the
      working directory.

  Returns:
    The path.

  Raises:
    RequestError: If the URI has another scheme. This build reads local
      files only; a service fetches remote objects before it calls the engine.
  """
  parsed = urllib.parse.urlparse(uri)
  if parsed.scheme == "file":
    if parsed.netloc not in ("", "localhost"):
      raise RequestError(f"file URI with a host is not supported: {uri!r}")
    return urllib.parse.unquote(parsed.path)
  if parsed.scheme:
    raise RequestError(
        f"only local paths and file:// URIs are supported, got {uri!r}"
    )
  if base_dir and not os.path.isabs(uri):
    return os.path.join(base_dir, uri)
  return uri


def read_pinned(
    uri: str, expected_sha256: str, what: str, base_dir: str = ""
) -> tuple[bytes, str, str]:
  """Reads a file named by URI and checks its SHA-256.

  Args:
    uri: A path or a `file://` URI.
    expected_sha256: The SHA-256 the bytes must have. Empty skips the check.
    what: The file's name in error messages, e.g. "item".
    base_dir: The directory that a relative path is relative to.

  Returns:
    The bytes, their SHA-256 and the path read.

  Raises:
    RequestError: If the file cannot be read or its SHA-256 differs.
  """
  path = local_path(uri, base_dir)
  try:
    with open(path, "rb") as f:
      data = f.read()
  except OSError as e:
    raise RequestError(f"cannot read the {what} file {uri!r}: {e}") from e
  digest = sha256_hex(data)
  if expected_sha256 and expected_sha256.lower() != digest:
    raise RequestError(
        f"the {what} file {uri!r} has SHA-256 {digest}, the request expects"
        f" {expected_sha256}"
    )
  return data, digest, path


def parse_request(data: bytes) -> xloop_item_pb2.XLoopRequest:
  """Parses an `XLoopRequest` from proto3 JSON. Unknown fields are refused.

  Args:
    data: The JSON bytes.

  Returns:
    The request.

  Raises:
    RequestError: If the JSON is not a valid request.
  """
  request = xloop_item_pb2.XLoopRequest()
  try:
    json_format.Parse(data.decode("utf-8"), request)
  except (json_format.ParseError, UnicodeDecodeError) as e:
    raise RequestError(f"not a valid XLoopRequest: {e}") from e
  if request.HasField("schema") and request.schema != REQUEST_SCHEMA:
    raise RequestError(
        f"request schema {request.schema!r} is not {REQUEST_SCHEMA!r}"
    )
  return request


def parse_policy(data: bytes) -> xloop_item_pb2.ScoringPolicy:
  """Parses a `ScoringPolicy` textproto.

  Args:
    data: The textproto bytes.

  Returns:
    The policy.

  Raises:
    RequestError: If the text is not a valid policy.
  """
  policy = xloop_item_pb2.ScoringPolicy()
  try:
    text_format.Parse(data.decode("utf-8"), policy)
  except (text_format.ParseError, UnicodeDecodeError) as e:
    raise RequestError(f"not a valid ScoringPolicy: {e}") from e
  # The scoring library owns the policy rules. Checking them here refuses a
  # bad policy before any chip time is spent on the run.
  try:
    scoring = _scoring_module()
  except ImportError as e:
    raise RequestError(
        f"cannot load the scoring library to check the policy: {e}"
    ) from e
  if scoring is not None:
    try:
      scoring.check_policy(policy)
    except ValueError as e:
      raise RequestError(f"not a valid ScoringPolicy: {e}") from e
  return policy


def parse_item_file(data: bytes) -> xloop_item_pb2.XLoopItem:
  """Parses an `item.xloop.json`. Unknown fields are refused.

  Args:
    data: The JSON bytes.

  Returns:
    The item.

  Raises:
    RequestError: If the JSON is not a valid item, or holds candidate code or
      results.
  """
  item = xloop_item_pb2.XLoopItem()
  try:
    json_format.Parse(data.decode("utf-8"), item)
  except (json_format.ParseError, UnicodeDecodeError) as e:
    raise RequestError(f"not a valid item.xloop.json: {e}") from e
  present = [
      field.name
      for field, _ in item.ListFields()
      if field.name in _RESULT_AND_CANDIDATE_FIELDS
  ]
  if present:
    raise RequestError(
        "a pinned item must hold no candidate code and no results, but it"
        f" sets {sorted(present)}"
    )
  return item


def pinned_item(item: xloop_item_pb2.XLoopItem) -> xloop_item_pb2.XLoopItem:
  """Returns a copy of `item` without candidate code and results.

  Args:
    item: The item.

  Returns:
    What `item.xloop.json` holds.
  """
  out = xloop_item_pb2.XLoopItem()
  out.CopyFrom(item)
  for name in _RESULT_AND_CANDIDATE_FIELDS:
    out.ClearField(name)
  return out


def item_file_bytes(item: xloop_item_pb2.XLoopItem) -> bytes:
  """Returns the canonical `item.xloop.json` bytes of an item.

  Args:
    item: The item. Candidate code and results are left out.

  Returns:
    The UTF-8 bytes. Their SHA-256 pins the item.
  """
  return message_json(pinned_item(item)).encode("utf-8")


def _select_configs(
    item: xloop_item_pb2.XLoopItem,
    selectors: _Sequence[xloop_item_pb2.ConfigSelector],
) -> None:
  """Keeps only the configs that the request names, in place.

  Args:
    item: The item.
    selectors: The request's config selectors. Empty keeps every config.

  Raises:
    RequestError: If a selector names no config of the item, or names one
      twice.
  """
  if not selectors:
    return
  names = [selector.name for selector in selectors]
  duplicates = sorted({name for name in names if names.count(name) > 1})
  if duplicates:
    raise RequestError(f"the request names configs twice: {duplicates}")
  unknown = sorted(set(names) - set(item.input_generation_configs))
  if unknown:
    raise RequestError(
        f"the request names configs the item does not have: {unknown}; the"
        f" item has {sorted(item.input_generation_configs)}"
    )
  for name in list(item.input_generation_configs):
    if name not in names:
      del item.input_generation_configs[name]


def load_request(
    request_path: str, policy_override_path: str = ""
) -> LoadedRequest:
  """Reads a request and every file it names, and checks their SHA-256.

  A relative `item_uri`, `candidate_uri` or `policy_uri` is relative to the
  directory of the request file, so that a request and its files can move
  together. A relative `baseline_uri` in the item is relative to the item
  file's directory.

  Args:
    request_path: The `XLoopRequest` proto3 JSON file.
    policy_override_path: A `ScoringPolicy` textproto that replaces the
      request's policy, for local testing. Empty uses the request's.

  Returns:
    The checked request.

  Raises:
    RequestError: If the request or a file it names cannot be used.
  """
  try:
    with open(request_path, "rb") as f:
      request = parse_request(f.read())
  except OSError as e:
    raise RequestError(f"cannot read the request {request_path!r}: {e}") from e
  if request.purpose == xloop_item_pb2.XLoopRequest.PURPOSE_CAPTURE:
    raise RequestError(
        "a CAPTURE request makes a baseline record on the baseline's platform;"
        " `xloop run --request` grades only"
    )
  if not request.item_uri:
    raise RequestError("the request has no item_uri")
  request_dir = os.path.dirname(os.path.abspath(request_path))
  item_data, item_sha256, item_path = read_pinned(
      request.item_uri, request.item_sha256, "item", request_dir
  )
  item = parse_item_file(item_data)
  candidate_sha256 = ""
  if request.candidate_uri:
    candidate, candidate_sha256, _ = read_pinned(
        request.candidate_uri,
        request.candidate_sha256,
        "candidate",
        request_dir,
    )
    try:
      item.custom_code = candidate.decode("utf-8")
    except UnicodeDecodeError as e:
      raise RequestError(f"the candidate file is not UTF-8: {e}") from e
  elif request.purpose == xloop_item_pb2.XLoopRequest.PURPOSE_GRADE:
    raise RequestError("a GRADE request needs a candidate_uri")
  _select_configs(item, request.configs)
  policy = None
  policy_sha256 = ""
  if policy_override_path:
    data, policy_sha256, _ = read_pinned(policy_override_path, "", "policy")
    policy = parse_policy(data)
  elif request.policy_uri:
    data, policy_sha256, _ = read_pinned(
        request.policy_uri, request.policy_sha256, "policy", request_dir
    )
    policy = parse_policy(data)
  return LoadedRequest(
      request=request,
      item=item,
      item_sha256=item_sha256,
      candidate_sha256=candidate_sha256,
      policy=policy,
      policy_sha256=policy_sha256,
      item_dir=os.path.dirname(os.path.abspath(item_path)),
      request_dir=request_dir,
  )


def load_policy_file(path: str) -> tuple[xloop_item_pb2.ScoringPolicy, str]:
  """Reads a `ScoringPolicy` textproto and its SHA-256.

  Args:
    path: The file.

  Returns:
    The policy and the SHA-256 of its bytes.

  Raises:
    RequestError: If the file cannot be read or parsed.
  """
  data, digest, _ = read_pinned(path, "", "policy")
  return parse_policy(data), digest


def sample_plan(
    policy: xloop_item_pb2.ScoringPolicy | None,
) -> SamplePlan | None:
  """Returns the sample bounds of a policy.

  Args:
    policy: The policy, or None.

  Returns:
    The plan, or None when there is no policy: the run then takes the
    engine's sample counts unchanged.

  Raises:
    RequestError: If the bounds are not consistent.
  """
  if policy is None:
    return None
  bounds = policy.samples
  min_pairs = (
      bounds.min_pairs if bounds.HasField("min_pairs") else DEFAULT_MIN_PAIRS
  )
  max_pairs = (
      bounds.max_pairs
      if bounds.HasField("max_pairs")
      else max(DEFAULT_MAX_PAIRS, min_pairs)
  )
  warmups = (
      bounds.warmups_per_block
      if bounds.HasField("warmups_per_block")
      else DEFAULT_WARMUPS_PER_BLOCK
  )
  ci_target = bounds.ci_target if bounds.HasField("ci_target") else None
  if min_pairs < 1:
    raise RequestError(f"samples.min_pairs must be positive, got {min_pairs}")
  if max_pairs < min_pairs:
    raise RequestError(
        f"samples.max_pairs ({max_pairs}) is below samples.min_pairs"
        f" ({min_pairs})"
    )
  if ci_target is not None and not (math.isfinite(ci_target) and ci_target > 0):
    raise RequestError(
        f"samples.ci_target must be a positive number, got {ci_target}"
    )
  return SamplePlan(
      min_pairs=min_pairs,
      max_pairs=max_pairs,
      warmups_per_block=max(MIN_WARMUPS_PER_BLOCK, warmups),
      ci_target=ci_target,
  )


def policy_timeout_sec(
    policy: xloop_item_pb2.ScoringPolicy | None,
) -> float | None:
  """Returns the policy's task timeout in seconds, or None if it sets none."""
  if policy is None or not policy.failure.HasField("timeout_s"):
    return None
  timeout = policy.failure.timeout_s
  if not (math.isfinite(timeout) and timeout > 0):
    raise RequestError(
        f"failure.timeout_s must be a positive number, got {timeout}"
    )
  return timeout


def cross_normalization(policy: xloop_item_pb2.ScoringPolicy | None) -> str:
  """Returns the policy's cross-platform normalization name, e.g. "PER_CHIP".

  Args:
    policy: The policy, or None.

  Returns:
    "NONE", "PER_CHIP" or "PER_DOLLAR"; "NONE" when unset.
  """
  if policy is None:
    return "NONE"
  value = policy.cross_normalization
  if isinstance(value, int):
    value = xloop_item_pb2.CrossNormalization.Name(value)
  name = str(value).upper().removeprefix("CROSS_NORMALIZATION_")
  return "NONE" if name in ("", "UNSPECIFIED") else name


def roles_for_policy(policy: xloop_item_pb2.ScoringPolicy | None) -> str:
  """Returns the roles a request runs when the caller names none.

  Args:
    policy: The scoring policy, or None for the neutral default.

  Returns:
    Comma-separated roles: the reference and the candidate for the REFERENCE
    basis (the default), also the optimized role for OPTIMIZED, and the
    candidate alone for BASELINE_RECORD, whose basis is the baseline record.
  """
  if policy is None:
    basis = xloop_item_pb2.ScoringPolicy.BASIS_REFERENCE
  else:
    basis = policy.basis
  if basis == xloop_item_pb2.ScoringPolicy.BASIS_OPTIMIZED:
    roles = input_utils.ROLES
  elif basis == xloop_item_pb2.ScoringPolicy.BASIS_BASELINE_RECORD:
    roles = (input_utils.CUSTOM_ROLE,)
  else:
    roles = (input_utils.REFERENCE_ROLE, input_utils.CUSTOM_ROLE)
  return ",".join(roles)


def policy_sqnr_floor(
    policy: xloop_item_pb2.ScoringPolicy | None,
) -> str | None:
  """Returns the floor of the policy's SQNR gate, or None without one.

  Args:
    policy: The scoring policy, or None.

  Returns:
    "auto" for `gates.min_sqnr_db_auto`, the dB value of `gates.min_sqnr_db`
    as text, or None when the policy has no SQNR gate.
  """
  if policy is None:
    return None
  gates = policy.gates
  if gates.min_sqnr_db_auto:
    return "auto"
  if gates.HasField("min_sqnr_db"):
    return repr(gates.min_sqnr_db)
  return None


def policy_needs_ulp(policy: xloop_item_pb2.ScoringPolicy | None) -> bool:
  """Whether the policy gates on ULPs, so the run must measure them."""
  if policy is None:
    return False
  gates = policy.gates
  return gates.HasField("max_ulp") or gates.require_ulp_report


def policy_needs_oracle(policy: xloop_item_pb2.ScoringPolicy | None) -> bool:
  """Whether the policy gates on the float64 oracle, so the run must use one.

  Args:
    policy: The scoring policy, or None.

  Returns:
    True when the policy sets `gates.max_sqnr_drop_db_vs_reference`. The run
    then makes the inputs on the host and measures every role against the
    float64 oracle.
  """
  return policy is not None and policy.gates.HasField(
      "max_sqnr_drop_db_vs_reference"
  )


def policy_max_sqnr_drop_db(
    policy: xloop_item_pb2.ScoringPolicy | None,
) -> float | None:
  """Returns the policy's relative SQNR gate, or None when it sets none.

  Args:
    policy: The scoring policy, or None.

  Returns:
    `gates.max_sqnr_drop_db_vs_reference`: a candidate that fails it does not
    match the reference, and the result blames the candidate.
  """
  if not policy_needs_oracle(policy):
    return None
  assert policy is not None  # Narrowing for the type checker.
  return policy.gates.max_sqnr_drop_db_vs_reference


def policy_chip_noise_bands(
    policy: xloop_item_pb2.ScoringPolicy | None,
) -> dict[str, float]:
  """Returns the policy's smallest noise band of each chip family, or {}."""
  if policy is None:
    return {}
  return dict(policy.chip_noise_bands)


def request_slice_shape(
    request: xloop_item_pb2.XLoopRequest | None, tpu_topology: str
) -> str:
  """Returns the slice shape of a run: the request's, or the caller's.

  Args:
    request: The request, or None.
    tpu_topology: The caller's `--tpu_topology`, or "".

  Returns:
    The slice shape, or "" when neither sets one.

  Raises:
    RequestError: If the request's slice shape is not positive integers
      joined by "x" (after an optional platform prefix, as in "v6e:2x2"), or
      both set one and they differ.
  """
  wanted = request.slice_shape if request is not None else ""
  if wanted:
    shape = wanted.split("=", 1)[-1].split(":", 1)[-1]
    dims = shape.split("x")
    if not all(dim.isdigit() and int(dim) > 0 for dim in dims):
      raise RequestError(
          f"the request's slice_shape {wanted!r} is not a slice shape: use"
          ' positive integers joined by "x", such as "2x2"'
      )
  if wanted and tpu_topology and wanted != tpu_topology:
    raise RequestError(
        f"the request asks for slice shape {wanted!r}, but --tpu_topology is"
        f" {tpu_topology!r}"
    )
  return tpu_topology or wanted


def scored_configs(
    item: xloop_item_pb2.XLoopItem,
    request: xloop_item_pb2.XLoopRequest | None,
) -> list[str]:
  """Returns the names of the configs whose results count, sorted.

  Args:
    item: The executed item.
    request: The request, or None. A request without selectors scores every
      config.

  Returns:
    The scored config names.
  """
  if request is None or not request.configs:
    return sorted(item.execution_results)
  return sorted(
      selector.name
      for selector in request.configs
      if selector.role != _REPORT_ONLY
  )


def _round_dirs(task_dir: str) -> list[tuple[int, str]]:
  """Returns the directory of each sample round of a task, in round order.

  Args:
    task_dir: The task directory. It is the directory of round 0. Each adaptive
      round after it has its own `round_<n>` directory under it.

  Returns:
    `(n, directory)` pairs. Empty when `task_dir` is empty, so that nothing
    is read from the current directory.
  """
  if not task_dir:
    return []
  rounds = []
  for name in os.listdir(task_dir) if os.path.isdir(task_dir) else ():
    number = name.removeprefix("round_")
    if number != name and number.isdigit():
      rounds.append((int(number), os.path.join(task_dir, name)))
  return [(0, task_dir)] + sorted(rounds)


def _strip_round_prefix(message: str) -> str:
  """Returns an error message without the prefix of an adaptive round.

  Args:
    message: The error message. A failed adaptive round starts it with `round
      <n>: `, where `n` is the index of its `round_<n>` directory.
  """
  match = _ROUND_PREFIX.match(message)
  return message[match.end() :] if match else message


def _timeout_status(task_dir: str) -> dict[str, Any]:
  """Returns the `status.json` of the round that timed out.

  Each round writes `status.json` in its own directory. After an adaptive
  round times out, round 0's file still holds its success.

  Args:
    task_dir: The task directory.

  Returns:
    The status of the last round whose status is TIMEOUT. Else the status of
    round 0, or {} when `task_dir` is empty.
  """
  statuses = [
      _read_json(os.path.join(directory, "status.json"))
      for _, directory in _round_dirs(task_dir)
  ]
  for status in reversed(statuses):
    if status.get("status") == "TIMEOUT":
      return status
  return statuses[0] if statuses else {}


def _timing_integrity_failures(task_dir: str) -> dict[str, list[Any]]:
  """Returns the timing integrity failures of every round, by role.

  The first round writes `results.json` in the task directory. Each adaptive
  round after it writes its own in `round_<n>/`, and a failure of any round
  counts.

  Args:
    task_dir: The task directory.

  Returns:
    The failures of each role, in round order.
  """
  failures: dict[str, list[Any]] = {}
  for _, results in _round_results(task_dir):
    timing = results.get("timing_integrity_failures")
    if not isinstance(timing, dict):
      continue
    for role, items in timing.items():
      if isinstance(items, list) and items:
        failures.setdefault(role, []).extend(items)
  return failures


def _read_json(path: str) -> dict[str, Any]:
  """Reads a JSON object, or returns {} if the file is missing or bad."""
  try:
    with open(path, encoding="utf-8") as f:
      value = json.load(f)
  except (OSError, ValueError):
    return {}
  return value if isinstance(value, dict) else {}


def _failed_role(message: str) -> str:
  """Returns the role whose block failed, or "".

  The worker starts the error of a failed block with `<role> block <n>`.
  Only that start counts: the text after it can come from the child.

  Args:
    message: The error message, without a round prefix.
  """
  for role in input_utils.ROLES:
    if message.startswith(f"{role} block "):
      return role
  return ""


def _looks_like_infra(message: str) -> bool:
  """Whether the first line of a harness error names a host fault.

  Args:
    message: An error message that names no role, without a round prefix.

  Returns:
    True if the first line holds an infra marker as a whole word.
  """
  first_line = message.partition("\n")[0]
  return _INFRA_PATTERN.search(first_line) is not None


def _timeout_blame(
    task_status: _Mapping[str, Any], budget_sec: float | None
) -> tuple[_Blame, str]:
  """Blames a timed-out task.

  A timeout of a trusted role (any role but the candidate's) is not the
  candidate's fault. The candidate is to blame for its own timeout only if
  the trusted roles, which share the budget, need little of it: their mean
  block time times the number of blocks, summed, is at most
  `REFERENCE_FRACTION_FOR_CANDIDATE_TIMEOUT` of the budget. Then the
  candidate had several times their time and still did not finish.
  Otherwise the host may have been slow.

  A run without a reference (the default for `BASELINE_RECORD`) has no such
  time. There the trusted setup before the first block (the input children)
  takes its place: the candidate is to blame when it was the only role of a
  one-host task, it timed out in its own block, and the setup needed at most
  the same fraction of the budget.

  Args:
    task_status: The task's `status.json`, with `role_wall_sec` (the wall time
      of each finished block, by role), `timed_out_role`, `roles` (the roles of
      the task), `setup_sec` (the time before the first block) and `multihost`.
    budget_sec: The task's time budget.

  Returns:
    The blame and a reason.
  """
  walls = task_status.get("role_wall_sec") or {}
  trusted_walls = {
      role: [
          float(w) for w in walls.get(role, []) if isinstance(w, (int, float))
      ]
      for role in _TRUSTED_ROLES
  }
  reference = trusted_walls[input_utils.REFERENCE_ROLE]
  timed_out = str(task_status.get("timed_out_role") or "")
  setup = task_status.get("setup_sec")
  if (
      budget_sec
      and timed_out == input_utils.CUSTOM_ROLE
      and task_status.get("roles") == [input_utils.CUSTOM_ROLE]
      # An old status without the field may come from a multi-host run.
      and "multihost" in task_status
      and not task_status["multihost"]
      and isinstance(setup, (int, float))
      and setup <= REFERENCE_FRACTION_FOR_CANDIDATE_TIMEOUT * budget_sec
  ):
    return BLAME_CANDIDATE, (
        f"TIMEOUT: {timed_out} did not finish in {budget_sec:g} s; it was the"
        f" only role, and the setup before it took {setup:.1f} s"
    )
  blocks = int(task_status.get("num_blocks") or 0) or len(reference)
  if timed_out and timed_out != input_utils.CUSTOM_ROLE:
    # The grader trusts the code of every role but the candidate's.
    return BLAME_INFRA, (
        f"TIMEOUT: the trusted role {timed_out} did not finish before the"
        " timeout, so the host may be slow"
    )
  if not reference or not timed_out or not budget_sec:
    return BLAME_INFRA, (
        "TIMEOUT: the reference did not finish a block before the timeout,"
        " so the host may be slow"
    )
  # The trusted roles share the budget with the candidate.
  estimate = sum(
      sum(times) / len(times) * max(blocks, 1)
      for times in trusted_walls.values()
      if times
  )
  limit = REFERENCE_FRACTION_FOR_CANDIDATE_TIMEOUT * budget_sec
  if estimate <= limit:
    return BLAME_CANDIDATE, (
        f"TIMEOUT: {timed_out} did not finish in {budget_sec:g} s; the"
        f" trusted roles need about {estimate:.1f} s"
    )
  return BLAME_INFRA, (
      f"TIMEOUT: the trusted roles need about {estimate:.1f} s, more than"
      f" {REFERENCE_FRACTION_FOR_CANDIDATE_TIMEOUT:g} of the {budget_sec:g} s"
      " budget, so the timeout says little about the candidate"
  )


def _nonfinite_baseline_error(result: xloop_item_pb2.ExecutionResult) -> str:
  """Returns why the baseline's oracle error is unusable, or "".

  The baseline record holds the reference's error against the float64 oracle.
  When it is NaN or infinite, the reference or the item is broken, so no
  candidate can be compared against it.

  Args:
    result: The config's result.
  """
  for role, role_result in candidate_role_results(result):
    baseline = role_result.golden_compare.baseline_oracle_error
    if baseline.HasField("max_abs") and not math.isfinite(baseline.max_abs):
      return (
          f"{REFERENCE_GOLDEN_ERROR_NONFINITE}: the baseline max_abs error"
          f" against the float64 oracle is {baseline.max_abs} for {role}, so"
          " the reference or the item is broken"
      )
  return ""


def config_blame(
    result: xloop_item_pb2.ExecutionResult,
    task_dir: str,
    budget_sec: float | None,
    max_sqnr_drop_db: float | None = None,
) -> tuple[_Blame, str]:
  """Blames the outcome of one config.

  Args:
    result: The config's result.
    task_dir: The task directory, with `results.json` and `status.json`.
    budget_sec: The task's time budget.
    max_sqnr_drop_db: The policy's relative SQNR gate, or None. A candidate that
      fails it (`summarize_results_lib.sqnr_drop_failure`) has wrong outputs.
      None skips the relative SQNR gate.

  Returns:
    The blame and a reason. NONE with "" when nothing failed.
  """
  status = result.execution_status
  message = result.error_message
  if status == xloop_item_pb2.CodeStatus.BUSY:
    return BLAME_INFRA, f"BUSY: {message}"
  if status == xloop_item_pb2.CodeStatus.TIMEOUT:
    return _timeout_blame(_timeout_status(task_dir), budget_sec)
  if status != xloop_item_pb2.CodeStatus.EXECUTE_SUCCESS:
    own_message = _strip_round_prefix(message)
    if own_message.startswith("USER_ERROR"):
      return BLAME_CANDIDATE, message
    role = _failed_role(own_message)
    if role in _TRUSTED_ROLES:
      return BLAME_INFRA, message
    # The candidate's child writes the text after `custom block <n>: `, so
    # only an error that names no role can show a host fault.
    if not role and _looks_like_infra(own_message):
      return BLAME_INFRA, message
    return BLAME_CANDIDATE, message
  # A baseline whose own oracle error is not finite means that the reference
  # or the item is broken. No candidate output can be judged against it, so
  # this comes before the output checks.
  broken = _nonfinite_baseline_error(result)
  if broken:
    return BLAME_INFRA, broken
  # Wrong outputs are the candidate's fault whatever the timing says: the
  # output check does not use the timing, so a broken reference timing must
  # not hide them.
  matches = [
      s.custom_outputs_match_reference
      for s in result.sample_execution_results
      if s.HasField("custom_outputs_match_reference")
  ]
  if matches and not all(matches):
    return BLAME_CANDIDATE, "the custom outputs do not match the reference"
  golden = result.custom_role_result.golden_compare
  if golden.HasField("outputs_match") and not golden.outputs_match:
    return BLAME_CANDIDATE, "the custom outputs do not match the goldens"
  if max_sqnr_drop_db is not None:
    drop = summarize_results_lib.sqnr_drop_failure(result, max_sqnr_drop_db)
    if drop:
      return BLAME_CANDIDATE, (
          f"{summarize_results_lib.GATE_SQNR_DROP_VS_REFERENCE}: the custom"
          f" outputs fail the relative SQNR gate: {drop}"
      )
  timing = _timing_integrity_failures(task_dir)
  if timing:
    trusted = [r for r in _TRUSTED_ROLES if timing.get(r)]
    if trusted:
      return BLAME_INFRA, (
          f"the timing of {trusted[0]} is invalid: {timing[trusted[0]][0]}"
      )
    candidate = input_utils.CUSTOM_ROLE
    if timing.get(candidate):
      return BLAME_CANDIDATE, (
          f"the timing of {candidate} is invalid: {timing[candidate][0]}"
      )
  return BLAME_NONE, ""


def item_blame(
    item: xloop_item_pb2.XLoopItem,
    task_dirs: _Mapping[str, str],
    scored: _Sequence[str],
    budget_sec: float | None,
    max_sqnr_drop_db: float | None = None,
) -> tuple[_Blame, str]:
  """Blames the outcome of an item over its scored configs.

  An infrastructure fault anywhere wins: the results are then incomplete,
  and the same request may succeed later. Configs that are only reported do
  not change the blame.

  Args:
    item: The executed item.
    task_dirs: The task directory of each config.
    scored: The scored config names.
    budget_sec: The task time budget.
    max_sqnr_drop_db: The policy's relative SQNR gate, or None (see
      `config_blame`).

  Returns:
    The blame and a reason, one line per blamed config.
  """
  found: dict[int, list[str]] = {}
  for name in scored:
    if name not in item.execution_results:
      found.setdefault(BLAME_INFRA, []).append(f"{name}: no result")
      continue
    blame, reason = config_blame(
        item.execution_results[name],
        task_dirs.get(name, ""),
        budget_sec,
        max_sqnr_drop_db,
    )
    if blame != BLAME_NONE:
      found.setdefault(blame, []).append(f"{name}: {reason}")
  for blame in (BLAME_INFRA, BLAME_CANDIDATE):
    if blame in found:
      return blame, "\n".join(found[blame])
  return BLAME_NONE, ""


def report_only_blame(
    item: xloop_item_pb2.XLoopItem,
    task_dirs: _Mapping[str, str],
    request: xloop_item_pb2.XLoopRequest | None,
    budget_sec: float | None,
    max_sqnr_drop_db: float | None = None,
) -> list[str]:
  """Labels the failed configs that the request only reports.

  These configs do not change `item_blame` or the score. The label says who
  caused the failure, so that a fault of the reference or of the host in
  such a config does not read as a fault of the candidate.

  Args:
    item: The executed item.
    task_dirs: The task directory of each config.
    request: The request, or None, which labels nothing (returns []). Only its
      `ROLE_REPORT_ONLY` configs count.
    budget_sec: The task time budget.
    max_sqnr_drop_db: The policy's relative SQNR gate, or None (see
      `config_blame`).

  Returns:
    One `<config>: report-only, does not count in the score: <who>: <reason>`
    line per failed config, sorted by config. `<who>` is "infrastructure"
    or "candidate".
  """
  if request is None:
    return []
  lines = []
  for name in sorted(
      selector.name
      for selector in request.configs
      if selector.role == _REPORT_ONLY
  ):
    if name in item.execution_results:
      blame, reason = config_blame(
          item.execution_results[name],
          task_dirs.get(name, ""),
          budget_sec,
          max_sqnr_drop_db,
      )
    else:
      blame, reason = BLAME_INFRA, "no result"
    if blame == BLAME_NONE:
      continue
    who = "infrastructure" if blame == BLAME_INFRA else "candidate"
    lines.append(
        f"{name}: report-only, does not count in the score: {who}: {reason}"
    )
  return lines


def _round_results(task_dir: str) -> list[tuple[str, dict[str, Any]]]:
  """Returns the `results.json` of a task and of its extra sample rounds.

  Args:
    task_dir: The task directory. Extra rounds are in `round_<n>` under it.

  Returns:
    `(prefix, results)` pairs: "" for the first round, then `round <n>: `.
    Empty when `task_dir` is empty.
  """
  return [
      (
          f"round {number}: " if number else "",
          _read_json(os.path.join(directory, "results.json")),
      )
      for number, directory in _round_dirs(task_dir)
  ]


def integrity_findings(
    item: xloop_item_pb2.XLoopItem, task_dirs: _Mapping[str, str]
) -> list[str]:
  """Collects the engine's integrity findings, one line each.

  Args:
    item: The executed item.
    task_dirs: The task directory of each config.

  Returns:
    `<config>: <role>: <finding>` lines: the timing integrity failures, the
    output mismatches of each candidate role, and why the verdict is invalid.
  """
  lines: list[str] = []
  for name in sorted(item.execution_results):
    task_dir = task_dirs.get(name, "")
    for prefix, results in _round_results(task_dir):
      timing = results.get("timing_integrity_failures") or {}
      if isinstance(timing, dict):
        for role in sorted(timing):
          for reason in timing[role] or []:
            lines.append(f"{name}: {prefix}{role}: timing: {reason}")
      for role in (input_utils.CUSTOM_ROLE, input_utils.OPTIMIZED_ROLE):
        for reason in results.get(f"{role}_mismatch_reasons") or []:
          lines.append(f"{name}: {prefix}{role}: outputs: {reason}")
    for role, role_result in candidate_role_results(
        item.execution_results[name]
    ):
      compare = role_result.golden_compare
      if (
          compare.HasField("input_digest_match")
          and not compare.input_digest_match
      ):
        lines.append(
            f"{name}: {role}: input_digest: the inputs are not the baseline's"
        )
      baseline = compare.baseline_oracle_error
      if baseline.HasField("max_abs") and not math.isfinite(baseline.max_abs):
        lines.append(
            f"{name}: {role}: {REFERENCE_GOLDEN_ERROR_NONFINITE}: the"
            f" baseline max_abs error is {baseline.max_abs}"
        )
  report = item.execution_report
  if report.verdict == xloop_item_pb2.ExecutionReport.VERDICT_INVALID:
    lines.append(f"verdict: invalid: {report.verdict_note}")
  return [
      line
      if len(line) <= _MAX_FINDING_CHARS
      else line[: _MAX_FINDING_CHARS - 3] + "..."
      for line in lines
  ]


def _scoring_module() -> types.ModuleType | None:
  """Imports the scoring library if this build has it.

  Returns:
    The library, or None when the build has no scoring package or module.

  Raises:
    ImportError: If the library is there but one of its imports fails.
  """
  package = __name__.rpartition(".")[0]
  module = f"{package}.scoring.scoring_lib"
  try:
    return importlib.import_module(module)
  except ModuleNotFoundError as e:
    if e.name in (f"{package}.scoring", module):
      return None
    raise


def apply_score(
    result: xloop_item_pb2.KernelResult,
    policy: xloop_item_pb2.ScoringPolicy | None,
) -> None:
  """Fills `result.score` with the scoring library, when it is installed.

  The engine owns no scoring rule. A build without the library leaves the
  score unset. A library error, also a failed import of the library, leaves
  it unset too and becomes an integrity finding instead of failing the run.

  Args:
    result: The result to score, in place.
    policy: The policy, or None for the library's default.
  """
  try:
    scoring = _scoring_module()
    if scoring is None:
      return
    record = scoring.score(result, policy)
  # A scoring library bug must not fail the run. It becomes a finding.
  except Exception as e:  # pylint: disable=broad-exception-caught
    logger.exception("scoring failed")
    result.integrity_findings.append(f"scoring: failed: {e}")
    return
  if record is not None:
    result.score.CopyFrom(record)


def build_kernel_result(
    item: xloop_item_pb2.XLoopItem,
    task_dirs: _Mapping[str, str],
    *,
    engine_build: str,
    request: xloop_item_pb2.XLoopRequest | None = None,
    item_sha256: str = "",
    candidate_sha256: str = "",
    policy: xloop_item_pb2.ScoringPolicy | None = None,
    policy_sha256: str = "",
    baseline_sha256: str = "",
    budget_sec: float | None = None,
    xprof_uri: str = "",
    artifact_uris: _Sequence[str] = (),
    extra_findings: _Sequence[str] = (),
) -> xloop_item_pb2.KernelResult:
  """Builds the `KernelResult` of one executed item.

  Args:
    item: The executed item, with its results.
    task_dirs: The task directory of each config.
    engine_build: The engine's version label.
    request: The request as received, or None for a run without one.
    item_sha256: SHA-256 of the item file that was read.
    candidate_sha256: SHA-256 of the candidate file that was read.
    policy: The scoring policy, or None.
    policy_sha256: SHA-256 of the policy file that was read.
    baseline_sha256: SHA-256 of the baseline record that was read.
    budget_sec: The task time budget, for timeout blame.
    xprof_uri: Where the traces were copied, or "".
    artifact_uris: Files of the run worth keeping.
    extra_findings: More integrity findings, e.g. from custody checks.

  Returns:
    The result, scored when the scoring library is installed.
  """
  result = xloop_item_pb2.KernelResult(schema=KERNEL_RESULT_SCHEMA)
  if request is not None:
    result.request.CopyFrom(request)
  result.item.CopyFrom(item)
  blame, detail = item_blame(
      item,
      task_dirs,
      scored_configs(item, request),
      budget_sec,
      policy_max_sqnr_drop_db(policy),
  )
  result.blame = blame
  lines = [detail] if detail else []
  lines.extend(
      report_only_blame(
          item,
          task_dirs,
          request,
          budget_sec,
          policy_max_sqnr_drop_db(policy),
      )
  )
  if lines:
    result.blame_detail = "\n".join(lines)
  result.integrity_findings.extend(extra_findings)
  result.integrity_findings.extend(integrity_findings(item, task_dirs))
  result.engine_build = engine_build
  if item_sha256:
    result.item_sha256 = item_sha256
  if candidate_sha256:
    result.candidate_sha256 = candidate_sha256
  if policy_sha256:
    result.policy_sha256 = policy_sha256
  if baseline_sha256:
    result.baseline_sha256 = baseline_sha256
  if xprof_uri:
    result.xprof_uri = xprof_uri
  result.artifact_uris.extend(artifact_uris)
  apply_score(result, policy)
  return result


def failed_kernel_result(
    detail: str,
    *,
    engine_build: str,
    blame: _Blame = BLAME_INFRA,
    request: xloop_item_pb2.XLoopRequest | None = None,
) -> xloop_item_pb2.KernelResult:
  """Builds the result of a request that did not get to run.

  Args:
    detail: Why it did not run.
    engine_build: The engine's version label.
    blame: Who is to blame.
    request: The request, if it could be read.

  Returns:
    A result with no item.
  """
  result = xloop_item_pb2.KernelResult(
      schema=KERNEL_RESULT_SCHEMA,
      blame=blame,
      blame_detail=detail,
      engine_build=engine_build,
  )
  if request is not None:
    result.request.CopyFrom(request)
  return result


def write_kernel_result(result: xloop_item_pb2.KernelResult, path: str) -> str:
  """Writes a result as proto3 JSON with sorted keys, atomically.

  The result goes to a new temporary file with a unique name next to `path`,
  which is then renamed over `path`. The temporary file is created
  exclusively and is never opened through a symbolic link, and a symbolic link
  at `path` is replaced, not followed.

  Args:
    result: The result.
    path: The file to write.

  Returns:
    The absolute path written.
  """
  path = os.path.abspath(path)
  parent = os.path.dirname(path)
  os.makedirs(parent, exist_ok=True)
  fd, tmp = tempfile.mkstemp(
      dir=parent, prefix=f"{os.path.basename(path)}.", suffix=".tmp"
  )
  try:
    # mkstemp makes the file readable by its owner only. Keep the mode that
    # results had before.
    os.fchmod(fd, 0o644)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
      fd = -1
      f.write(message_json(result))
      f.flush()
    os.replace(tmp, path)
  except BaseException:
    if fd >= 0:
      os.close(fd)
    with contextlib.suppress(OSError):
      os.unlink(tmp)
    raise
  return path
