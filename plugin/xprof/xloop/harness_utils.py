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
"""Framework-free helpers that the XLoop measurement modules share.

The JAX and PyTorch measurement libraries, the mesh helpers and the task
worker all schedule timed blocks, name trace directories, find trace files,
record the environment, compare package versions and inspect callables in the
same way. This module holds the one copy of that code. It uses only the
standard library, so the task parent, which never imports JAX or torch, can
import it too.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import functools
import importlib.metadata
import inspect
import os
import re
import shlex
import types
from typing import Any

# Number of timed blocks per role when the caller does not choose.
DEFAULT_NUM_BLOCKS = 2

# The file suffix of an XSpace trace.
TRACE_SUFFIX = ".xplane.pb"

# The variables that pass compiler flags through the environment, in the order
# that `flags_from_env` reads them.
_FLAG_ENV_VARS = ("XLA_FLAGS", "LIBTPU_INIT_ARGS")

# Bound on the partial, wraps and `__call__` layers that `accepts_kwarg`
# peels, so that a self-referencing callable cannot loop forever.
_MAX_UNWRAP_DEPTH = 32


def block_order(
    roles: Sequence[str], num_blocks: int = DEFAULT_NUM_BLOCKS
) -> list[tuple[str, int]]:
  """Returns the order in which the timed blocks run.

  Even passes go through the roles forward and odd passes go backward, so two
  blocks give A B B A for two roles and A B C C B A for three. A slow drift of
  the device over the run, for example of its clocks or temperature, then
  adds about the same time to every role.

  Args:
    roles: The roles, in the order they were given.
    num_blocks: Number of blocks per role.

  Returns:
    `(role, block index)` pairs. The blocks of each role appear in increasing
    order.
  """
  order: list[tuple[str, int]] = []
  for block in range(num_blocks):
    names = roles if block % 2 == 0 else list(reversed(roles))
    order.extend((name, block) for name in names)
  return order


def sample_blocks(num_samples: int, num_blocks: int) -> list[range]:
  """Splits the timed-sample positions into contiguous blocks.

  Args:
    num_samples: Number of timed samples.
    num_blocks: Requested number of blocks. There are never more blocks than
      samples, and there is always at least one block.

  Returns:
    One range of positions per block, in order. The sizes differ by 1 at most.
  """
  num_blocks = max(1, min(num_blocks, num_samples))
  bounds = [num_samples * k // num_blocks for k in range(num_blocks + 1)]
  return [range(bounds[k], bounds[k + 1]) for k in range(num_blocks)]


def block_trace_dir(directory: str, role: str, block: int) -> str:
  """Returns the trace directory of one block of one role.

  Block 0 writes to `<role>_profile`, where a run with one block also writes
  and the directory that the CLI reports. Later blocks write to siblings,
  `<role>_profile_block<k>`, and not to subdirectories: the trace reader takes
  the newest trace anywhere under a directory, so a nested block would hide
  block 0.

  Args:
    directory: Parent directory for per-role trace directories.
    role: The role.
    block: The block index.

  Returns:
    The directory path.
  """
  name = f"{role}_profile" if block == 0 else f"{role}_profile_block{block}"
  return os.path.join(directory, name)


def trace_files(trace_dir: str) -> set[str]:
  """Returns the paths of the trace files anywhere under `trace_dir`."""
  found = set()
  for root, _, files in os.walk(trace_dir):
    for name in files:
      if name.endswith(TRACE_SUFFIX):
        found.add(os.path.join(root, name))
  return found


def package_version(*names: str) -> str:
  """Returns the installed version of the first named distribution found.

  Args:
    *names: Distribution names to try, in order.

  Returns:
    The version, or an empty string if none of the distributions is installed
    or readable.
  """
  for name in names:
    try:
      return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
      continue
    except Exception:  # pylint: disable=broad-exception-caught
      # Broken package metadata must not fail the environment record.
      continue
  return ""


def flags_from_env() -> list[str]:
  """Returns the compiler flags set through the environment, in order."""
  flags: list[str] = []
  for var in _FLAG_ENV_VARS:
    raw = os.environ.get(var, "")
    try:
      flags.extend(shlex.split(raw))
    except ValueError:
      flags.extend(raw.split())
  return flags


def accepts_kwarg(
    func: Any,
    kwarg_name: str,
    *,
    unwrap: Callable[[Any], Any] | None = None,
    follow_call: bool = True,
) -> bool:
  """Whether `func` names `kwarg_name` as a parameter that takes a keyword.

  Only an explicit parameter counts: positional-or-keyword or keyword-only.
  `**kwargs` does not, because a string passed through it reaches `jax.jit` as
  a traced argument and fails. A positional-only parameter does not count
  either.

  `functools.partial` objects and `functools.wraps` chains are unwrapped
  first, and a keyword that a partial already binds counts as named.

  Args:
    func: A callable.
    kwarg_name: The keyword argument to look for.
    unwrap: Called on each layer after the partial check. It returns the
      callable to inspect instead (for example the `forward` of a
      `torch.nn.Module`), or None to leave the layer to the other rules.
    follow_call: Whether a callable instance is inspected through its bound
      `__call__`, which is then unwrapped too. When False, the instance is given
      to `inspect.signature` as it is.

  Returns:
    True if `func` has a parameter of that name that takes a keyword.
  """
  target: Any = func
  for _ in range(_MAX_UNWRAP_DEPTH):
    if isinstance(target, functools.partial):
      if kwarg_name in target.keywords:
        return True
      target = target.func
      continue
    replacement = unwrap(target) if unwrap is not None else None
    if replacement is not None:
      target = replacement
    elif hasattr(target, "__wrapped__"):
      target = target.__wrapped__
    elif (
        follow_call
        and not inspect.isroutine(target)
        and not inspect.isclass(target)
    ):
      bound_call = getattr(target, "__call__", None)
      if bound_call is None or bound_call is target:
        break
      target = bound_call
    else:
      break
  if not callable(target):
    return False
  try:
    signature = inspect.signature(target, follow_wrapped=False)
  except (TypeError, ValueError):
    return False
  parameter = signature.parameters.get(kwarg_name)
  return parameter is not None and parameter.kind in (
      inspect.Parameter.POSITIONAL_OR_KEYWORD,
      inspect.Parameter.KEYWORD_ONLY,
  )


# A PEP 440 version, with the spellings that PEP 440 normalizes.
_VERSION_RE = re.compile(
    r"""
    ^\s*v?
    (?:(?P<epoch>\d+)!)?
    (?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_label>alpha|beta|preview|pre|rc|a|b|c)[-_.]?
       (?P<pre_number>\d+)?)?
    (?:-(?P<post_implicit>\d+)
       |[-_.]?(?P<post_label>post|rev|r)[-_.]?(?P<post_number>\d+)?)?
    (?:[-_.]?(?P<dev_label>dev)[-_.]?(?P<dev_number>\d+)?)?
    (?:\+(?P<local>[a-z0-9]+(?:[-_.][a-z0-9]+)*))?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)
_PRE_LABEL_RANK = types.MappingProxyType({
    "a": 0,
    "alpha": 0,
    "b": 1,
    "beta": 1,
    "c": 2,
    "pre": 2,
    "preview": 2,
    "rc": 2,
})


@functools.total_ordering
@dataclasses.dataclass(frozen=True, eq=False)
class Version:
  """A package version, ordered as PEP 440 orders versions.

  `0.0.50.dev1` < `0.0.50a1` < `0.0.50rc1` < `0.0.50` < `0.0.50.post1`, and
  `1.0` equals `1.0.0`. The local part (`+cpu`) is kept but does not change
  the order.

  Attributes:
    release: The release numbers, e.g. `(0, 0, 50)`.
    epoch: The epoch, `N!` before the release. Usually 0.
    pre: The pre-release rank (0 for alpha, 1 for beta, 2 for release candidate)
      and number, or None.
    post: The post-release number, or None.
    dev: The development release number, or None.
    local: The local version label, e.g. `cpu`. Empty if there is none.
  """

  release: tuple[int, ...]
  epoch: int = 0
  pre: tuple[int, int] | None = None
  post: int | None = None
  dev: int | None = None
  local: str = ""

  @property
  def _key(self) -> tuple[Any, ...]:
    """The sort key.

    Each `(0,)`, `(1, n)` or `(2,)` sorts as below, n, above.
    """
    release = list(self.release)
    while len(release) > 1 and release[-1] == 0:
      release.pop()
    if self.pre is not None:
      pre = (1, *self.pre)
    elif self.dev is not None and self.post is None:
      pre = (0,)  # `1.0.dev1` sorts before `1.0a1`.
    else:
      pre = (2,)
    post = (0,) if self.post is None else (1, self.post)
    dev = (2,) if self.dev is None else (1, self.dev)
    return (self.epoch, tuple(release), pre, post, dev)

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, Version):
      return NotImplemented
    return self._key == other._key

  def __lt__(self, other: Version) -> bool:
    return self._key < other._key

  def __hash__(self) -> int:
    return hash(self._key)


def parse_version(text: str | None) -> Version | None:
  """Parses a PEP 440 version string.

  Args:
    text: A version such as `0.0.50.dev20261201` or `2.13.0+cpu`.

  Returns:
    The version. None for None or a string that is not a PEP 440 version.
  """
  match = _VERSION_RE.match(text or "")
  if not match:
    return None
  groups = match.groupdict()
  pre = None
  if groups["pre_label"]:
    pre = (
        _PRE_LABEL_RANK[groups["pre_label"].lower()],
        _int_or_none(groups["pre_number"]) or 0,
    )
  post = _int_or_none(groups["post_implicit"])
  if post is None and groups["post_label"]:
    post = _int_or_none(groups["post_number"]) or 0
  dev = None
  if groups["dev_label"]:
    dev = _int_or_none(groups["dev_number"]) or 0
  return Version(
      release=tuple(int(part) for part in groups["release"].split(".")),
      epoch=_int_or_none(groups["epoch"]) or 0,
      pre=pre,
      post=post,
      dev=dev,
      local=(groups["local"] or "").lower(),
  )


def _int_or_none(text: str | None) -> int | None:
  """Parses an integer, or returns None for a missing or invalid value."""
  try:
    return int(text) if text is not None else None
  except ValueError:
    return None
