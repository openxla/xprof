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
"""Compiler dump and debug-info flags for XLoop workers.

XLA reads `XLA_FLAGS`, and the TPU runtime reads `LIBTPU_INIT_ARGS`, once,
when the framework initializes the backend. A flag passed on a worker's
command line never reaches them. So the engine sets these two environment
variables before the worker starts, and each worker gets its own dump
directory: XLA numbers dumped modules per process, so two workers that share
one directory overwrite each other's files. `block_dump_dir` names one
directory per role, block and rank of a task.

A process that links the TPU compiler itself, rather than loading it as a
plugin, reads these flags from its own command-line flags instead.
`apply_in_process_flags` sets them there.
"""

from __future__ import annotations

import collections.abc
import contextlib
import dataclasses
import importlib
import logging
import os
import re

_Mapping = collections.abc.Mapping
_MutableMapping = collections.abc.MutableMapping
_Sequence = collections.abc.Sequence
_Set = collections.abc.Set

XLA_FLAGS_ENV = "XLA_FLAGS"
LIBTPU_INIT_ARGS_ENV = "LIBTPU_INIT_ARGS"

# Compiler layers that can be dumped. Each one goes to a subdirectory of the
# same name under the dump directory.
HLO_SUBDIR = "hlo"
LLO_SUBDIR = "llo"
MOSAIC_SUBDIR = "mosaic"
ALL_LAYERS = frozenset({HLO_SUBDIR, LLO_SUBDIR, MOSAIC_SUBDIR})

# Registers the low-level schedule with the profiler, so that a trace can map
# device time to bundles. Read by the TPU runtime, not by XLA.
LLO_DEBUG_INFO_FLAG = "--xla_xprof_register_llo_debug_info=true"
# Records the bundle packer's dependency indices with the schedule.
TRACK_BUNDLE_DEPENDENCY_INDICES_FLAG = (
    "--xla_jf_track_bundle_dependency_indices=true"
)
# What `llo_debug_info` adds. Both flags only record what the compiler decided:
# they add no instructions to the program.
LLO_DEBUG_INFO_FLAGS = (
    TRACK_BUNDLE_DEPENDENCY_INDICES_FLAG,
    LLO_DEBUG_INFO_FLAG,
)

# What `llo_analysis` adds for a full low-level analysis. LLO profiling and
# tracing vwaits add instructions, so the measured times can change.
LLO_ANALYSIS_XLA_FLAGS = ("--xla_dump_hlo_as_proto=true",)
LLO_ANALYSIS_LIBTPU_FLAGS = (
    "--xla_tpu_enable_llo_profiling=true",
    "--xla_tpu_emit_tracing_vwaits=true",
    "--xla_xprof_enable_custom_call_tracing=true",
    "--xla_jf_debug_level=2",
    *LLO_DEBUG_INFO_FLAGS,
)

# The role name of the child that only builds the inputs.
INPUTS_ROLE = "inputs"

# A role name that is safe as one path component.
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
# One token of a flag string. A double-quoted part may hold spaces, as in
# `--flag="a b"`, which XLA accepts in `XLA_FLAGS`.
_TOKEN_RE = re.compile(r'(?:[^\s"]|"[^"]*")+')
_WHITESPACE_RE = re.compile(r"\s")
_BOOL_VALUES = frozenset({"true", "false"})


@dataclasses.dataclass(frozen=True)
class DumpOptions:
  """Which compiler layers to dump, and which dump filters to apply.

  The options apply only when a dump directory is given. The filter values are
  passed to the compiler as they are.

  Attributes:
    layers: Layers to dump, a subset of `ALL_LAYERS`: `hlo` for XLA modules,
      `llo` for the TPU low-level dump and `mosaic` for Mosaic kernels.
    hlo_as_text: Dump HLO as text (`--xla_dump_hlo_as_text`).
    hlo_as_proto: Dump HLO as protos (`--xla_dump_hlo_as_proto`).
    hlo_pass_re: Also dump HLO after the passes that match this regular
      expression (`--xla_dump_hlo_pass_re`). Empty means none.
    llo_use_subdirectories: Put each low-level dump in a subdirectory named
      after its module (`--xla_jf_dump_use_subdirectories`).
    llo_filter: Low-level dumps to produce, by module name
      (`--xla_jf_dump_to_filter`). Empty means all.
    llo_pass_label_regex: Low-level passes to dump, by label
      (`--xla_jf_dump_llo_pass_label_regex`). Empty means the default.
    llo_only_matching_hlo: Dump only the low-level code of HLO that matches this
      value (`--xla_jf_dump_only_matching_hlo`). Empty means the default.
    llo_category_filter: Comma-separated low-level dump categories to produce
      (`--xla_jf_dump_category_filter`). Empty means the default.
    mosaic_debug_info: Add debug info to Mosaic dumps and source annotations to
      the low-level code of Mosaic kernels
      (`--xla_mosaic_enable_dump_debug_info`,
      `--xla_mosaic_enable_llo_source_annotations`).
  """

  layers: _Set[str] = ALL_LAYERS
  hlo_as_text: bool = False
  hlo_as_proto: bool = False
  hlo_pass_re: str = ""
  llo_use_subdirectories: bool = False
  llo_filter: str = ""
  llo_pass_label_regex: str = ""
  llo_only_matching_hlo: str = ""
  llo_category_filter: str = ""
  mosaic_debug_info: bool = False

  def __post_init__(self):
    """Checks the options.

    Raises:
      ValueError: If a layer is unknown, or a value holds whitespace, which the
        TPU runtime cannot read from `LIBTPU_INIT_ARGS`.
    """
    unknown = set(self.layers) - ALL_LAYERS
    if unknown:
      raise ValueError(
          f"unknown dump layers {sorted(unknown)}, expected some of"
          f" {sorted(ALL_LAYERS)}"
      )
    for name, value in (
        ("hlo_pass_re", self.hlo_pass_re),
        ("llo_filter", self.llo_filter),
        ("llo_pass_label_regex", self.llo_pass_label_regex),
        ("llo_only_matching_hlo", self.llo_only_matching_hlo),
        ("llo_category_filter", self.llo_category_filter),
    ):
      if _WHITESPACE_RE.search(value):
        raise ValueError(f"DumpOptions.{name} holds whitespace: {value!r}")

  def flags(self, root: str) -> tuple[list[str], list[str]]:
    """Returns the `XLA_FLAGS` and `LIBTPU_INIT_ARGS` flags for `root`.

    Args:
      root: The absolute dump directory.
    """
    xla_flags: list[str] = []
    libtpu_flags: list[str] = []
    if HLO_SUBDIR in self.layers:
      xla_flags.append(f"--xla_dump_to={os.path.join(root, HLO_SUBDIR)}")
      if self.hlo_as_text:
        xla_flags.append("--xla_dump_hlo_as_text=true")
      if self.hlo_as_proto:
        xla_flags.append("--xla_dump_hlo_as_proto=true")
      if self.hlo_pass_re:
        xla_flags.append(f"--xla_dump_hlo_pass_re={self.hlo_pass_re}")
    if LLO_SUBDIR in self.layers:
      libtpu_flags.append(f"--xla_jf_dump_to={os.path.join(root, LLO_SUBDIR)}")
      if self.llo_use_subdirectories:
        libtpu_flags.append("--xla_jf_dump_use_subdirectories=true")
      for flag, value in (
          ("--xla_jf_dump_to_filter", self.llo_filter),
          ("--xla_jf_dump_llo_pass_label_regex", self.llo_pass_label_regex),
          ("--xla_jf_dump_only_matching_hlo", self.llo_only_matching_hlo),
          ("--xla_jf_dump_category_filter", self.llo_category_filter),
      ):
        if value:
          libtpu_flags.append(f"{flag}={value}")
    if MOSAIC_SUBDIR in self.layers:
      libtpu_flags.append(
          f"--xla_mosaic_dump_to={os.path.join(root, MOSAIC_SUBDIR)}"
      )
    if self.mosaic_debug_info:
      libtpu_flags.extend([
          "--xla_mosaic_enable_dump_debug_info=true",
          "--xla_mosaic_enable_llo_source_annotations=true",
      ])
    return xla_flags, libtpu_flags


def _split_flag(flag: str) -> tuple[str, str | None]:
  """Splits `--name=value` into the name and the value, None if no `=`."""
  name, sep, value = flag.lstrip("-").partition("=")
  return name, (value if sep else None)


def _normalized(value: str | None) -> str:
  """Returns a flag value in a form where equal values compare equal.

  A flag with no value is a true boolean. Surrounding whitespace and quotes do
  not count, and boolean words are compared without case.

  Args:
    value: The value, or None for a flag given without one.
  """
  if value is None:
    return "true"
  text = value.strip()
  if len(text) >= 2 and text[0] == text[-1] == '"':
    text = text[1:-1].strip()
  return text.lower() if text.lower() in _BOOL_VALUES else text


def _parse_flags(current: str) -> list[list[str]]:
  """Splits a flag string into flags, each a list of its tokens.

  A flag is `--name=value`, `--name`, or `--name value`: a token that does
  not start with `-` is the value of the flag before it.

  Args:
    current: The flag string.

  Returns:
    The flags in order. Each is the list of its tokens: one token, or two for
    the `--name value` form.
  """
  tokens = _TOKEN_RE.findall(current)
  groups: list[list[str]] = []
  i = 0
  while i < len(tokens):
    token = tokens[i]
    if (
        token.startswith("-")
        and "=" not in token
        and i + 1 < len(tokens)
        and not tokens[i + 1].startswith("-")
    ):
      groups.append([token, tokens[i + 1]])
      i += 2
    else:
      groups.append([token])
      i += 1
  return groups


def _group_value(group: _Sequence[str]) -> str | None:
  """Returns the value of a flag parsed by `_parse_flags`."""
  if len(group) == 2:
    return group[1]
  return _split_flag(group[0])[1]


def _merge_flags(current: str, extra: _Sequence[str], env_name: str) -> str:
  """Adds flags to a flag string. The added value wins over an existing one.

  A flag already present with the same value is not repeated. A flag present
  with another value is replaced, with a warning.

  Args:
    current: The flag string, for example the inherited `XLA_FLAGS`.
    extra: Flags to add, each `--name=value`.
    env_name: The variable's name, for the warning.

  Returns:
    The new flag string, or `current` unchanged if no flag changes.
  """
  groups = _parse_flags(current)
  changed = False
  for flag in extra:
    name, value = _split_flag(flag)
    wanted = _normalized(value)
    matches = [
        i for i, group in enumerate(groups) if _split_flag(group[0])[0] == name
    ]
    if matches and all(
        _normalized(_group_value(groups[i])) == wanted for i in matches
    ):
      continue
    if matches:
      logging.warning(
          "Replacing %s in %s with %s",
          " ".join(" ".join(groups[i]) for i in matches),
          env_name,
          flag,
      )
      groups[matches[0]] = [flag]
      for i in reversed(matches[1:]):
        del groups[i]
    else:
      groups.append([flag])
    changed = True
  if not changed:
    return current
  return " ".join(" ".join(group) for group in groups)


def flag_env(
    dump_dir: str,
    llo_debug_info: bool,
    base_env: _Mapping[str, str],
    *,
    options: DumpOptions | None = None,
    llo_analysis: bool = False,
) -> dict[str, str]:
  """Returns the flag variables to set for one worker.

  The values extend the ones in `base_env`, so flags that the caller exported
  are kept. A flag that `base_env` already sets to another value gets the
  engine's value.

  Args:
    dump_dir: Directory for this worker's compiler dumps. Empty means no dumps.
      HLO goes to `hlo/`, the TPU low-level dump to `llo/` and Mosaic to
      `mosaic/` under it. It must not hold whitespace: the TPU runtime splits
      `LIBTPU_INIT_ARGS` on spaces and does not read quotes.
    llo_debug_info: Also register low-level debug info with the profiler, and
      record the bundle dependency indices (`LLO_DEBUG_INFO_FLAGS`).
    base_env: The environment the worker would otherwise inherit. Pass the real
      one, so flags it already holds are not repeated.
    options: Which layers to dump and which filters to apply. None means all
      layers and no filters.
    llo_analysis: Also turn on everything a full low-level analysis needs
      (`LLO_ANALYSIS_XLA_FLAGS`, `LLO_ANALYSIS_LIBTPU_FLAGS`).

  Returns:
    The variables to set, `XLA_FLAGS` and `LIBTPU_INIT_ARGS`, holding only the
    ones that change. Empty if there is nothing to add.

  Raises:
    ValueError: If `dump_dir` holds whitespace.
  """
  xla_flags: list[str] = []
  libtpu_flags: list[str] = []
  if dump_dir:
    root = os.path.abspath(dump_dir)
    if _WHITESPACE_RE.search(root):
      raise ValueError(
          f"dump directory {root!r} holds whitespace, which"
          f" {LIBTPU_INIT_ARGS_ENV} cannot hold: the TPU runtime splits it on"
          " spaces and does not read quotes"
      )
    xla_flags, libtpu_flags = (options or DumpOptions()).flags(root)
  if llo_analysis:
    xla_flags.extend(LLO_ANALYSIS_XLA_FLAGS)
    libtpu_flags.extend(LLO_ANALYSIS_LIBTPU_FLAGS)
  elif llo_debug_info:
    libtpu_flags.extend(LLO_DEBUG_INFO_FLAGS)

  env: dict[str, str] = {}
  for name, extra in (
      (XLA_FLAGS_ENV, xla_flags),
      (LIBTPU_INIT_ARGS_ENV, libtpu_flags),
  ):
    if not extra:
      continue
    current = base_env.get(name, "")
    updated = _merge_flags(current, extra, name)
    if updated != current:
      env[name] = updated
  return env


def apply_in_process_flags(flags: _Sequence[str]) -> list[str]:
  """Sets compiler flags in this process's command-line flag registry.

  A process that links the TPU compiler itself reads its flags from the absl
  flag registry, not from `LIBTPU_INIT_ARGS`. This sets each flag in `flags`
  that the registry defines. Flags it does not define are skipped, so this is
  a no-op where the compiler is loaded as a plugin.

  Args:
    flags: Flags such as `--name=value`. A flag without a value is set to true.

  Returns:
    The flags that were set. Empty if absl is not installed.
  """
  try:
    absl_flags = importlib.import_module("absl.flags")
  except ImportError:
    return []
  registry = absl_flags.FLAGS
  applied_flags: list[str] = []
  for flag in flags:
    name, value = _split_flag(flag)
    if name not in registry:
      continue
    try:
      registry[name].parse(_normalized(value))
    except (absl_flags.Error, ValueError) as e:
      logging.warning("Cannot set %s in this process: %s", flag, e)
      continue
    applied_flags.append(flag)
  return applied_flags


def block_dump_dir(
    task_dir: str, role: str, block: int, rank: int | None = None
) -> str:
  """Returns the dump directory for one child process of a task.

  Each role, block and rank of a task gets its own directory, so the numbered
  dump files of one child do not overwrite those of another.

  Args:
    task_dir: The task's dump directory, from `task_dump_dir`. Empty means no
      dumps.
    role: The child's role, for example `reference`. It must be a safe path
      component: letters, digits, `_`, `.` and `-`, not starting with `.`, `_`
        or `-`.
    block: The block number, from 0.
    rank: The process rank within the block, from 0. None for a child that runs
      alone.

  Returns:
    `<task_dir>/<role>_b<block>`, with `_r<rank>` added if `rank` is
    given, or an empty string if `task_dir` is empty.

  Raises:
    ValueError: If `role` is not a safe path component, or `block` or `rank`
      is negative.
  """
  if not task_dir:
    return ""
  if not _SAFE_NAME_RE.fullmatch(role):
    raise ValueError(f"role {role!r} is not a safe directory name")
  for label, number in (("block", block), ("rank", rank)):
    if number is not None and (isinstance(number, bool) or number < 0):
      raise ValueError(
          f"{label} must be a non-negative integer, got {number!r}"
      )
  name = f"{role}_b{block}" if rank is None else f"{role}_b{block}_r{rank}"
  return os.path.join(task_dir, name)


def inputs_dump_dir(task_dir: str) -> str:
  """Returns the dump directory of the child that builds a task's inputs.

  Args:
    task_dir: The task's dump directory. Empty means no dumps.

  Returns:
    `<task_dir>/inputs`, or an empty string if `task_dir` is empty.
  """
  return os.path.join(task_dir, INPUTS_ROLE) if task_dir else ""


def task_dump_dir(dump_root: str, output_root: str, task_dir: str) -> str:
  """Returns the dump directory for one task.

  The task's path below the run's output root is repeated below the dump
  root, so each `(item, config)` task gets its own directory.

  Args:
    dump_root: Root of all dumps of the run. Empty means no dumps.
    output_root: Root of the run's outputs.
    task_dir: The task's output directory, under `output_root`.

  Returns:
    The task's dump directory, or an empty string if `dump_root` is empty.

  Raises:
    ValueError: If `task_dir` is not under `output_root`, after symlinks are
      resolved.
  """
  if not dump_root:
    return ""
  # Resolve symlinks, so a link inside `output_root` cannot point the task
  # outside it.
  relative = os.path.relpath(
      os.path.realpath(task_dir), os.path.realpath(output_root)
  )
  if relative == os.pardir or relative.startswith(os.pardir + os.sep):
    raise ValueError(f"task dir {task_dir!r} is not under {output_root!r}")
  root = os.path.abspath(dump_root)
  return root if relative == os.curdir else os.path.join(root, relative)


@contextlib.contextmanager
def applied(
    environ: _MutableMapping[str, str],
    dump_dir: str,
    llo_debug_info: bool,
    *,
    options: DumpOptions | None = None,
    llo_analysis: bool = False,
) -> collections.abc.Iterator[dict[str, str]]:
  """Sets the flag variables in `environ` for the duration of the block.

  For a run in this process (`--in_process`), where there is no worker to
  give its own environment. The framework reads the variables only when it
  first initializes, so this has an effect only if that happens inside the
  block.

  Args:
    environ: Environment to change, normally `os.environ`.
    dump_dir: As for `flag_env`.
    llo_debug_info: As for `flag_env`.
    options: As for `flag_env`.
    llo_analysis: As for `flag_env`.

  Yields:
    The variables that were set.
  """
  changes = flag_env(
      dump_dir,
      llo_debug_info,
      environ,
      options=options,
      llo_analysis=llo_analysis,
  )
  previous = {name: environ.get(name) for name in changes}
  environ.update(changes)
  try:
    yield changes
  finally:
    for name, value in previous.items():
      if value is None:
        environ.pop(name, None)
      else:
        environ[name] = value
