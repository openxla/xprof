"""CLI for XProf tools."""

from collections.abc import Callable, Collection, MutableMapping, Sequence
import dataclasses
import functools
import importlib
import inspect
import json
import logging
import os
import pathlib
import re
import sys
import traceback
from typing import Any

from absl import app
from absl import flags
import fire

from xprof.cli.internal import decorators
from xprof.cli.internal import remote_trace
from xprof.cli.internal import trace_selection

_RpcException = None
_get_application_error_code = None


class _LazyTool:
  """Lazy callable wrapper that defers importing the target module."""

  def __init__(self, module_name: str, func_name: str):
    self._module_name = module_name
    self._func_name = func_name
    self._target = None
    self.__name__ = func_name

  def _load(self):
    if self._target is None:
      module = importlib.import_module(self._module_name)
      self._target = getattr(module, self._func_name)
    return self._target

  def __call__(self, *args, **kwargs):
    return self._load()(*args, **kwargs)

  @property
  def __doc__(self):  # pyrefly: ignore[bad-override]
    return getattr(self._load(), "__doc__", "")

  @property
  def __wrapped__(self):
    return self._load()

  @property
  def __signature__(self):
    return inspect.signature(self._load())

  @property
  def _reads_local_trace(self) -> bool:
    return getattr(self._load(), "_reads_local_trace", True)


class _LazyModuleProxy:
  """Lazy module proxy that yields _LazyTool instances upon attribute access."""

  def __init__(self, module_name: str):
    self._module_name = module_name

  def __getattr__(self, func_name: str) -> Any:
    return _LazyTool(self._module_name, func_name)


class _LazyWrappedTool:
  """Defers _wrap_with_logdir until the subcommand is actually invoked or inspected."""

  def __init__(
      self,
      tool_func: Callable[..., Any],
      accepts_compiler_dump_dir: bool = False,
  ):
    self._tool_func = tool_func
    self._accepts_compiler_dump_dir = accepts_compiler_dump_dir
    self._wrapped = None
    self.__name__ = getattr(tool_func, "__name__", "")

  @property
  def __doc__(self):  # pyrefly: ignore[bad-override]
    return getattr(self._tool_func, "__doc__", "")

  def _get_wrapped(self):
    if self._wrapped is None:
      self._wrapped = _wrap_with_logdir(
          self._tool_func,
          accepts_compiler_dump_dir=self._accepts_compiler_dump_dir,
      )
    return self._wrapped

  def __call__(self, *args, **kwargs):
    return self._get_wrapped()(*args, **kwargs)

  def __get__(self, instance: Any, owner: Any = None) -> "_LazyWrappedTool":
    # Class and instance access both return the tool itself, as with
    # `staticmethod`. `staticmethod` is not used because it copies `__doc__`
    # when the class is built, which loads every tool module at import time.
    del instance, owner
    return self

  @property
  def __signature__(self):
    return inspect.signature(self._get_wrapped())


server = _LazyModuleProxy("xprof.server")
xprof_data = _LazyModuleProxy("xprof.cli.internal.xprof_data")
hlo_tools = _LazyModuleProxy("xprof.cli.internal.oss.hlo_tools")
xplane_tools = _LazyModuleProxy("xprof.cli.internal.oss.xplane_tools")
xprof_client = _LazyModuleProxy("xprof.cli.internal.oss.xprof_client")
analyze_async_overlap_tool = _LazyModuleProxy(
    "xprof.cli.tools.analyze_async_overlap_tool"
)
check_host_boundness_tool = _LazyModuleProxy(
    "xprof.cli.tools.check_host_boundness_tool"
)
detect_layout_mismatch_copies_tool = _LazyModuleProxy(
    "xprof.cli.tools.detect_layout_mismatch_copies_tool"
)
detect_unfused_reshapes_tool = _LazyModuleProxy(
    "xprof.cli.tools.detect_unfused_reshapes_tool"
)
detect_unfused_updates_tool = _LazyModuleProxy(
    "xprof.cli.tools.detect_unfused_updates_tool"
)
detect_unnecessary_convert_dynamic_scale_tool = _LazyModuleProxy(
    "xprof.cli.tools.detect_unnecessary_convert_dynamic_scale_tool"
)
detect_unnecessary_convert_reduce_tool = _LazyModuleProxy(
    "xprof.cli.tools.detect_unnecessary_convert_reduce_tool"
)
events_db_info_tool = _LazyModuleProxy("xprof.cli.tools.events_db_info_tool")
events_db_top_ops_tool = _LazyModuleProxy(
    "xprof.cli.tools.events_db_top_ops_tool"
)
get_hlo_stats_tool = _LazyModuleProxy("xprof.cli.tools.get_hlo_stats_tool")
get_kernel_stats_tool = _LazyModuleProxy(
    "xprof.cli.tools.get_kernel_stats_tool"
)
get_kpi_metrics_tool = _LazyModuleProxy(
    "xprof.cli.tools.get_kpi_metrics_tool"
)
get_llo_analysis_tool = _LazyModuleProxy(
    "xprof.cli.tools.get_llo_analysis_tool"
)
get_llo_debug_string_tool = _LazyModuleProxy(
    "xprof.cli.tools.get_llo_debug_string_tool"
)
get_memory_profile_tool = _LazyModuleProxy(
    "xprof.cli.tools.get_memory_profile_tool"
)
get_overview_tool = _LazyModuleProxy("xprof.cli.tools.get_overview_tool")
get_peak_allocations_tool = _LazyModuleProxy(
    "xprof.cli.tools.get_peak_allocations_tool"
)
get_perf_counters_tool = _LazyModuleProxy(
    "xprof.cli.tools.get_perf_counters_tool"
)
get_roofline_model_tool = _LazyModuleProxy(
    "xprof.cli.tools.get_roofline_model_tool"
)
get_step_trace_tool = _LazyModuleProxy("xprof.cli.tools.get_step_trace_tool")
get_time_breakdown_tool = _LazyModuleProxy(
    "xprof.cli.tools.get_time_breakdown_tool"
)
get_top_hlo_ops_tool = _LazyModuleProxy(
    "xprof.cli.tools.get_top_hlo_ops_tool"
)
get_utilization_viewer_tool = _LazyModuleProxy(
    "xprof.cli.tools.get_utilization_viewer_tool"
)
install_skills_tool = _LazyModuleProxy("xprof.cli.tools.install_skills_tool")
diff_sessions_tool = _LazyModuleProxy(
    "xprof.cli.tools.oss.diff_sessions_tool"
)
events_db_tool = _LazyModuleProxy("xprof.cli.tools.oss.events_db_tool")
get_graph_viewer_tool = _LazyModuleProxy(
    "xprof.cli.tools.oss.get_graph_viewer_tool"
)
get_kernel_utilization_tool = _LazyModuleProxy(
    "xprof.cli.tools.oss.get_kernel_utilization_tool"
)
llo_static_analysis_tool = _LazyModuleProxy(
    "xprof.cli.tools.oss.llo_static_analysis_tool"
)
upload_trace_tool = _LazyModuleProxy("xprof.cli.tools.oss.upload_trace_tool")

# Compiler dump directories produced by --xla_jf_dump_to contain only text
# artifacts and never XPlane/XSpace protos, so `_wrap_with_logdir` must accept
# such a directory instead of requiring a trace file. These patterns mirror the
# ones parsed by `llo_static_analysis_tool._analyze_compiler_dump_dir`.
_COMPILER_DUMP_GLOBS = (
    "*-register-pressure.txt",
    "*-memory-space-assignment-*info.txt",
    "*-per-bundle-utilization.txt",
)

# CLI subcommands that accept a compiler dump directory in addition to a trace.
_COMPILER_DUMP_TOOL_NAMES = frozenset({
    "get_llo_dump_analysis",
    "get_llo_static_analysis",
})


def _get_device_time_attribution(
    session_id: str,
    host: str = "",
    include_summary: bool = True,
) -> str:
  """Returns per-line disjoint-interval device time attribution and kernel stats."""
  del host
  return get_kernel_stats_tool.get_kernel_stats(
      session_id=session_id,
      include_summary=include_summary,
      # `get_kernel_stats_tool` is a lazy proxy whose attributes are callables,
      # so the ALL_DEVICES constant is not read through it here.
      device_to_use="all",
  )


def cli_main() -> dict[str, Any]:
  """Initializes the CLI and returns the available tools.

  Returns:
    A dictionary of tool names to functions.
  """
  return {
      # 48 Core Tools (Available in every build):
      # keep-sorted start
      "aggregate_xplane_events": xplane_tools.aggregate_xplane_events,
      "analyze_async_overlap": analyze_async_overlap_tool.analyze_async_overlap,
      "check_host_boundness": check_host_boundness_tool.check_host_boundness,
      "check_kernel_profiling": xplane_tools.inspect_capture,
      "compute_utilization": get_kernel_utilization_tool.get_kernel_utilization,
      "detect_layout_mismatch_copies": (
          detect_layout_mismatch_copies_tool.detect_layout_mismatch_copies
      ),
      "detect_unfused_reshapes": (
          detect_unfused_reshapes_tool.detect_unfused_reshapes
      ),
      "detect_unfused_updates": (
          detect_unfused_updates_tool.detect_unfused_updates
      ),
      "detect_unnecessary_convert_dynamic_scale": (
          detect_unnecessary_convert_dynamic_scale_tool.detect_unnecessary_convert_dynamic_scale
      ),
      "detect_unnecessary_convert_reduce": (
          detect_unnecessary_convert_reduce_tool.detect_unnecessary_convert_reduce
      ),
      "diff_sessions": diff_sessions_tool.diff_sessions,
      "events_db_info": events_db_info_tool.events_db_info,
      "events_db_top_ops": events_db_top_ops_tool.events_db_top_ops,
      "export_json": xprof_data.get_profile_summary,
      "get_device_information": xprof_data.get_device_information,
      "get_device_time_attribution": _get_device_time_attribution,
      "get_graph_viewer": get_graph_viewer_tool.get_graph_viewer,
      "get_hlo_module_content": hlo_tools.get_hlo_module_content,
      "get_hlo_neighborhood": hlo_tools.get_hlo_neighborhood,
      "get_hlo_op_profile": xprof_data.get_hlo_op_profile,
      "get_hlo_stats": get_hlo_stats_tool.get_hlo_stats,
      "get_hlo_text": hlo_tools.get_hlo_text,
      "get_hosts": xprof_data.get_hosts,
      "get_kernel_stats": get_kernel_stats_tool.get_kernel_stats,
      "get_kernel_utilization": (
          get_kernel_utilization_tool.get_kernel_utilization
      ),
      "get_kpi_metrics": get_kpi_metrics_tool.get_kpi_metrics,
      "get_llo_analysis": get_llo_analysis_tool.get_llo_analysis,
      "get_llo_debug_string": get_llo_debug_string_tool.get_llo_debug_string,
      "get_llo_dump_analysis": llo_static_analysis_tool.get_llo_static_analysis,
      "get_llo_static_analysis": (
          llo_static_analysis_tool.get_llo_static_analysis
      ),
      "get_memory_profile": get_memory_profile_tool.get_memory_profile,
      "get_overview": get_overview_tool.get_overview,
      "get_peak_allocations": get_peak_allocations_tool.get_peak_allocations,
      "get_perf_counters": get_perf_counters_tool.get_perf_counters,
      "get_profile_summary": xprof_data.get_profile_summary,
      "get_roofline_model": get_roofline_model_tool.get_roofline_model,
      "get_step_trace": get_step_trace_tool.get_step_trace,
      "get_time_breakdown": get_time_breakdown_tool.get_time_breakdown,
      "get_top_hlo_ops": get_top_hlo_ops_tool.get_top_hlo_ops,
      "get_utilization_viewer": (
          get_utilization_viewer_tool.get_utilization_viewer
      ),
      "get_xspace_proto": xplane_tools.get_xspace_proto,
      "inspect_capture": xplane_tools.inspect_capture,
      "install_skills": install_skills_tool.install_skills,
      "list_hlo_modules": hlo_tools.list_hlo_modules,
      "list_xplane_events": xplane_tools.list_xplane_events,
      "list_xplane_lines": xplane_tools.inspect_capture,
      "query_hlo_graph": hlo_tools.query_hlo_graph,
      "upload_trace": upload_trace_tool.upload_trace,
      # keep-sorted end
      # 2 Tools Gated in the Open-Source Build:
      "create_events_db": events_db_tool.create_events_db,
      "query_events_db": events_db_tool.query_events_db,
  }


def _is_oss() -> bool:
  """Returns True if running in OSS."""
  return True


_SPILL_THRESHOLD_BYTES = 10 * 1024 * 1024

# Names of the parameters that hold the session (run directory or trace path).
_SESSION_PARAM_NAMES = ("source", "session_id")

# Parameter kinds that Fire can populate from a positional CLI argument.
_POSITIONAL_KINDS = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)


def _stage_oss_inputs(
    logdir: str | None,
    args: list[Any],
    kwargs: dict[str, Any],
    session_value: Any,
    session_pos: int | None,
    session_param_name: str | None,
    positional_names: Sequence[str],
) -> tuple[str | None, Any]:
  """Copies remote (gs://) inputs to a local cache in the open-source build.

  The local trace client of the open-source build reads traces with local file
  APIs only. This function copies remote inputs to a local cache. When the
  session changes, it writes the local session back to the argument that holds
  it in `args` or `kwargs`.

  Args:
    logdir: The `--logdir` value, or None.
    args: The positional arguments of the tool. Changed in place.
    kwargs: The keyword arguments of the tool. Changed in place.
    session_value: The session value that the wrapper found.
    session_pos: The index of the session argument in `args`, or None.
    session_param_name: The name of the session parameter that the wrapper made
      optional, or None.
    positional_names: The names of the positional parameters of the tool.

  Returns:
    The local logdir (None if there is no log directory to use) and the
    session value to use.
  """
  stage_session = session_value
  stage_pos = session_pos
  stage_key = None
  # When no session parameter was made optional and the first positional
  # parameter is not a session parameter, `session_value` is `args[0]`, which is
  # not a session. Do not stage it.
  first_is_session = bool(positional_names) and (
      positional_names[0] in _SESSION_PARAM_NAMES
  )
  non_session_first = (
      session_param_name is None
      and session_pos is None
      and bool(positional_names)
      and not first_is_session
  )
  if non_session_first:
    stage_session = None
  # Search the session slots when the session found so far is empty. Fire
  # passes a flag such as `--session_id` positionally when the parameter is
  # positional.
  if stage_session in (None, ""):
    for name in _SESSION_PARAM_NAMES:
      if kwargs.get(name) not in (None, ""):
        stage_key = name
        stage_pos = None
        stage_session = kwargs[name]
        break
      if name in positional_names:
        index = positional_names.index(name)
        if index < len(args) and args[index] not in (None, ""):
          stage_pos = index
          stage_session = args[index]
          break
  found = stage_key is not None or stage_pos != session_pos
  # Without a found session slot, keep the wrapper's value unchanged.
  found_value = stage_session if found else session_value
  # Fire parses an all-digit run name as a number.
  if isinstance(stage_session, (int, float)) and not isinstance(
      stage_session, bool
  ):
    stage_session = str(stage_session)
  staged = remote_trace.stage_inputs(logdir, stage_session)
  if staged.session == stage_session:
    # Return the session that was found in another slot, so that the caller
    # does not replace it with the log directory.
    return staged.logdir, found_value
  if stage_pos is not None:
    args[stage_pos] = staged.session
  elif stage_key is not None:
    kwargs[stage_key] = staged.session
  elif session_param_name is not None and session_param_name in kwargs:
    kwargs[session_param_name] = staged.session
  elif args:
    args[0] = staged.session
  return staged.logdir, staged.session


def _wrap_with_logdir(
    tool_func: Callable[..., Any], accepts_compiler_dump_dir: bool = False
):
  """Wraps a tool to natively accept logdir and bypass_cache in Fire.

  Args:
    tool_func: The tool function to wrap.
    accepts_compiler_dump_dir: Whether a directory holding only --xla_jf_dump_to
      text artifacts (no XPlane/XSpace protos) is valid input.

  Returns:
    The wrapped tool function.
  """
  sig = inspect.signature(tool_func)
  session_id_param = sig.parameters.get("session_id")
  session_id_optional = (
      session_id_param is not None
      and session_id_param.default is not inspect.Parameter.empty
  )
  target_func = getattr(tool_func, "__wrapped__", tool_func)
  reads_local_trace = getattr(
      tool_func,
      "_reads_local_trace",
      getattr(target_func, "_reads_local_trace", True),
  )

  params = []
  kwargs_param = None
  for p in sig.parameters.values():
    if p.kind == inspect.Parameter.VAR_KEYWORD:
      kwargs_param = p
    else:
      params.append(p)

  # `--logdir=<path>` on its own is a documented, complete invocation: the
  # wrapper body below derives `session_id` from `logdir`. Fire validates the
  # call against `wrapper.__signature__` *before* that body runs, so leaving
  # `session_id` required there makes Fire reject `--logdir=<path>` with a
  # misleading "received no value for the required argument: session_id".
  # Relax it to a None default so the derivation is reachable, then enforce
  # the real requirement at runtime in `wrapper`. Only tools that read a local
  # trace derive the session from `--logdir`, so leave the others unchanged.
  session_param_index = None
  if reads_local_trace:
    session_param_index = next(
        (
            i
            for i, param in enumerate(params)
            if param.name in _SESSION_PARAM_NAMES
            and param.kind in _POSITIONAL_KINDS
            and param.default is inspect.Parameter.empty
        ),
        None,
    )
  # Only safe when every later positional already has a default; otherwise
  # `Signature.replace` would raise on a non-default following a default.
  if session_param_index is not None and all(
      param.default is not inspect.Parameter.empty
      for param in params[session_param_index + 1 :]
      if param.kind in _POSITIONAL_KINDS
  ):
    session_param_name = params[session_param_index].name
    params[session_param_index] = params[session_param_index].replace(
        default=None
    )
  else:
    session_param_name = None

  if "logdir" not in sig.parameters:
    params.append(
        inspect.Parameter(
            "logdir",
            inspect.Parameter.KEYWORD_ONLY,
            default=None,
            annotation=str | None,
        )
    )
  if "bypass_cache" not in sig.parameters:
    params.append(
        inspect.Parameter(
            "bypass_cache",
            inspect.Parameter.KEYWORD_ONLY,
            default=False,
            annotation=bool,
        )
    )

  selector = None
  if reads_local_trace:
    selector = trace_selection.TraceSelector(
        getattr(tool_func, "__name__", ""), sig, xprof_client.get_client
    )
    params = selector.extend_params(params)

  if kwargs_param is not None:
    params.append(kwargs_param)

  @functools.wraps(tool_func)
  def wrapper(
      *args,
      logdir: str | None = None,
      **kwargs,
  ):
    if isinstance(logdir, bool):
      raise fire.core.FireError("The --logdir flag requires a value.")

    if reads_local_trace:
      # Fire binds every parameter of the synthesized signature and passes the
      # defaults *positionally*, so `args` arrives as e.g. `(None, False)` even
      # for a bare `xprof <tool>`. Resolve the session argument by name rather
      # than treating a non-empty `args` as "the user supplied one".
      args = list(args)
      positional_names = [
          param.name
          for param in sig.parameters.values()
          if param.kind in _POSITIONAL_KINDS
      ]
      session_pos = None
      if (
          session_param_name is not None
          and session_param_name in positional_names
      ):
        index = positional_names.index(session_param_name)
        if index < len(args):
          session_pos = index

      if session_pos is not None:
        session_value = args[session_pos]
      elif session_param_name is not None:
        session_value = kwargs.get(session_param_name)
      else:
        session_value = args[0] if args else None

      # Reject an empty session_id, positional or named, unless the tool makes
      # it optional (e.g. llo_load, which can read a local file instead). Fire
      # passes defaults positionally, so an optional one arrives as
      # args[0] = "". `None` only means "not supplied", and may still be
      # satisfied from `--logdir` below, so these checks must not collapse
      # `None` and `""` into a single falsy case.
      if not session_id_optional:
        keyword_session = kwargs.get("session_id")
        if (isinstance(session_value, str) and not session_value) or (
            isinstance(keyword_session, str) and not keyword_session
        ):
          raise ValueError("session_id cannot be an empty string.")

      # The synthesized signature no longer marks the session argument as
      # required (so `--logdir` alone can reach the derivation below), so Fire
      # will happily dispatch a bare `xprof <subcommand>`. Re-impose the real
      # requirement here rather than letting the tool fail deeper with a less
      # actionable error.
      if (
          session_param_name is not None
          and session_value is None
          and logdir is None
      ):
        raise fire.core.FireError(
            f"Missing required argument: {session_param_name}. Pass it"
            " positionally (e.g. `xprof"
            f" {getattr(tool_func, '__name__', 'TOOL')}"
            " <logdir_or_session_id>`) or supply --logdir=<path>."
        )

      if _is_oss():
        logdir, session_value = _stage_oss_inputs(
            logdir,
            args,
            kwargs,
            session_value,
            session_pos,
            session_param_name,
            positional_names,
        )

      target_path = None
      if logdir is not None:
        target_path = str(logdir)
      elif session_value is not None and "session_id" in sig.parameters:
        first_arg = session_value
        if isinstance(first_arg, str) and (
            "/" in first_arg or "\\" in first_arg or "." in first_arg
        ):
          target_path = first_arg

      if target_path is not None:
        if (
            "destination" not in sig.parameters
            and "run_name" not in sig.parameters
        ):
          skip_local_check = target_path.startswith("gs://")
          if not skip_local_check:
            p = pathlib.Path(target_path).expanduser()
            if not p.exists():
              raise FileNotFoundError(
                  f"Trace path '{target_path}' does not exist."
              )
            if p.is_dir():
              has_trace = any(p.glob("**/*.xplane.pb")) or any(
                  p.glob("**/*.xspace.pb")
              )
              if not has_trace and accepts_compiler_dump_dir:
                has_trace = any(
                    any(p.glob(f"**/{pattern}"))
                    for pattern in _COMPILER_DUMP_GLOBS
                )
              if not has_trace:
                if accepts_compiler_dump_dir:
                  raise FileNotFoundError(
                      "No .xplane.pb or .xspace.pb trace files and no"
                      " --xla_jf_dump_to text artifacts found in directory"
                      f" '{target_path}' (DATA_ABSENT)."
                  )
                raise FileNotFoundError(
                    "No .xplane.pb or .xspace.pb files found in directory"
                    f" '{target_path}' (DATA_ABSENT)."
                )
        if logdir is not None:
          xprof_client.get_client().set_logdir(str(logdir))
          # Write the derived value back into whichever channel Fire used: it
          # binds the session argument positionally when the tool declares it
          # as a positional parameter, and by keyword otherwise.
          if session_value is None:
            if session_pos is not None:
              args[session_pos] = str(logdir)
            elif "session_id" in sig.parameters:
              kwargs["session_id"] = str(logdir)
            elif "source" in sig.parameters:
              kwargs["source"] = str(logdir)

    args_list = list(args)
    for i, p in enumerate(sig.parameters.values()):
      if i < len(args_list) and p.name in {
          "session_id",
          "source",
          "baseline_session_id",
          "candidate_session_id",
          "optimized_session_id",
          "program_id",
          "run_name",
          "module_name",
          "instruction_name",
          "func_name",
          "kernel_name",
          "kernel_regex",
          "dump_dir",
          "host_name",
          "host",
      }:
        if isinstance(args_list[i], (int, float)):
          args_list[i] = str(args_list[i])
    args = tuple(args_list)

    for k in (
        "session_id",
        "source",
        "baseline_session_id",
        "candidate_session_id",
        "optimized_session_id",
        "program_id",
        "run_name",
        "module_name",
        "instruction_name",
        "func_name",
        "kernel_name",
        "kernel_regex",
        "dump_dir",
        "host_name",
        "host",
    ):
      if k in kwargs and isinstance(kwargs[k], (int, float)):
        kwargs[k] = str(kwargs[k])

    if "bypass_cache" not in sig.parameters:
      if not (
          hasattr(tool_func, "__wrapped__")
          or getattr(tool_func, "_is_cached", False)
          or kwargs_param is not None
      ):
        kwargs.pop("bypass_cache", None)

    capture = None
    if selector is not None:
      args, kwargs, capture = selector.resolve(args, kwargs)

    res = tool_func(*args, **kwargs)

    # Enforce volume spill guard (X-6) if output exceeds 10 MB.
    if isinstance(res, (str, bytes)):
      byte_len = (
          len(res) if isinstance(res, bytes) else len(res.encode("utf-8"))
      )
      if byte_len > _SPILL_THRESHOLD_BYTES:
        import tempfile  # pylint: disable=g-import-not-at-top

        tool_name_safe = getattr(tool_func, "__name__", "output")
        text_sample = (
            res[:128].decode("utf-8", errors="ignore").lstrip()
            if isinstance(res, bytes)
            else res[:128].lstrip()
        )
        if text_sample.startswith(("{", "[")):
          ext = ".json"
        elif text_sample.lower().startswith(("<!doctype", "<html")):
          ext = ".html"
        else:
          ext = ".txt"
        if isinstance(res, bytes):
          with tempfile.NamedTemporaryFile(
              mode="wb",
              delete=False,
              prefix=f"xprof_spill_{tool_name_safe}_",
              suffix=ext,
          ) as f:
            f.write(res)
            spill_file = f.name
        else:
          with tempfile.NamedTemporaryFile(
              mode="w",
              encoding="utf-8",
              delete=False,
              prefix=f"xprof_spill_{tool_name_safe}_",
              suffix=ext,
          ) as f:
            f.write(res)
            spill_file = f.name
        envelope: dict[str, Any] = {
            "status": "SAVED_TO_FILE",
            "size_bytes": byte_len,
            "size_mib": round(byte_len / (1024 * 1024), 2),
            "file_path": str(spill_file),
            "message": (
                f"Output payload ({round(byte_len / (1024 * 1024), 2)} MB)"
                " exceeded 10 MB threshold. Saved to file to prevent"
                " terminal buffer overflow."
            ),
        }
        if capture is not None:
          envelope["capture"] = capture
        return json.dumps(envelope, indent=2)

    if capture is not None:
      res = trace_selection.attach_capture(res, capture)
    if dataclasses.is_dataclass(res):
      return json.dumps(dataclasses.asdict(res), indent=2)
    if isinstance(res, (dict, list)):
      return json.dumps(res, indent=2)
    return res

  wrapper.__signature__ = sig.replace(parameters=params)  # pyrefly: ignore[missing-attribute]
  return wrapper


wrap_with_logdir = _wrap_with_logdir


class XProfCli:
  """XProf CLI to be invoked by fire.Fire.

  Each tool prints one JSON document on stdout. Exit codes:
    0: Success.
    1: Internal error.
    2: Usage error.
    3: Path error (the trace path is missing or cannot be read).
    4: Invalid value.
    5: RPC error.
    9: Failed precondition. The tool ran, but the JSON it printed has
      `status` `ERROR` or `UNAVAILABLE` (for example, no LLO data in the
      trace).
  """

  @classmethod
  def server(
      cls,
      logdir: str | None = None,
      port: int = 8791,
      hide_capture_profile_button: bool = False,
      enable_tab_name_label: bool = False,
      worker_service_address: str | None = None,
      grpc_port: int = 50051,
      src_prefix: str | None = None,
      max_concurrent_worker_requests: int = 1,
      host: str | None = None,
      allowed_hosts: str | Sequence[str] | None = None,
  ) -> None:
    """Starts the XProf web server.

    Args:
      logdir: Path to the TensorBoard log directory root. When None, starts
        without pre-loading a log directory.
      port: Port to run the main server on.
      hide_capture_profile_button: Whether to hide the capture profile button.
      enable_tab_name_label: Whether to enable tab name label.
      worker_service_address: Address for the worker service, or None to use the
        local gRPC worker port.
      grpc_port: Port for the gRPC server.
      src_prefix: Prefix for source paths, or None for no prefix.
      max_concurrent_worker_requests: Maximum concurrent worker requests.
      host: Host address to bind the main server to. When None, defaults to
        XPROF_HOST if set, otherwise 127.0.0.1.
      allowed_hosts: Additional Host header hostnames to allow (comma-separated
        string or sequence; supports '*.example.com' or '*' to disable hostname
        filtering). When None, defaults to XPROF_ALLOWED_HOSTS if set.

    Raises:
      fire.core.FireError: If flag values have invalid types or server
        configuration validation fails.
    """
    del cls
    if isinstance(logdir, bool):
      raise fire.core.FireError("The --logdir flag requires a value.")
    if not isinstance(hide_capture_profile_button, bool):
      raise fire.core.FireError(
          "The --hide_capture_profile_button (-h) flag requires a boolean"
          " value."
      )
    if host is not None and (
        isinstance(host, bool) or not isinstance(host, str) or not host.strip()
    ):
      raise fire.core.FireError(
          "The --host flag requires a non-empty string value."
      )
    if allowed_hosts is not None:
      err_msg = (
          "The --allowed_hosts flag requires a non-empty host string or"
          " comma-separated list."
      )
      if isinstance(allowed_hosts, str):
        if not allowed_hosts.strip():
          raise fire.core.FireError(err_msg)
      elif isinstance(allowed_hosts, Sequence) and not isinstance(
          allowed_hosts, (bytes, bytearray)
      ):
        if not allowed_hosts or any(
            not isinstance(item, str) or not item.strip()
            for item in allowed_hosts
        ):
          raise fire.core.FireError(err_msg)
      else:
        raise fire.core.FireError(err_msg)
    resolved_host = server.get_default_host() if host is None else host
    resolved_allowed_hosts = (
        server.get_default_allowed_hosts()
        if allowed_hosts is None
        else allowed_hosts
    )
    server_kwargs: dict[str, Any] = {
        "port": port,
        "hide_capture_profile_button": hide_capture_profile_button,
        "enable_tab_name_label": enable_tab_name_label,
        "worker_service_address": worker_service_address,
        "grpc_port": grpc_port,
        "src_prefix": src_prefix,
        "max_concurrent_worker_requests": max_concurrent_worker_requests,
        "host": resolved_host,
        "allowed_hosts": resolved_allowed_hosts,
    }
    if _is_oss():
      xprof_client.get_client().set_logdir(logdir)
      server_kwargs["default_logdir"] = logdir
    else:
      server_kwargs["logdir"] = logdir
    try:
      server.start_server(**server_kwargs)
    except ValueError as err:
      raise fire.core.FireError(str(err)) from err

  def __call__(self, *args, **kwargs):
    # This triggers on: `xprof`
    # (or `xprof --logdir .` without a command name)
    return self.server(*args, **kwargs)


# Environment variable that sets the minimum log level of the native trace
# converters: 0 is INFO, 1 is WARNING, 2 is ERROR and 3 is FATAL.
_NATIVE_LOG_LEVEL_ENV = "TF_CPP_MIN_LOG_LEVEL"
_DEFAULT_NATIVE_LOG_LEVEL = "3"


def _set_native_log_level_default(environ: MutableMapping[str, str]) -> None:
  """Hides native log lines below FATAL unless the user set a level.

  The CLI reports failures in its JSON output and in its exit code, so the
  native INFO, WARNING and ERROR lines only add noise on stderr.

  Args:
    environ: The process environment, changed in place. A value that the user
      already set is kept.
  """
  environ.setdefault(_NATIVE_LOG_LEVEL_ENV, _DEFAULT_NATIVE_LOG_LEVEL)


def _is_tool_command(
    command: Sequence[str], tool_names: Collection[str]
) -> bool:
  """Returns True if the first argument names a tool subcommand.

  Args:
    command: The argument vector without the program name.
    tool_names: The names of the tool subcommands.
  """
  return bool(command) and command[0].replace("-", "_") in tool_names


_TOOLS = cli_main()

for _name, _tool in _TOOLS.items():
  setattr(
      XProfCli,
      _name,
      _LazyWrappedTool(
          _tool,
          accepts_compiler_dump_dir=_name in _COMPILER_DUMP_TOOL_NAMES,
      ),
  )


def _check_xprof_version() -> None:
  """Checks that the installed xprof package meets minimum version 2.24.0."""
  try:
    from importlib import metadata as importlib_metadata  # pylint: disable=g-import-not-at-top

    version_str = importlib_metadata.version("xprof")
    parts = [int(p) for p in version_str.split(".") if p.isdigit()]
    if len(parts) >= 2 and (parts[0], parts[1]) < (2, 24):
      sys.stderr.write(
          f"WARNING: xprof version {version_str} is installed, but xprof >="
          " 2.24.0 is recommended for complete tool support.\n"
      )
  except Exception:  # pylint: disable=broad-exception-caught
    pass


EXIT_CODE_INTERNAL_ERROR = 1
EXIT_CODE_USAGE_ERROR = 2
EXIT_CODE_PATH_ERROR = 3
EXIT_CODE_INVALID_VALUE = 4
EXIT_CODE_RPC_ERROR = 5
# The tool ran, but its result payload reports `status` `ERROR` or
# `UNAVAILABLE` (for example, `LLO_DATA_ABSENT`).
EXIT_CODE_FAILED_PRECONDITION = 9

# Result payload statuses that make the CLI exit with
# EXIT_CODE_FAILED_PRECONDITION.
_FAILED_PAYLOAD_STATUSES = frozenset({"ERROR", "UNAVAILABLE"})


def _is_failed_payload(result: Any) -> bool:
  """Returns True if a tool result reports an `ERROR` or `UNAVAILABLE` status.

  Args:
    result: The value a tool returned to Fire: a dict, a JSON string, or any
      other value. Only a top-level string `status` field counts, in any letter
      case (some tools return `"error"`).
  """
  if isinstance(result, str):
    text = result.strip()
    if not text.startswith("{") or '"status"' not in text:
      return False
    try:
      result = json.loads(text)
    except json.JSONDecodeError:
      return False
  if not isinstance(result, dict):
    return False
  status = result.get("status")
  return isinstance(status, str) and status.upper() in _FAILED_PAYLOAD_STATUSES


def _emit_error(
    reason: str,
    message: str,
    exit_code: int,
    traceback_str: str | None = None,
) -> None:
  """Emits structured JSON on stdout and human-readable header on stderr."""
  payload = {
      "status": "ERROR",
      "reason": reason,
      "error": message,
  }
  if traceback_str:
    payload["traceback"] = traceback_str
  sys.stdout.write(json.dumps(payload, indent=2) + "\n")
  sys.stderr.write(f"{reason}: {message}\n")
  if traceback_str:
    sys.stderr.write(f"\n{traceback_str}\n")
  sys.exit(exit_code)


def _find_rpc_exception(exception: BaseException) -> Any | None:
  """Walks __cause__ and __context__ chains to find an RPC exception."""
  stack = [exception]
  visited = set()
  while stack:
    current_exception = stack.pop()
    if current_exception is None or id(current_exception) in visited:
      continue
    visited.add(id(current_exception))
    if (
        _RpcException is not None
        and isinstance(current_exception, _RpcException)
    ) or decorators.is_rpc_exception(current_exception):
      return current_exception
    cause = current_exception.__cause__
    if cause is not None:
      stack.append(cause)
    context = current_exception.__context__
    if context is not None:
      stack.append(context)
  return None


def _get_rpc_status_code(rpc_exception: Any) -> int | None:
  """Extracts the integer status code from an RPC exception if available."""
  util_status = None
  try:
    util_status = rpc_exception.util_status
  except AttributeError:
    pass

  canonical_code = None
  if util_status is not None:
    try:
      code = util_status.CanonicalCode()
      if isinstance(code, int):
        if code not in (0, 2):
          return code
        canonical_code = code
    except (AttributeError, TypeError, ValueError):
      pass

    try:
      code = util_status.code_int()
      if isinstance(code, int) and code != 0:
        return code
    except (AttributeError, TypeError, ValueError):
      pass

    if _get_application_error_code is not None:
      try:
        application_code = _get_application_error_code(util_status)
        if isinstance(application_code, int) and application_code != 0:
          return application_code
      except (AttributeError, TypeError, ValueError):
        pass

  try:
    application_error = rpc_exception.application_error
    if isinstance(application_error, int) and application_error != 0:
      return application_error
  except AttributeError:
    pass

  return canonical_code


def _is_not_found_rpc(rpc_exception: Any) -> bool:
  """Detects whether an RPC exception has status code NOT_FOUND (integer 5)."""
  return _get_rpc_status_code(rpc_exception) == 5


_UNDERSCORE_NUM_PATTERN = re.compile(r"^\d+(_\d+)+$")

# Session-directory alias flags. Autonomous agents frequently invoke tools with
# these named flags instead of the first positional argument. They are all
# normalized to the first positional argument, which _wrap_with_logdir() routes
# to whichever parameter (session_id/source) a tool declares. See b/555254723.
_SESSION_ALIAS_FLAGS = ("--session_dir", "--session_path", "--source")
_SERVER_VALUE_FLAGS = frozenset({
    "--allowed_hosts",
    "--allowed-hosts",
    "-a",
    "--host",
    "--logdir",
    "-l",
    "--port",
    "-p",
    "--grpc_port",
    "--grpc-port",
    "-g",
    "--worker_service_address",
    "--worker-service-address",
    "-w",
    "--src_prefix",
    "--src-prefix",
    "-s",
    "--max_concurrent_worker_requests",
    "--max-concurrent-worker-requests",
    "-m",
})


def _quote_if_timestamp(token: str) -> str:
  """Quotes underscore timestamp tokens so Fire keeps them as strings."""
  if _UNDERSCORE_NUM_PATTERN.match(token) and not (
      token.startswith(('"', "'")) and token.endswith(('"', "'"))
  ):
    return f'"{token}"'
  return token


def _preprocess_argv(argv: list[str] | None) -> list[str] | None:
  """Preprocesses CLI args for robustness against common agent invocations.

  Three normalizations are applied so autonomous agents and humans can use
  intuitive flags without triggering Python Fire argument errors:

    1. Session-directory alias flags (``--session_dir``, ``--session_path``,
       ``--source``) are rewritten to the first positional argument.
    2. Timestamp session IDs containing underscores are quoted so Fire does not
       interpret them as PEP 515 numeric literals.
    3. ``-h`` (and ``-h=<bool>``) is rewritten to
       ``--hide_capture_profile_button`` for server invocations while
       preserving standalone ``-h`` help and tool subcommands.

  The CLI always emits JSON; there is no output-format flag.

  Args:
    argv: The raw argument vector (excluding the program name), or None.

  Returns:
    The normalized argument vector, or the original value if it was empty.
  """
  if not argv:
    return argv

  # Phase 1: extract any session-dir alias value, collecting the remaining
  # tokens (argv[0] is the subcommand name).
  tokens: list[str] = []
  alias_value: str | None = None
  skip_next = False
  n = len(argv)
  for i, arg in enumerate(argv):
    if skip_next:
      skip_next = False
      continue
    if arg.startswith("-") and "=" in arg:
      flag, val = arg.split("=", 1)
    else:
      flag, val = arg, None

    if flag in _SESSION_ALIAS_FLAGS:
      if val is None:
        if i + 1 < n and not argv[i + 1].startswith("-"):
          val = argv[i + 1]
          skip_next = True
        else:
          val = ""
      alias_value = val
      continue

    tokens.append(arg)

  # Phase 2: re-inject the alias value as the first positional argument, so
  # _wrap_with_logdir() routes it to whichever positional the tool declares.
  if alias_value is not None:
    if tokens:
      tokens = [tokens[0], alias_value] + tokens[1:]
    else:
      tokens = [alias_value]

  # Phase 3: preserve underscore-timestamp tokens as strings and normalize
  # -h to --hide_capture_profile_button for server invocations.
  is_server_cmd = (
      bool(tokens)
      and tokens != ["-h"]
      and tokens[0] != "--"
      and (
          tokens[0] == "server"
          or tokens[0].startswith("-")
          or not hasattr(XProfCli, tokens[0].replace("-", "_"))
      )
  )
  processed: list[str] = []
  after_double_dash = False
  prev_expects_value = False
  skip_next_token = False
  token_count = len(tokens)
  for i, arg in enumerate(tokens):
    if skip_next_token:
      skip_next_token = False
      prev_expects_value = False
      continue
    if arg == "--":
      after_double_dash = True
      prev_expects_value = False
      processed.append(arg)
      continue
    if is_server_cmd and not after_double_dash and not prev_expects_value:
      if arg == "-h":
        if (
            i + 1 < token_count
            and tokens[i + 1] != "--"
            and tokens[i + 1].lower() in ("true", "false")
        ):
          next_token = tokens[i + 1]
          arg = f"--hide_capture_profile_button={next_token.capitalize()}"
          skip_next_token = True
        else:
          arg = "--hide_capture_profile_button=True"
      elif arg.startswith("-h="):
        flag_value = arg[3:]
        if flag_value.lower() in ("true", "false"):
          arg = f"--hide_capture_profile_button={flag_value.capitalize()}"
        else:
          arg = f"--hide_capture_profile_button={flag_value}"
    prev_expects_value = (
        is_server_cmd and not after_double_dash and arg in _SERVER_VALUE_FLAGS
    )
    if arg.startswith("--") and "=" in arg:
      key, flag_value = arg.split("=", 1)
      processed.append(f"{key}={_quote_if_timestamp(flag_value)}")
    elif arg.startswith("-"):
      processed.append(arg)
    else:
      processed.append(_quote_if_timestamp(arg))
  return processed


def main(argv=None) -> None:
  """Main function for the xprof CLI.

  Fire prints the tool result. If that result has `status` `ERROR` or
  `UNAVAILABLE`, the process exits with EXIT_CODE_FAILED_PRECONDITION after
  the JSON is printed. Exceptions map to the other EXIT_CODE_* values.

  Args:
    argv: The full argument vector, including the program name. None reads
      `sys.argv`.
  """
  _check_xprof_version()

  if argv is None:
    argv = sys.argv

  processed_command = _preprocess_argv(argv[1:] if argv else None)
  # Tool modules, and with them the native converters, load when Fire first
  # reads a tool, so this default takes effect for the whole call. The `server`
  # command (also the default command) keeps the native ERROR lines, because
  # it has no JSON result or exit code that reports native failures.
  if processed_command and _is_tool_command(processed_command, _TOOLS):
    _set_native_log_level_default(os.environ)
  try:
    result = fire.Fire(XProfCli(), command=processed_command, name="xprof")
    if _is_failed_payload(result):
      # SystemExit is not an Exception, so the handler below does not catch
      # it.
      sys.exit(EXIT_CODE_FAILED_PRECONDITION)
  except Exception as e:  # pylint: disable=broad-exception-caught
    rpc_exception = _find_rpc_exception(e)
    if rpc_exception is not None:
      msg = str(rpc_exception) if str(rpc_exception) else str(e)
      if _is_not_found_rpc(rpc_exception):
        _emit_error("PATH_ERROR", msg, EXIT_CODE_PATH_ERROR)
      else:
        _emit_error("RPC_ERROR", msg, EXIT_CODE_RPC_ERROR)
    if isinstance(e, (fire.core.FireError, TypeError)):
      _emit_error("USAGE_ERROR", str(e), EXIT_CODE_USAGE_ERROR)
    if isinstance(e, OSError):
      _emit_error("PATH_ERROR", str(e), EXIT_CODE_PATH_ERROR)
    if isinstance(e, ValueError):
      _emit_error("INVALID_VALUE", str(e), EXIT_CODE_INVALID_VALUE)
    logging.exception("Unhandled defect in xprof_cli")
    tb = traceback.format_exc().strip()
    report_target = "https://github.com/openxla/xprof/issues"
    _emit_error(
        "INTERNAL_ERROR",
        f"{e}\nPlease report to {report_target}",
        EXIT_CODE_INTERNAL_ERROR,
        traceback_str=tb,
    )


if __name__ == "__main__":
  import sys
  main(sys.argv)
