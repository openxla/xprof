"""Python wrapper for the profiler plugin C API."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import ctypes
import dataclasses
import enum
import glob
import itertools
import json
import os
from typing import Any


class OptionType(enum.IntEnum):
  BOOLEAN = 0
  INTEGER = 1
  STRING = 2


class StatusCode(enum.IntEnum):
  """Canonical absl::StatusCode integer values returned by the C API."""

  OK = 0
  CANCELLED = 1
  UNKNOWN = 2
  INVALID_ARGUMENT = 3
  DEADLINE_EXCEEDED = 4
  NOT_FOUND = 5
  ALREADY_EXISTS = 6
  PERMISSION_DENIED = 7
  RESOURCE_EXHAUSTED = 8
  FAILED_PRECONDITION = 9
  ABORTED = 10
  OUT_OF_RANGE = 11
  UNIMPLEMENTED = 12
  INTERNAL = 13
  UNAVAILABLE = 14
  DATA_LOSS = 15
  UNAUTHENTICATED = 16


@dataclasses.dataclass
class PackedOptions:
  """Packed options for the C API.

  Attributes:
    keys: Ctypes array of option keys.
    string_vals: Ctypes array of string values.
    int_vals: Ctypes array of int values.
    bool_vals: Ctypes array of bool values.
    types: Ctypes array of option types.
    num_options: Number of options.
    keep_alive: List of bytes objects to keep alive for the C API.
  """

  keys: ctypes.Array[ctypes.c_char_p] | None
  string_vals: ctypes.Array[ctypes.c_char_p] | None
  int_vals: ctypes.Array[ctypes.c_int] | None
  bool_vals: ctypes.Array[ctypes.c_bool] | None
  types: ctypes.Array[ctypes.c_int] | None
  num_options: int
  keep_alive: list[bytes]


_lib_paths = tuple(
    p
    for p in itertools.chain.from_iterable(
        glob.glob(os.path.join(os.path.dirname(__file__), pattern))
        for pattern in (
            "profiler_plugin_c_api*.so",
            "profiler_plugin_c_api*.pyd",
            "profiler_plugin_c_api*.dylib",
            "profiler_plugin_c_api*.dll",
        )
    )
)

if not _lib_paths:
  raise ImportError(
      f"Could not find profiler_plugin_c_api.* at {os.path.dirname(__file__)}"
  )


def _get_dlopen_mode() -> int:
  """Returns dlopen flags for loading the profiler C API shared library."""
  # Do not use RTLD_DEEPBIND: symbol isolation is enforced at link time via
  # -fvisibility=hidden and profiler_plugin_c_api.lds, whereas RTLD_DEEPBIND
  # breaks processes that interpose malloc or operator new/delete (such as
  # tcmalloc, jemalloc, or sanitizer runtimes; see
  # https://github.com/google/sanitizers/issues/611 and
  # https://github.com/openxla/xprof/issues/4109).
  return getattr(os, "RTLD_LAZY", 1) | ctypes.RTLD_LOCAL


_lib = ctypes.CDLL(
    sorted(_lib_paths)[0],
    mode=_get_dlopen_mode(),
)
LIB_PATH = sorted(_lib_paths)[0]


_lib.FreeString.argtypes = [ctypes.c_void_p]
_lib.FreeString.restype = None


class ToolDataError(RuntimeError):
  """C API error raised with a canonical absl::StatusCode.

  Attributes:
    status_code: Canonical `StatusCode` integer returned by the C API.
  """

  def __init__(self, message: str, status_code: int) -> None:
    """Initializes the error with its message and canonical status code."""
    super().__init__(message)
    self.status_code = status_code


def _check_error(err_ptr: int | None, status_code: int | None = None) -> None:
  if err_ptr:
    try:
      err_msg = ctypes.string_at(err_ptr).decode("utf-8", errors="replace")
    finally:
      _lib.FreeString(err_ptr)
    if status_code is not None:
      raise ToolDataError(err_msg, status_code)
    raise RuntimeError(err_msg)


def _pack_options(options: Mapping[str, Any] | None) -> PackedOptions:
  """Packs Python options dict into ctypes arrays for the C API.

  Args:
    options: Dictionary of options to pass to the C API.

  Returns:
    A PackedOptions dataclass containing ctypes arrays and keep-alive list.
  """
  if not options:
    return PackedOptions(
        keys=None,
        string_vals=None,
        int_vals=None,
        bool_vals=None,
        types=None,
        num_options=0,
        keep_alive=[],
    )

  # Filter out None values and complex types (lists, tuples, dicts).
  options = {
      k: v
      for k, v in options.items()
      if v is not None and not isinstance(v, (list, tuple, dict))
  }
  if not options:
    return PackedOptions(
        keys=None,
        string_vals=None,
        int_vals=None,
        bool_vals=None,
        types=None,
        num_options=0,
        keep_alive=[],
    )

  num_options = len(options)
  keys = (ctypes.c_char_p * num_options)()
  string_vals = (ctypes.c_char_p * num_options)()
  int_vals = (ctypes.c_int * num_options)()
  bool_vals = (ctypes.c_bool * num_options)()
  types = (ctypes.c_int * num_options)()
  keep_alive = []

  for i, (k, v) in enumerate(options.items()):
    key_bytes = k.encode("utf-8")
    keep_alive.append(key_bytes)
    keys[i] = key_bytes
    if isinstance(v, bool):
      types[i] = OptionType.BOOLEAN
      bool_vals[i] = v
    elif isinstance(v, int):
      types[i] = OptionType.INTEGER
      int_vals[i] = v
    elif isinstance(v, str):
      types[i] = OptionType.STRING
      val_bytes = v.encode("utf-8")
      keep_alive.append(val_bytes)
      string_vals[i] = val_bytes
    else:
      raise TypeError(f"Unsupported option type for key {k!r}: {type(v)!r}")

  return PackedOptions(
      keys, string_vals, int_vals, bool_vals, types, num_options, keep_alive
  )


_lib.Trace.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_bool,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_bool),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
]
_lib.Trace.restype = ctypes.c_void_p


def _encode_optional_str(text: str | None) -> bytes | None:
  """Encodes a string as UTF-8 bytes, or returns None if text is None."""
  return None if text is None else text.encode("utf-8")


def trace(
    service_addr: str,
    logdir: str,
    worker_list: str | None,
    include_dataset_ops: bool,
    duration_ms: int,
    num_tracing_attempts: int,
    options: Mapping[str, Any] | None = None,
) -> None:
  """Traces the profiler.

  Args:
    service_addr: Address of the profiler service.
    logdir: Directory to save the profile.
    worker_list: Optional list of workers to profile.
    include_dataset_ops: Whether to include dataset ops.
    duration_ms: Duration of the trace in milliseconds.
    num_tracing_attempts: Number of tracing attempts.
    options: Dictionary of options to pass to the C API.
  """
  packed = _pack_options(options)
  err = _lib.Trace(
      _encode_optional_str(service_addr),
      _encode_optional_str(logdir),
      (worker_list or "").encode("utf-8"),
      include_dataset_ops,
      duration_ms,
      num_tracing_attempts,
      packed.keys,
      packed.string_vals,
      packed.int_vals,
      packed.bool_vals,
      packed.types,
      packed.num_options,
  )
  _check_error(err)
  # Keep Python objects alive until the C API call completes.
  _ = packed.keep_alive


_lib.Monitor.argtypes = [
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_bool,
    ctypes.POINTER(ctypes.c_void_p),
]
_lib.Monitor.restype = ctypes.c_void_p


def monitor(
    service_addr: str,
    duration_ms: int,
    monitoring_level: int,
    display_timestamp: bool,
) -> str:
  """Monitors the profiler.

  Args:
    service_addr: Address of the profiler service.
    duration_ms: Duration of the monitoring in milliseconds.
    monitoring_level: Monitoring level.
    display_timestamp: Whether to display timestamps.

  Returns:
    The monitoring results as a string.
  """
  content_ptr = ctypes.c_void_p()
  err = _lib.Monitor(
      _encode_optional_str(service_addr),
      duration_ms,
      monitoring_level,
      display_timestamp,
      ctypes.byref(content_ptr),
  )
  _check_error(err)
  if not content_ptr:
    return ""

  res = ctypes.string_at(content_ptr).decode("utf-8")
  _lib.FreeString(content_ptr)
  return res


_lib.StartContinuousProfiling.argtypes = [
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_bool),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
]
_lib.StartContinuousProfiling.restype = ctypes.c_void_p


def start_continuous_profiling(
    service_addr: str,
    options: Mapping[str, Any] | None = None,
) -> None:
  """Starts continuous profiling.

  Args:
    service_addr: Address of the profiler service.
    options: Dictionary of options.
  """
  packed = _pack_options(options)
  err = _lib.StartContinuousProfiling(
      _encode_optional_str(service_addr),
      packed.keys,
      packed.string_vals,
      packed.int_vals,
      packed.bool_vals,
      packed.types,
      packed.num_options,
  )
  _check_error(err)
  # Keep Python objects alive until the C API call completes.
  _ = packed.keep_alive


_lib.StopContinuousProfiling.argtypes = [ctypes.c_char_p]
_lib.StopContinuousProfiling.restype = ctypes.c_void_p


def stop_continuous_profiling(service_addr: str) -> None:
  err = _lib.StopContinuousProfiling(_encode_optional_str(service_addr))
  _check_error(err)


_lib.GetSnapshot.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_lib.GetSnapshot.restype = ctypes.c_void_p


def get_snapshot(service_addr: str, logdir: str) -> None:
  err = _lib.GetSnapshot(
      _encode_optional_str(service_addr),
      _encode_optional_str(logdir),
  )
  _check_error(err)


_lib.XSpaceToToolsData.argtypes = [
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_bool),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_bool),
]
_lib.XSpaceToToolsData.restype = ctypes.c_void_p


def xspace_to_tools_data(
    xspace_paths: Sequence[os.PathLike[str] | str],
    tool_name: str,
    options: Mapping[str, Any] | None = None,
) -> tuple[bytes, bool]:
  """Converts XSpaces to tools data.

  Args:
    xspace_paths: List of XSpace paths.
    tool_name: Name of the tool.
    options: Dictionary of options.

  Returns:
    A tuple of (result_bytes, success_flag), where result_bytes is the
    tools data as bytes, and success_flag is True if the conversion was
    successful.
  """
  data, success, _ = xspace_to_tools_data_with_status(
      xspace_paths, tool_name, options
  )
  return data, success


_lib.XSpaceToToolsDataWithStatus.argtypes = [
    *_lib.XSpaceToToolsData.argtypes,
    ctypes.POINTER(ctypes.c_int),
]
_lib.XSpaceToToolsDataWithStatus.restype = ctypes.c_void_p


def xspace_to_tools_data_with_status(
    xspace_paths: Sequence[os.PathLike[str] | str],
    tool_name: str,
    options: Mapping[str, Any] | None = None,
) -> tuple[bytes, bool, int]:
  """Converts XSpaces to tools data and returns the canonical status code.

  Args:
    xspace_paths: List of XSpace paths.
    tool_name: Name of the tool.
    options: Dictionary of options.

  Returns:
    A tuple of (result_bytes, success_flag, status_code), where status_code is
    an absl::StatusCode integer matching `StatusCode`.

  Raises:
    ToolDataError: If the C API returns a non-NULL error string (for example,
      invalid arguments, cache-clear failure, or allocation failure). The
      exception's `status_code` attribute holds the canonical `StatusCode`.
  """
  packed = _pack_options(options or {})

  c_paths = (ctypes.c_char_p * len(xspace_paths))()
  paths_keep_alive = [str(p).encode("utf-8") for p in xspace_paths]
  for i, path_bytes in enumerate(paths_keep_alive):
    c_paths[i] = path_bytes

  result_ptr = ctypes.c_void_p()
  result_size = ctypes.c_size_t(0)
  success = ctypes.c_bool(False)
  status_code = ctypes.c_int(int(StatusCode.OK))

  err = _lib.XSpaceToToolsDataWithStatus(
      c_paths,
      len(xspace_paths),
      _encode_optional_str(tool_name),
      packed.keys,
      packed.string_vals,
      packed.int_vals,
      packed.bool_vals,
      packed.types,
      packed.num_options,
      ctypes.byref(result_ptr),
      ctypes.byref(result_size),
      ctypes.byref(success),
      ctypes.byref(status_code),
  )
  # Keep Python objects alive until the C API call completes.
  _ = packed.keep_alive
  _ = paths_keep_alive
  _check_error(err, status_code.value)

  if not result_ptr:
    return b"", success.value, status_code.value

  try:
    res_bytes = ctypes.string_at(result_ptr, result_size.value)
  finally:
    _lib.FreeString(result_ptr)
  return (res_bytes, success.value, status_code.value)


_lib.XSpaceToToolsDataFromByteString.argtypes = [
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_bool),
    ctypes.POINTER(ctypes.c_int),
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.POINTER(ctypes.c_bool),
]
_lib.XSpaceToToolsDataFromByteString.restype = ctypes.c_void_p


def xspace_to_tools_data_from_byte_string(
    xspace_strings: Sequence[bytes],
    filenames_list: Sequence[str],
    tool_name: str,
    options: Mapping[str, Any] | None = None,
) -> tuple[bytes, bool]:
  """Converts XSpace byte strings to tools data.

  Args:
    xspace_strings: List of XSpace byte strings.
    filenames_list: List of corresponding filenames.
    tool_name: Name of the tool.
    options: Dictionary of options.

  Returns:
    A tuple of (result_bytes, success_flag).
  """
  data, success, _ = xspace_to_tools_data_from_byte_string_with_status(
      xspace_strings, filenames_list, tool_name, options
  )
  return data, success


_lib.XSpaceToToolsDataFromByteStringWithStatus.argtypes = [
    *_lib.XSpaceToToolsDataFromByteString.argtypes,
    ctypes.POINTER(ctypes.c_int),
]
_lib.XSpaceToToolsDataFromByteStringWithStatus.restype = ctypes.c_void_p


def xspace_to_tools_data_from_byte_string_with_status(
    xspace_strings: Sequence[bytes],
    filenames_list: Sequence[str],
    tool_name: str,
    options: Mapping[str, Any] | None = None,
) -> tuple[bytes, bool, int]:
  """Converts XSpace byte strings to tools data and returns the status code.

  Args:
    xspace_strings: List of XSpace byte strings.
    filenames_list: List of corresponding filenames.
    tool_name: Name of the tool.
    options: Dictionary of options.

  Returns:
    A tuple of (result_bytes, success_flag, status_code), where status_code is
    an absl::StatusCode integer matching `StatusCode`.

  Raises:
    ValueError: If `xspace_strings` and `filenames_list` have different lengths.
    ToolDataError: If the C API returns a non-NULL error string. The
      exception's `status_code` attribute holds the canonical `StatusCode`.
  """
  packed = _pack_options(options or {})

  num_xspaces = len(xspace_strings)
  if len(filenames_list) != num_xspaces:
    raise ValueError("Lengths of xspace_strings and filenames_list must match")

  c_strings = (ctypes.c_char_p * num_xspaces)()
  c_sizes = (ctypes.c_size_t * num_xspaces)()
  c_paths = (ctypes.c_char_p * num_xspaces)()
  paths_keep_alive = []

  for i, (string, path) in enumerate(zip(xspace_strings, filenames_list)):
    c_strings[i] = string
    c_sizes[i] = len(string)
    path_bytes = path.encode("utf-8")
    paths_keep_alive.append(path_bytes)
    c_paths[i] = path_bytes

  result_ptr = ctypes.c_void_p()
  result_size = ctypes.c_size_t(0)
  success = ctypes.c_bool(False)
  status_code = ctypes.c_int(int(StatusCode.OK))

  err = _lib.XSpaceToToolsDataFromByteStringWithStatus(
      c_strings,
      c_sizes,
      c_paths,
      num_xspaces,
      _encode_optional_str(tool_name),
      packed.keys,
      packed.string_vals,
      packed.int_vals,
      packed.bool_vals,
      packed.types,
      packed.num_options,
      ctypes.byref(result_ptr),
      ctypes.byref(result_size),
      ctypes.byref(success),
      ctypes.byref(status_code),
  )
  # Keep Python objects alive until the C API call completes.
  _ = packed.keep_alive
  _ = paths_keep_alive
  _check_error(err, status_code.value)

  if not result_ptr:
    return b"", success.value, status_code.value

  try:
    res_bytes = ctypes.string_at(result_ptr, result_size.value)
  finally:
    _lib.FreeString(result_ptr)
  return (res_bytes, success.value, status_code.value)


_lib.StartGrpcServer.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
_lib.StartGrpcServer.restype = None


def start_grpc_server(
    port: int, max_concurrent_requests: int, logdir: str | None = None
) -> None:
  _lib.StartGrpcServer(
      port,
      max_concurrent_requests,
      _encode_optional_str(logdir),
  )


_lib.InitializeStubs.argtypes = [ctypes.c_char_p]
_lib.InitializeStubs.restype = None


def initialize_stubs(worker_service_addresses: str | None) -> None:
  _lib.InitializeStubs(_encode_optional_str(worker_service_addresses))


_lib.BuiltWithEmbedded.argtypes = []
_lib.BuiltWithEmbedded.restype = ctypes.c_bool


def built_with_embedded() -> bool:
  return _lib.BuiltWithEmbedded()


if built_with_embedded():
  _lib.CreateLloAnalysis.argtypes = [ctypes.c_char_p]
  _lib.CreateLloAnalysis.restype = ctypes.c_void_p

  _lib.GetTotalInstructions.argtypes = [ctypes.c_void_p]
  _lib.GetTotalInstructions.restype = ctypes.c_int

  _lib.GetUniqueRegisters.argtypes = [ctypes.c_void_p]
  _lib.GetUniqueRegisters.restype = ctypes.c_int

  _lib.GetNumUniqueOpcodes.argtypes = [ctypes.c_void_p]
  _lib.GetNumUniqueOpcodes.restype = ctypes.c_int

  _lib.GetOpcodeAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_int]
  _lib.GetOpcodeAtIndex.restype = ctypes.c_int

  _lib.GetOpcodeCountAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_int]
  _lib.GetOpcodeCountAtIndex.restype = ctypes.c_int

  _lib.GetLloAnalysisJson.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
  _lib.GetLloAnalysisJson.restype = ctypes.c_char_p

  if hasattr(_lib, "GetLloStaticAnalysisJson"):
    _lib.GetLloStaticAnalysisJson.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    _lib.GetLloStaticAnalysisJson.restype = ctypes.c_char_p

  _lib.GetLloDebugString.argtypes = [ctypes.c_void_p]
  _lib.GetLloDebugString.restype = ctypes.c_char_p

  _lib.FreeLloAnalysis.argtypes = [ctypes.c_void_p]
  _lib.FreeLloAnalysis.restype = None


def _llo_static_analysis_unavailable(mode: str) -> str:
  """Returns the envelope for builds without the embedded LLO analysis API.

  The static analyses read the `LloModuleProto` with a schema that ships only
  inside the embedded C++ extension, so there is nothing to fall back to.
  `UNAVAILABLE` (rather than `ERROR`) tells the caller that the analysis is
  absent from this build, not that it ran and failed.

  Args:
    mode: The analysis mode that was requested.

  Returns:
    A JSON string with `status` set to `UNAVAILABLE`.
  """
  return json.dumps({
      "status": "UNAVAILABLE",
      "semantics": "static_modelled_schedule",
      "mode": mode,
      "reason": "LLO_STATIC_ANALYSIS_UNSUPPORTED_IN_BUILD",
      "error": (
          "LLO static analysis is not supported in this build (requires a"
          " profiler binary with embedded LLO analysis support)."
      ),
  })


if built_with_embedded():

  def analyze_llo(xspace_filename: str, kernel: str = "") -> dict[str, Any]:
    """Analyzes an LLO file."""
    handle = _lib.CreateLloAnalysis(_encode_optional_str(xspace_filename))
    if not handle:
      return {"success": False}
    try:
      kernel_bytes = kernel.encode("utf-8") if kernel else None
      json_str = _lib.GetLloAnalysisJson(handle, kernel_bytes)
      if not json_str:
        return {"success": False}
      result = json.loads(json_str.decode("utf-8"))
      modules = result.get("modules")
      if not isinstance(modules, list):
        return result
      result["source_map_by_kernel"] = {
          (mod.get("kernel_name") or mod.get("hlo_instruction_name", "")): dict(
              mod.get("source_map", {})
          )
          for mod in modules
          if isinstance(mod, dict) and isinstance(mod.get("source_map"), dict)
      }
      if len(modules) == 1 and isinstance(modules[0], dict):
        result["source_map"] = dict(modules[0].get("source_map", {}))
      return result
    finally:
      _lib.FreeLloAnalysis(handle)

  def get_llo_static_analysis_json(
      xspace_filename: str | None,
      mode: str = "region_tree",
      hlo_op: str = "",
      bundle: int = 0,
  ) -> str:
    """Gets static analysis JSON for an LLO file."""
    if not hasattr(_lib, "GetLloStaticAnalysisJson"):
      return _llo_static_analysis_unavailable(mode)
    handle = _lib.CreateLloAnalysis(_encode_optional_str(xspace_filename))
    if not handle:
      return json.dumps({
          "status": "ERROR",
          "semantics": "static_modelled_schedule",
          "mode": mode,
          "error": "Could not load XSpace or no LLO modules found.",
      })
    try:
      mode_bytes = mode.encode("utf-8") if mode else b"region_tree"
      hlo_op_bytes = hlo_op.encode("utf-8") if hlo_op else b""
      json_str = _lib.GetLloStaticAnalysisJson(
          handle, mode_bytes, hlo_op_bytes, int(bundle)
      )
      if not json_str:
        return json.dumps({
            "status": "ERROR",
            "semantics": "static_modelled_schedule",
            "mode": mode,
            "error": "Failed to produce static analysis JSON.",
        })
      return json_str.decode("utf-8")
    finally:
      _lib.FreeLloAnalysis(handle)

  def get_llo_debug_string(xspace_filename: str | None) -> str:
    """Gets the debug string of an LLO file."""
    handle = _lib.CreateLloAnalysis(_encode_optional_str(xspace_filename))
    if not handle:
      return ""

    try:
      debug_str = _lib.GetLloDebugString(handle)
      if debug_str:
        return debug_str.decode("utf-8")
      return ""
    finally:
      _lib.FreeLloAnalysis(handle)


else:

  def analyze_llo(xspace_filename: str, kernel: str = "") -> dict[str, Any]:
    del xspace_filename, kernel
    raise NotImplementedError("analyze_llo is not supported in this build")

  def get_llo_static_analysis_json(
      xspace_filename: str | None,
      mode: str = "region_tree",
      hlo_op: str = "",
      bundle: int = 0,
  ) -> str:
    del xspace_filename, hlo_op, bundle
    return _llo_static_analysis_unavailable(mode)

  def get_llo_debug_string(xspace_filename: str | None) -> str:
    del xspace_filename
    raise NotImplementedError(
        "get_llo_debug_string is not supported in this build"
    )
