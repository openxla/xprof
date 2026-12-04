#include "xprof/pywrap/profiler_plugin_c_api.h"

#include <stdlib.h>
#include <string.h>

#include <string>
#include <utility>
#include <vector>


#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "xla/tsl/profiler/rpc/client/capture_profile.h"
#include "xprof/convert/tool_options.h"
#include "plugin/xprof/worker/stub_factory.h"
#include "xprof/pywrap/profiler_plugin_impl.h"

namespace {

using ::tensorflow::profiler::ToolOptions;

absl::StatusOr<ToolOptions> ToolOptionsFromCArrays(
    const char** option_keys, const char** option_string_vals,
    const int* option_int_vals, const bool* option_bool_vals,
    const int* option_types, int num_options) {
  ToolOptions map;
  if (num_options == 0) return map;
  if (!option_keys || !option_types) {
    return absl::InvalidArgumentError(
        "option_keys and option_types must be non-NULL if num_options > 0");
  }

  for (int i = 0; i < num_options; ++i) {
    if (!option_keys[i]) continue;
    std::string key = option_keys[i];
    int type = option_types[i];

    if (type == 0 && option_bool_vals) {
      map.emplace(key, option_bool_vals[i]);
    } else if (type == 1 && option_int_vals) {
      map.emplace(key, option_int_vals[i]);
    } else if (type == 2 && option_string_vals && option_string_vals[i]) {
      map.emplace(key, std::string(option_string_vals[i]));
    }
  }
  return map;
}

char* StatusToCError(const absl::Status& status) {
  if (status.ok()) return nullptr;
  return strdup(status.ToString().c_str());
}

char* StatusToCErrorWithCode(const absl::Status& status, int* status_code) {
  if (status_code != nullptr) {
    *status_code = static_cast<int>(status.code());
  }
  return StatusToCError(status);
}

char* PopulateToolDataCOutputs(const xprof::pywrap::ToolDataResult& result,
                               char** result_data, size_t* result_data_size,
                               bool* success, int* status_code) {
  if (result_data != nullptr) {
    if (!result.data.empty()) {
      // Allocate with malloc since caller frees via FreeString, and strdup
      // cannot handle binary payloads containing null bytes.
      *result_data = static_cast<char*>(malloc(result.data.size()));
      if (*result_data == nullptr) {
        return StatusToCErrorWithCode(
            absl::ResourceExhaustedError(
                "Failed to allocate memory for result_data"),
            status_code);
      }
      memcpy(*result_data, result.data.data(), result.data.size());
    } else {
      *result_data = nullptr;
    }
  }
  if (result_data_size != nullptr) {
    *result_data_size = result.data.size();
  }
  if (success != nullptr) {
    *success = result.ok();
  }
  if (status_code != nullptr) {
    *status_code = static_cast<int>(result.status_code);
  }
  return nullptr;
}

}  // namespace

extern "C" {
EXPORT_C void FreeString(char* str) { free(str); }

EXPORT_C char* Trace(const char* service_addr, const char* logdir,
                     const char* worker_list, bool include_dataset_ops,
                     int duration_ms, int num_tracing_attempts,
                     const char** option_keys, const char** option_string_vals,
                     const int* option_int_vals, const bool* option_bool_vals,
                     const int* option_types, int num_options) {
  if (service_addr == nullptr) {
    return StatusToCError(
        absl::InvalidArgumentError("service_addr must be non-NULL"));
  }
  if (logdir == nullptr) {
    return StatusToCError(
        absl::InvalidArgumentError("logdir must be non-NULL"));
  }
  const char* safe_worker_list = worker_list != nullptr ? worker_list : "";
  auto tool_options_or =
      ToolOptionsFromCArrays(option_keys, option_string_vals, option_int_vals,
                             option_bool_vals, option_types, num_options);
  if (!tool_options_or.ok()) {
    return StatusToCError(tool_options_or.status());
  }
  ToolOptions tool_options = std::move(*tool_options_or);
  absl::Status status = tsl::profiler::CaptureRemoteTrace(
      service_addr, logdir, safe_worker_list, include_dataset_ops, duration_ms,
      num_tracing_attempts, tool_options);
  return StatusToCError(status);
}

EXPORT_C char* Monitor(const char* service_addr, int duration_ms,
                       int monitoring_level, bool display_timestamp,
                       char** result_content) {
  if (result_content) *result_content = nullptr;
  if (service_addr == nullptr) {
    return StatusToCError(
        absl::InvalidArgumentError("service_addr must be non-NULL"));
  }
  std::string content;
  absl::Status status = xprof::pywrap::Monitor(
      service_addr, duration_ms, monitoring_level, display_timestamp, &content);
  if (!status.ok()) {
    return StatusToCError(status);
  }
  if (result_content) {
    *result_content = strdup(content.c_str());
  }
  return nullptr;
}

EXPORT_C char* StartContinuousProfiling(
    const char* service_addr, const char** option_keys,
    const char** option_string_vals, const int* option_int_vals,
    const bool* option_bool_vals, const int* option_types, int num_options) {
  if (service_addr == nullptr) {
    return StatusToCError(
        absl::InvalidArgumentError("service_addr must be non-NULL"));
  }
  auto tool_options_or =
      ToolOptionsFromCArrays(option_keys, option_string_vals, option_int_vals,
                             option_bool_vals, option_types, num_options);
  if (!tool_options_or.ok()) {
    return StatusToCError(tool_options_or.status());
  }
  ToolOptions tool_options = std::move(*tool_options_or);
  absl::Status status =
      xprof::pywrap::StartContinuousProfiling(service_addr, tool_options);
  return StatusToCError(status);
}

EXPORT_C char* StopContinuousProfiling(const char* service_addr) {
  if (service_addr == nullptr) {
    return StatusToCError(
        absl::InvalidArgumentError("service_addr must be non-NULL"));
  }
  absl::Status status = xprof::pywrap::StopContinuousProfiling(service_addr);
  return StatusToCError(status);
}

EXPORT_C char* GetSnapshot(const char* service_addr, const char* logdir) {
  if (service_addr == nullptr) {
    return StatusToCError(
        absl::InvalidArgumentError("service_addr must be non-NULL"));
  }
  if (logdir == nullptr) {
    return StatusToCError(
        absl::InvalidArgumentError("logdir must be non-NULL"));
  }
  absl::Status status = xprof::pywrap::GetSnapshot(service_addr, logdir);
  return StatusToCError(status);
}

EXPORT_C char* XSpaceToToolsDataWithStatus(
    const char** xspace_paths, size_t num_xspace_paths, const char* tool_name,
    const char** option_keys, const char** option_string_vals,
    const int* option_int_vals, const bool* option_bool_vals,
    const int* option_types, int num_options, char** result_data,
    size_t* result_data_size, bool* success, int* status_code) {
  if (result_data != nullptr) *result_data = nullptr;
  if (result_data_size != nullptr) *result_data_size = 0;
  if (success != nullptr) *success = false;
  if (status_code != nullptr) {
    *status_code = static_cast<int>(absl::StatusCode::kOk);
  }
  if (tool_name == nullptr) {
    return StatusToCErrorWithCode(
        absl::InvalidArgumentError("tool_name must be non-NULL"), status_code);
  }
  if (num_xspace_paths > 0 && xspace_paths == nullptr) {
    return StatusToCErrorWithCode(
        absl::InvalidArgumentError(
            "xspace_paths must be non-NULL if num_xspace_paths > 0"),
        status_code);
  }

  std::vector<std::string> paths;
  paths.reserve(num_xspace_paths);
  for (size_t i = 0; i < num_xspace_paths; ++i) {
    if (xspace_paths[i]) {
      paths.push_back(xspace_paths[i]);
    }
  }

  absl::StatusOr<ToolOptions> tool_options =
      ToolOptionsFromCArrays(option_keys, option_string_vals, option_int_vals,
                             option_bool_vals, option_types, num_options);
  if (!tool_options.ok()) {
    return StatusToCErrorWithCode(tool_options.status(), status_code);
  }

  absl::StatusOr<xprof::pywrap::ToolDataResult> result =
      xprof::pywrap::XSpaceToToolsDataWithStatus(std::move(paths), tool_name,
                                                 *tool_options);

  if (!result.ok()) {
    return StatusToCErrorWithCode(result.status(), status_code);
  }

  return PopulateToolDataCOutputs(*result, result_data, result_data_size,
                                  success, status_code);
}

EXPORT_C char* XSpaceToToolsData(
    const char** xspace_paths, size_t num_xspace_paths, const char* tool_name,
    const char** option_keys, const char** option_string_vals,
    const int* option_int_vals, const bool* option_bool_vals,
    const int* option_types, int num_options, char** result_data,
    size_t* result_data_size, bool* success) {
  return XSpaceToToolsDataWithStatus(
      xspace_paths, num_xspace_paths, tool_name, option_keys,
      option_string_vals, option_int_vals, option_bool_vals, option_types,
      num_options, result_data, result_data_size, success,
      /*status_code=*/nullptr);
}

EXPORT_C char* XSpaceToToolsDataFromByteStringWithStatus(
    const char** xspace_strings, const size_t* xspace_string_sizes,
    const char** xspace_paths, size_t num_xspaces, const char* tool_name,
    const char** option_keys, const char** option_string_vals,
    const int* option_int_vals, const bool* option_bool_vals,
    const int* option_types, int num_options, char** result_data,
    size_t* result_data_size, bool* success, int* status_code) {
  if (result_data != nullptr) *result_data = nullptr;
  if (result_data_size != nullptr) *result_data_size = 0;
  if (success != nullptr) *success = false;
  if (status_code != nullptr) {
    *status_code = static_cast<int>(absl::StatusCode::kOk);
  }
  if (tool_name == nullptr) {
    return StatusToCErrorWithCode(
        absl::InvalidArgumentError("tool_name must be non-NULL"), status_code);
  }
  if (num_xspaces > 0 &&
      (xspace_strings == nullptr || xspace_string_sizes == nullptr ||
       xspace_paths == nullptr)) {
    return StatusToCErrorWithCode(
        absl::InvalidArgumentError(
            "xspace_strings, xspace_string_sizes, and xspace_paths must be "
            "non-NULL if num_xspaces > 0"),
        status_code);
  }

  std::vector<std::string> strings;
  std::vector<std::string> paths;
  strings.reserve(num_xspaces);
  paths.reserve(num_xspaces);

  for (size_t i = 0; i < num_xspaces; ++i) {
    if (xspace_strings[i]) {
      strings.push_back(std::string(xspace_strings[i], xspace_string_sizes[i]));
    } else {
      strings.push_back("");
    }
    if (xspace_paths[i]) {
      paths.push_back(xspace_paths[i]);
    } else {
      paths.push_back("");
    }
  }

  absl::StatusOr<ToolOptions> tool_options =
      ToolOptionsFromCArrays(option_keys, option_string_vals, option_int_vals,
                             option_bool_vals, option_types, num_options);
  if (!tool_options.ok()) {
    return StatusToCErrorWithCode(tool_options.status(), status_code);
  }

  absl::StatusOr<xprof::pywrap::ToolDataResult> result =
      xprof::pywrap::XSpaceToToolsDataFromByteStringWithStatus(
          std::move(strings), std::move(paths), tool_name, *tool_options);

  if (!result.ok()) {
    return StatusToCErrorWithCode(result.status(), status_code);
  }

  return PopulateToolDataCOutputs(*result, result_data, result_data_size,
                                  success, status_code);
}

EXPORT_C char* XSpaceToToolsDataFromByteString(
    const char** xspace_strings, const size_t* xspace_string_sizes,
    const char** xspace_paths, size_t num_xspaces, const char* tool_name,
    const char** option_keys, const char** option_string_vals,
    const int* option_int_vals, const bool* option_bool_vals,
    const int* option_types, int num_options, char** result_data,
    size_t* result_data_size, bool* success) {
  return XSpaceToToolsDataFromByteStringWithStatus(
      xspace_strings, xspace_string_sizes, xspace_paths, num_xspaces, tool_name,
      option_keys, option_string_vals, option_int_vals, option_bool_vals,
      option_types, num_options, result_data, result_data_size, success,
      /*status_code=*/nullptr);
}

EXPORT_C void StartGrpcServer(int port, int max_concurrent_requests,
                              const char* logdir) {
  xprof::pywrap::StartGrpcServer(port, max_concurrent_requests,
                                 logdir != nullptr ? logdir : "");
}

EXPORT_C void InitializeStubs(const char* worker_service_addresses) {
  xprof::profiler::InitializeStubs(
      worker_service_addresses != nullptr ? worker_service_addresses : "");
}
// Provide a minimal PyInit for Python import resolution
// This allows loaders to properly satisfy `DT_NEEDED` dependencies before we
// use standard ctypes bindings later.
#include <Python.h>

static struct PyModuleDef profiler_plugin_c_api_module = {
    PyModuleDef_HEAD_INIT, "profiler_plugin_c_api", nullptr, -1, nullptr};

PyMODINIT_FUNC PyInit_profiler_plugin_c_api(void) {
  PyObject* m = PyModule_Create(&profiler_plugin_c_api_module);
  if (!m) return nullptr;
#ifdef Py_GIL_DISABLED
  if (PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED) != 0) {
    Py_DECREF(m);
    return nullptr;
  }
#endif
  return m;
}

#ifdef EMBEDDED_FEATURES_ENABLED
EXPORT_C bool BuiltWithEmbedded() { return true; }
#include "xprof/embedded/llo_analysis/llo_analysis_c_api.h"
EXPORT_C LloAnalysisHandle CreateLloAnalysis(const char* filename) {
  if (filename == nullptr) {
    return nullptr;
  }
  return CreateLloAnalysisImpl(filename);
}
EXPORT_C int GetTotalInstructions(LloAnalysisHandle handle) {
  return GetTotalInstructionsImpl(handle);
}
EXPORT_C int GetUniqueRegisters(LloAnalysisHandle handle) {
  return GetUniqueRegistersImpl(handle);
}
EXPORT_C int GetNumUniqueOpcodes(LloAnalysisHandle handle) {
  return GetNumUniqueOpcodesImpl(handle);
}
EXPORT_C int GetOpcodeAtIndex(LloAnalysisHandle handle, int index) {
  return GetOpcodeAtIndexImpl(handle, index);
}
EXPORT_C int GetOpcodeCountAtIndex(LloAnalysisHandle handle, int index) {
  return GetOpcodeCountAtIndexImpl(handle, index);
}
EXPORT_C const char* GetLloAnalysisJson(LloAnalysisHandle handle,
                                        const char* kernel_filter) {
  return GetLloAnalysisJsonImpl(handle, kernel_filter);
}
EXPORT_C const char* GetLloStaticAnalysisJson(LloAnalysisHandle handle,
                                              const char* mode,
                                              const char* hlo_op, int bundle) {
  return GetLloStaticAnalysisJsonImpl(handle, mode, hlo_op, bundle);
}
EXPORT_C const char* GetLloDebugString(LloAnalysisHandle handle) {
  return GetLloDebugStringImpl(handle);
}
EXPORT_C void FreeLloAnalysis(LloAnalysisHandle handle) {
  FreeLloAnalysisImpl(handle);
}
#else
EXPORT_C bool BuiltWithEmbedded() { return false; }
#endif

}  // extern "C"
