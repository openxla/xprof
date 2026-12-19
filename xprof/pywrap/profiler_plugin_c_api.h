#ifndef XPROF_PYWRAP_PROFILER_PLUGIN_C_API_H_
#define XPROF_PYWRAP_PROFILER_PLUGIN_C_API_H_

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef EXPORT_C
#ifdef _WIN32
#define EXPORT_C __declspec(dllexport)
#else
#define EXPORT_C __attribute__((visibility("default")))
#endif
#endif
// Returns memory allocated in standard c-api strings. Free using FreeString.
EXPORT_C void FreeString(char* str);

// Error return strings are allocated with strdup and must be freed with
// FreeString. If the functions return something other than void, NULL return
// means success, and on failure return the error string.

EXPORT_C char* Trace(const char* service_addr, const char* logdir,
                     const char* worker_list, bool include_dataset_ops,
                     int duration_ms, int num_tracing_attempts,
                     const char** option_keys, const char** option_string_vals,
                     const int* option_int_vals, const bool* option_bool_vals,
                     const int* option_types, int num_options);

EXPORT_C char* Monitor(const char* service_addr, int duration_ms,
                       int monitoring_level, bool display_timestamp,
                       char** result_content);

EXPORT_C char* StartContinuousProfiling(
    const char* service_addr, const char** option_keys,
    const char** option_string_vals, const int* option_int_vals,
    const bool* option_bool_vals, const int* option_types, int num_options);

EXPORT_C char* StopContinuousProfiling(const char* service_addr);

EXPORT_C char* GetSnapshot(const char* service_addr, const char* logdir);

EXPORT_C char* XSpaceToToolsData(
    const char** xspace_paths, size_t num_xspace_paths, const char* tool_name,
    const char** option_keys, const char** option_string_vals,
    const int* option_int_vals, const bool* option_bool_vals,
    const int* option_types, int num_options, char** result_data,
    size_t* result_data_size, bool* success);

// Same as XSpaceToToolsData, and when `status_code` is non-NULL writes the
// canonical absl::StatusCode integer (0 = kOk, 3 = kInvalidArgument,
// 5 = kNotFound, etc.) to `*status_code`.
EXPORT_C char* XSpaceToToolsDataWithStatus(
    const char** xspace_paths, size_t num_xspace_paths, const char* tool_name,
    const char** option_keys, const char** option_string_vals,
    const int* option_int_vals, const bool* option_bool_vals,
    const int* option_types, int num_options, char** result_data,
    size_t* result_data_size, bool* success, int* status_code);

EXPORT_C char* XSpaceToToolsDataFromByteString(
    const char** xspace_strings, const size_t* xspace_string_sizes,
    const char** xspace_paths, size_t num_xspaces, const char* tool_name,
    const char** option_keys, const char** option_string_vals,
    const int* option_int_vals, const bool* option_bool_vals,
    const int* option_types, int num_options, char** result_data,
    size_t* result_data_size, bool* success);

// Same as XSpaceToToolsDataFromByteString, and when `status_code` is non-NULL
// writes the canonical absl::StatusCode integer to `*status_code`.
EXPORT_C char* XSpaceToToolsDataFromByteStringWithStatus(
    const char** xspace_strings, const size_t* xspace_string_sizes,
    const char** xspace_paths, size_t num_xspaces, const char* tool_name,
    const char** option_keys, const char** option_string_vals,
    const int* option_int_vals, const bool* option_bool_vals,
    const int* option_types, int num_options, char** result_data,
    size_t* result_data_size, bool* success, int* status_code);

// Starts the process-wide gRPC worker server on the first call; subsequent
// calls are no-ops. Passing NULL or "" for `logdir` leaves root selection to
// `XPROF_WORKER_LOGDIR` (if set) or dynamic session roots registered via
// `AddWorkerAllowedRootDir`; passing a non-empty `logdir` applies the same
// root allowlist semantics as `xprof::pywrap::StartGrpcServer`.
// `XPROF_WORKER_HOST` overrides the default `127.0.0.1` bind address.
EXPORT_C void StartGrpcServer(int port, int max_concurrent_requests,
                              const char* logdir);

EXPORT_C void InitializeStubs(const char* worker_service_addresses);

EXPORT_C bool BuiltWithEmbedded();

#ifdef __cplusplus
}
#endif

#endif  // XPROF_PYWRAP_PROFILER_PLUGIN_C_API_H_
