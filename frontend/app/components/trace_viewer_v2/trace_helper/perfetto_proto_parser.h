#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_PERFETTO_PROTO_PARSER_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_PERFETTO_PROTO_PARSER_H_

#include <emscripten/val.h>

#include <cstddef>
#include <cstdint>

#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {

class DataProvider;
class Timeline;

ParsedTraceEvents ParsePerfettoTraceEvents(const void* data, size_t size,
                                           bool normalize_timestamps = true);

// Parses and processes Perfetto trace events from a memory buffer. Resets any
// previously loaded dataset only after parsing succeeds and the application is
// initialized. Returns true on success and false on failure.
// data_ptr: A pointer to the memory address where Perfetto trace data is
// stored.
// data_size: The size of the Perfetto trace data in bytes.
bool ParseAndProcessPerfettoTraceEvents(
    uintptr_t data_ptr, size_t data_size,
    const emscripten::val& visible_range_from_url,
    bool normalize_timestamps = true);

// Overload that parses and processes Perfetto trace events into the provided
// `data_provider` and `timeline` directly without relying on the global
// `Application` singleton. Resets `data_provider` and `timeline` only after
// parsing succeeds. Returns true on success and false on failure.
bool ParseAndProcessPerfettoTraceEvents(
    uintptr_t data_ptr, size_t data_size,
    const emscripten::val& visible_range_from_url, DataProvider& data_provider,
    Timeline& timeline, bool normalize_timestamps = true);

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_PERFETTO_PROTO_PARSER_H_
