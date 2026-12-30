#ifndef THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_TRACE_PB_EVENT_PARSER_H_
#define THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_TRACE_PB_EVENT_PARSER_H_

#ifdef __EMSCRIPTEN__
#include <emscripten/val.h>
#endif

#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

#include "absl/functional/any_invocable.h"
#include "absl/strings/string_view.h"
#include "absl/time/time.h"
#include "frontend/app/components/trace_viewer_v2/trace_helper/trace_event.h"

namespace traceviewer {

class DataProvider;
class Timeline;

// Controls whether `ParseAndProcessCompressedTraceEvents` takes ownership of
// `data_ptr` and frees it via `std::free` after decompression.
enum class BufferOwnership : uint8_t {
  kBorrowed,
  kTakeOwnershipAndFree,
};

// Overload of ParseAndProcessCompressedTraceEvents that accepts a parsed URL
// visible range and explicitly injected dependencies (DataProvider and
// Timeline) to enable native and WASM testability without relying on a global
// Application instance.
void ParseAndProcessCompressedTraceEvents(
    uintptr_t data_ptr, size_t data_size,
    std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url,
    DataProvider& data_provider, Timeline& timeline,
    BufferOwnership ownership = BufferOwnership::kBorrowed);

// Begins an incremental trace loading session with an optional parsed URL
// visible range. When `scope` is `IncrementalLoadScope::kPartial` (e.g.
// downsampled or windowed loads), the session does not mark the timeline as
// full-trace loaded or build a persistent full-trace cache so zoom/pan
// refetches remain enabled.
void BeginIncrementalTraceEvents(
    std::optional<std::pair<Milliseconds, Milliseconds>> visible_range_from_url,
    DataProvider& data_provider, Timeline& timeline,
    IncrementalLoadScope scope = IncrementalLoadScope::kFullTrace);

#ifdef __EMSCRIPTEN__
// Parses compressed trace data and updates the timeline in the Application
// instance. This is the main entry point for processing compressed trace data
// from the frontend. When `ownership` is `kTakeOwnershipAndFree`, takes
// ownership of the WASM heap buffer at `data_ptr` and frees it immediately
// after decompression.
void ParseAndProcessCompressedTraceEvents(
    uintptr_t data_ptr, size_t data_size,
    const emscripten::val& visible_range_from_url,
    BufferOwnership ownership = BufferOwnership::kBorrowed);

// Overload of ParseAndProcessCompressedTraceEvents that accepts explicitly
// injected dependencies (DataProvider and Timeline) to enable testability
// without relying on a global Application instance.
void ParseAndProcessCompressedTraceEvents(
    uintptr_t data_ptr, size_t data_size,
    const emscripten::val& visible_range_from_url, DataProvider& data_provider,
    Timeline& timeline, BufferOwnership ownership = BufferOwnership::kBorrowed);

// Begins an incremental trace loading session.
void BeginIncrementalTraceEvents(
    const emscripten::val& visible_range_from_url, DataProvider& data_provider,
    Timeline& timeline,
    IncrementalLoadScope scope = IncrementalLoadScope::kFullTrace);
void BeginIncrementalTraceEvents(const emscripten::val& visible_range_from_url);
void BeginPartialIncrementalTraceEvents(
    const emscripten::val& visible_range_from_url);
#endif

// Queues a compressed TraceDataResponse frame (or an "XCHN"-prefixed sequence
// of length-delimited compressed frames) for incremental processing.
void AppendCompressedTraceEventsIncremental(uintptr_t data_ptr,
                                            size_t data_size);

// Decompresses and unmarshals up to `max_events_per_step` events (at process
// boundaries) and appends them incrementally to the timeline. Returns true if
// more events or queued frames remain to be processed.
bool StepIncrementalTraceEvents(size_t max_events_per_step,
                                DataProvider& data_provider, Timeline& timeline,
                                bool enforce_time_budget = true);
#ifdef __EMSCRIPTEN__
bool StepIncrementalTraceEvents(size_t max_events_per_step);
#endif

// Flushes any remaining queued incremental trace events and finalizes the
// incremental loading session. Returns true if the full trace was loaded
// without compaction.
bool FinishIncrementalTraceEvents(DataProvider& data_provider,
                                  Timeline& timeline);
#ifdef __EMSCRIPTEN__
bool FinishIncrementalTraceEvents();
#endif

// Cancels an in-flight incremental loading session without applying any
// pending buffered refetch events to the timeline.
void CancelIncrementalTraceEvents(DataProvider& data_provider,
                                  Timeline& timeline);
#ifdef __EMSCRIPTEN__
void CancelIncrementalTraceEvents();
#endif

// Aborts an in-flight incremental loading session after a non-abort fetch or
// parse error, rolling back uncommitted timeline state and recording the failed
// fetch range to avoid a per-frame retry loop.
void FailIncrementalTraceEvents(DataProvider& data_provider,
                                Timeline& timeline);
#ifdef __EMSCRIPTEN__
void FailIncrementalTraceEvents();
#endif

// Clears any active incremental session state and releases the persistent
// compressed/block cache when switching datasets.
void ResetIncrementalTraceEvents(DataProvider& data_provider);
#ifdef __EMSCRIPTEN__
void ResetIncrementalTraceEvents();
#endif

// Restores the stashed full-trace overview in O(1) time when zooming back out
// from a filtered window, avoiding re-decompression and re-parsing.
bool RestoreFullTraceOverviewIfAvailable(DataProvider& data_provider,
                                         Timeline& timeline);
#ifdef __EMSCRIPTEN__
bool RestoreFullTraceOverviewIfAvailable();
#endif

// Returns true if the next compressed frame in sequence overlaps the current
// session's filter window (or if no frame summary is available yet). When this
// returns false, the caller may skip copying and appending the frame, as the
// parser has already advanced its frame index past it.
bool ShouldEnqueueCompressedFrameIncremental();

// Returns true if the parser holds a compact in-memory block cache of the full
// trace from the initial load, allowing filtered zoom/pan refetches to execute
// directly without re-streaming or re-decompressing compressed frames.
bool HasCachedTraceEventsIncremental();

// Returns true only during an active initial incremental load once at least
// one batch containing track events (not only process/thread metadata) has
// flushed to `timeline`. Remains false when no session is
// active and across all subsequent sessions (both range-filtered and
// unfiltered refetches as well as cached-store replays), and resets to false
// on BeginIncrementalTraceEvents(), FinishIncrementalTraceEvents(),
// CancelIncrementalTraceEvents(), FailIncrementalTraceEvents(), and
// ResetIncrementalTraceEvents().
bool HasFlushedIncrementalTraceEvents();

void SetMaxCachedPackedBytesForTest(size_t max_bytes);
void SetIncrementalStepTimeBudgetForTest(absl::Duration budget);
void SetIncrementalStepClockForTest(
    absl::AnyInvocable<absl::Time() const> now_fn);

size_t GetZstdDecompressorCapacityForTest();

// Decompresses and parses a Zstd-compressed search-results TraceDataResponse
// payload with an explicit decompressed byte limit. Exposed for native unit
// test coverage of the streaming cap and error paths.
ParsedTraceEvents ParseCompressedSearchResultsForTest(
    absl::string_view compressed_bytes, size_t max_decompressed_bytes);

#ifdef __EMSCRIPTEN__
// Decompresses a Zstd-compressed TraceDataResponse payload of backend search
// results, unmarshals matching events, and updates `timeline.SetSearchResults`.
void SetCompressedSearchResultsInWasm(const emscripten::val& compressed_data,
                                      Timeline& timeline);
void SetCompressedSearchResultsInWasm(const emscripten::val& compressed_data);
#endif

}  // namespace traceviewer

#endif  // THIRD_PARTY_XPROF_FRONTEND_APP_COMPONENTS_TRACE_VIEWER_V2_TRACE_HELPER_TRACE_PB_EVENT_PARSER_H_
