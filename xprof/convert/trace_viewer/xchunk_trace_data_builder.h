/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_XCHUNK_TRACE_DATA_BUILDER_H_
#define THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_XCHUNK_TRACE_DATA_BUILDER_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/functional/function_ref.h"
#include "absl/log/check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/tsl/profiler/utils/xchunk/xchunk.h"
#include "tsl/platform/protobuf.h"
#include "xprof/convert/trace_viewer/delta_series/trace_data_to_compressed_delta_series_proto.h"
#include "xprof/convert/trace_viewer/trace_events_to_json.h"
#include "xprof/convert/trace_viewer/trace_options.h"
#include "plugin/xprof/protobuf/trace_data_response.pb.h"

namespace xprof {
namespace xchunk {

// Controls whether `AppendCompressedFrame` prepends the 4-byte `"XCHN"` magic
// header before the length-prefixed frame.
enum class FrameHeaderMode { kContinuation, kIncludeMagicHeader };

// Maximum number of events emitted in a single XCHN frame so neither
// protobuf's 2 GiB limit nor WASM's heap budget is exceeded.
inline constexpr size_t kMaxEventsPerXchnFrame = 262144;

struct XChunkTraceDataOptions {
  // Visible time span in picoseconds. `start_time_ps == 0` with
  // `end_time_ps == std::nullopt` means the whole trace.
  uint64_t start_time_ps = 0;
  std::optional<uint64_t> end_time_ps = std::nullopt;
  // Maximum number of visible events per row. 0 disables downsampling, in
  // which case series can be streamed with Flush() before the end of the
  // stream; otherwise the whole trace span must be known first and only
  // Finish() produces output.
  double resolution = 0;
  // The trace viewer options (overlay, full_dma, mpmd_pipeline_view,
  // show_hlo_cost_model, max_host_threads, ...).
  tensorflow::profiler::TraceOptions trace_options;
  // Maximum events per XCHN compressed frame in FlushCompressedFrame().
  size_t max_events_per_frame = kMaxEventsPerXchnFrame;
  // Optional callback to resolve dynamic line names when `line_info` is absent.
  std::function<absl::string_view(int64_t)> dynamic_line_name_fn;
  // Optional predicate returning true when a device's threads should be sorted
  // alphabetically by name instead of by thread id.
  std::function<bool(absl::string_view)> sort_threads_by_name_fn;
  // Optional callback to customize TraceDataResponse `details` items.
  std::function<tensorflow::profiler::JsonTraceOptions::Details(
      tensorflow::profiler::TraceDeviceType,
      const tensorflow::profiler::TraceOptions&)>
      details_fn;
  // When true, emits sparse event metadata (via `event_metadata_indices`) and
  // run-length encoded group IDs (`group_id_run_values` /
  // `group_id_run_lengths`) on `complete_events` and `async_events`.
  bool sparse_event_metadata = false;
  // When true, writes full 64-bit thread IDs and sort indices; otherwise
  // truncates them to 32 bits so N-1 readers keep working (see
  // `tensorflow::profiler::kEmit64BitWireThreadIdsByDefault`). Thread IDs stay
  // 64-bit internally either way.
  bool emit_64bit_thread_ids =
      tensorflow::profiler::kEmit64BitWireThreadIdsByDefault;
};

// A TraceDataResponse increment of a progressive stream (see
// XChunkTraceDataBuilder::FlushFrames()), allocated on its own arena: an
// increment holds up to hundreds of thousands of events, each with its own
// TraceEventMetadata message, which would otherwise be allocated and freed one
// by one on the heap.
class XChunkTraceDataFrame {
 public:
  XChunkTraceDataFrame();

  // A moved-from frame has no response.
  XChunkTraceDataFrame(XChunkTraceDataFrame&& other) noexcept;
  XChunkTraceDataFrame& operator=(XChunkTraceDataFrame&& other) noexcept;

  xprof::TraceDataResponse& response() ABSL_ATTRIBUTE_LIFETIME_BOUND {
    DCHECK(response_ != nullptr);
    return *response_;
  }
  const xprof::TraceDataResponse& response() const
      ABSL_ATTRIBUTE_LIFETIME_BOUND {
    DCHECK(response_ != nullptr);
    return *response_;
  }

 private:
  std::unique_ptr<tsl::protobuf::Arena> arena_;
  xprof::TraceDataResponse* absl_nullable response_;  // On `arena_`.
};

// Whether a streaming flush is the last one of the stream.
enum class FlushMode {
  // Holds back the tracks that may still receive events.
  kIntermediate,
  // Emits everything left.
  kFinal,
};

// Builds a trace viewer TraceDataResponse (the `trace_viewer.pb` payload)
// directly from an XChunk stream, without materializing TraceEvent protos or a
// TraceEventsContainer. The output follows the conventions of the legacy
// pipeline (ConvertXSpaceToTraceEventsContainer + delta series conversion):
// same process/thread ids, same filtering and visibility rules (the legacy
// filter classes are reused), same series layout.
class XChunkTraceDataBuilder {
 public:
  explicit XChunkTraceDataBuilder(const XChunkTraceDataOptions& options);
  ~XChunkTraceDataBuilder();

  XChunkTraceDataBuilder(const XChunkTraceDataBuilder&) = delete;
  XChunkTraceDataBuilder& operator=(const XChunkTraceDataBuilder&) = delete;

  // Consumes the next message of the stream. A plane must precede its events;
  // otherwise chunks of different planes may be interleaved arbitrarily.
  absl::Status Consume(const tsl::profiler::xchunk::XChunk& chunk);

  // Streaming mode only (resolution == 0). Returns a TraceDataResponse
  // increment holding the complete-event series of every thread whose lines
  // are complete since the previous Flush(), the processes announced since
  // then and the interned strings added since then. Increments are meant to
  // be appended by the client (interned string ids are global to the stream).
  // Returns nullopt if nothing new is available. Counter and async series are
  // only emitted by Finish().
  std::optional<xprof::TraceDataResponse> Flush();

  // Finalizes the response: applies the option filters and the visibility
  // downsampling, and emits every track not yet flushed, the remaining trace
  // metadata, the details and the full timespan.
  absl::StatusOr<xprof::TraceDataResponse> Finish();

  // Finish() + serialization + Zstd compression (the bytes served as
  // `trace_viewer.pb`).
  absl::StatusOr<std::string> FinishCompressed();

  // Streaming mode only (resolution == 0). Flushes all pending tracks and newly
  // discovered metadata accumulated so far as one or more Zstd-compressed
  // XCHN frames (each bounded by `max_events_per_frame`, prefixed with "XCHN"
  // on the first frame emitted). Clears flushed track events so subsequent
  // calls emit only new increments. When `is_final` is true, appends a 4-byte
  // zero-length end-of-stream sentinel frame ([uint32_le 0]). The first
  // `is_final` call always emits a final frame carrying the exact observed
  // timespan bounds before the sentinel, even when all data was already
  // flushed (header-only frame); later `is_final` calls return only the
  // sentinel.
  absl::StatusOr<std::string> FlushCompressedFrame(bool is_final = false);

  // Streaming mode only (resolution == 0). Like FlushCompressedFrame(), but
  // returns the TraceDataResponse increments without serializing them, so that
  // callers can serialize and compress them concurrently (and free them
  // wholesale with their arenas). Each increment holds
  // at most `max_events_per_frame` events (0: no limit), except that a track is
  // only split between two events with different timestamps. Returns an empty
  // vector if there is nothing to emit.
  //
  // The increments must be emitted in order, each as a length-prefixed Zstd
  // frame (`AppendCompressedFrame`) with the "XCHN" magic header before the
  // first frame of the stream, and the stream must end with the end-of-stream
  // sentinel (`AppendEndOfStreamFrame`) after the final flush
  // (`FlushMode::kFinal`). Don't mix with FlushCompressedFrame() in the same
  // stream.
  absl::StatusOr<std::vector<XChunkTraceDataFrame>> FlushFrames(
      FlushMode mode, size_t max_events_per_frame);

  // Number of events consumed so far (before filtering).
  size_t num_events() const;
  size_t num_planes() const;
  bool streaming() const;

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

// Re-interns all string-table references (`name_ref`, `event_stats_ref`,
// `name_refs`, `flow_category`, `hlo_op_ref`, and `hlo_module_ref`) in
// `response` into `string_table` and
// clears `response->interned_strings()`. Used when merging or streaming
// multiple per-worker `TraceDataResponse` shards under a shared string table.
void RemapTraceDataResponseStrings(
    xprof::TraceDataResponse* response,
    tensorflow::profiler::DeltaSeriesStringTable* string_table);

// Returns the number of events across complete, async, and counter series.
size_t CountTraceDataResponseEvents(const xprof::TraceDataResponse& response);

// Splits `response` into one or more `TraceDataResponse` frames of at most
// `max_events_per_frame` events (0: no limit) across complete, async, and
// counter series, emitting `response` unchanged when it already fits. Each
// emitted series slice resets its first delta to the slice's absolute start
// timestamp so frames remain self contained. Async series that fit in a frame
// are kept whole, and a frame may grow to `2 * max_events_per_frame` events to
// keep zero-duration async Begin/End pairs (same name and `flow_id`) in one
// series slice.
void SplitTraceDataResponseByMaxEvents(
    xprof::TraceDataResponse&& response, size_t max_events_per_frame,
    absl::FunctionRef<void(xprof::TraceDataResponse&&)> emit_frame);

// Serializes `frame`, Zstd-compresses it, and appends a length-prefixed frame
// to `out` using the `"XCHN"` streaming wire format:
// - The 4-byte `kXChunkMagic` (`"XCHN"`) magic header appears once at the
//   start of the stream (`header_mode == FrameHeaderMode::kIncludeMagicHeader`,
//   first frame only) so clients can distinguish framed streams from a legacy
//   single Zstd blob.
// - It is followed by repeated
//   `[uint32 little-endian compressed byte length][zstd(TraceDataResponse)]`
//   data frames (`frame_len > 0`).
// - `interned_strings` are incremental across frames: clients decode frames
//   in order and append each frame's `interned_strings` to a running string
//   table. If a non-first frame's `interned_strings` starts with `""` (index
//   0), that frame carries a self-contained frame-local string table used for
//   that frame only without replacing the cumulative table.
// - A completed stream terminates with a 4-byte zero-length sentinel frame
//   (`[uint32 little-endian 0]`, see `AppendEndOfStreamFrame`), allowing
//   clients to distinguish a complete stream from one truncated mid-transfer.
absl::Status AppendCompressedFrame(
    const xprof::TraceDataResponse& frame, FrameHeaderMode header_mode,
    tensorflow::profiler::ZstdCompressorContext* absl_nullable zstd_ctx,
    std::string* absl_nullable out);

// Appends the 4-byte zero-length end-of-stream sentinel frame
// (`[uint32 little-endian 0]`) to `out`.
void AppendEndOfStreamFrame(std::string* absl_nullable out);

}  // namespace xchunk
}  // namespace xprof

#endif  // THIRD_PARTY_XPROF_CONVERT_TRACE_VIEWER_XCHUNK_TRACE_DATA_BUILDER_H_
